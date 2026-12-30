#!/usr/bin/env python3
"""metadgen - automated well-tempered metadynamics with GROMACS + PLUMED.

check -> probe (short normal MD, picks SIGMA) -> run (metadynamics, auto-extends) -> analyze (PMF or 2D free-energy map)
"""
from __future__ import annotations

import argparse
import copy
import glob
import itertools
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import yaml

__version__ = "0.3.0"
KB = 0.0083144626  # kJ/mol/K


# Files from other systems (Mac, Windows) can hold odd characters; never crash on them.
_read_text = Path.read_text
Path.read_text = lambda self, encoding=None, errors=None: _read_text(self, encoding or "utf-8", errors or "replace")


class Err(RuntimeError):
    pass


# ------------------------------------------------------------------ config
TEMPLATE = """\
# metadgen settings. Paths are relative to this file.
gro: {gro}
top: {top}
ndx: {ndx}
group1: {group1}          # reference group (name in the index file)
group2: {group2}          # moving group
mdp: {mdp}               # RECOMMENDED: your own NPT/production .mdp. null = built-in settings
workdir: metad_run

# Collective variable (CV): what the free energy is plotted against.
# One CV (this block), or two CVs for a 2D map: use a list (see the examples below).
cv:
  type: distance        # distance | x | y | z | gyration | coordination | angle | torsion | plumed
  min: null             # lower wall. Needed for x, y, z and plumed. null = none
  max: null             # upper wall. null = automatic for distance; needed for gyration, coordination, x, y, z
  # sigma: null         # hill width in the unit of the CV. null = chosen from the probe run
# ---- examples: two CVs = 2D map. Delete the 'cv:' block above and un-comment this ----
# cv:
#   - name: d                 # 3D distance between the centres of mass of group1 and group2
#     type: distance
#   - name: rg                # radius of gyration of one group (nm)
#     type: gyration
#     group: PULLED           # index group; use a single molecule here
#     min: 0.2
#     max: 1.2
# Other types:  x|y|z (component of the group1->group2 vector, needs min and max),
#   coordination (group1, group2, r0 in nm, max),  angle (atoms: [1, 2, 3]),  torsion (atoms: [1, 2, 3, 4]),
#   plumed (your own PLUMED lines, see README):
#   - name: myvar
#     type: plumed
#     lines: ["myvar: DISTANCE ATOMS=10,250"]
#     min: 0.2
#     max: 2.0

plumed_extra: null      # extra PLUMED lines for every run, e.g. the funnel wall written by funnelgen.py (a list of lines)

metad:                  # null = chosen automatically
  height: 1.0           # kJ/mol, first hill
  sigma: null           # hill width (same for all CVs unless a CV has its own sigma); null = from the probe run
  pace_ps: 1.0          # one hill every ... ps
  biasfactor: 10        # 10-15 for moderate barriers, higher for strong binding
  wall_k: 2000          # kJ/mol per (CV unit)^2 (PLUMED convention: E = k*(x-max)^2)

time:
  probe_ns: 1.0         # normal MD before metadynamics
  first_ns: 50          # first metadynamics length
  extend_ns: 25         # if not converged, add this much...
  max_ns: 200           # ...until this total

converged_when:
  round_trips: 5        # near -> far -> near trips
  pmf_change: 1.0       # kJ/mol, PMF at 60% and 80% of the run vs the full run

built_in_mdp:           # used only when mdp is null
  forcefield: auto      # auto | opls | amber | charmm | martini3
  temperature: 300
  pressure: auto        # auto | isotropic | semiisotropic | none (NVT)

run:
  gmx: {gmx}              # or gmx_mpi, gmx_2025, or a full path. Also: --gmx on the command line
  plumed_kernel: null   # path to libplumedKernel.so; null = search for it
  env: {{}}             # extra environment variables for gmx, e.g. LD_PRELOAD (see README)
  gpu: auto             # auto = use the GPU if GROMACS can | on = demand it | off = CPU only
  gpu_id: null          # which GPU, e.g. "0" (null = GROMACS decides)
  ntomp: null           # CPU threads (null = GROMACS decides)
  gpu_thermostat: V-rescale   # Nose-Hoover cannot run on the GPU; it is replaced by this. keep = leave yours
  mdrun_extra: ""       # extra mdrun options, e.g. "-pin on"
  grompp_extra: ""      # e.g. "-maxwarn 1" (only if you understand the warning)

analysis:
  zero: auto            # where the free energy is 0: auto | far | min  (auto: far end for distance, lowest point otherwise)
  bins_2d: 50           # grid points per axis of the 2D map
  fes_max: null         # kJ/mol, highest level drawn in the 2D map (null = automatic)

slurm:
  partition: null
  account: null
  time: "48:00:00"
  cpus: 8
  gpus: 1
  setup: []             # e.g. ["module load gromacs plumed", "source activate md"]

compare_pmf: null       # e.g. us_run/03_analysis/pmf.csv from usgen (kJ), drawn on the same plot (1D only)
"""


def defaults():
    return yaml.safe_load(TEMPLATE.format(gro="null", top="null", ndx="null", group1="null",
                                          group2="null", mdp="null", gmx="gmx"))


def merge(base, over, where=""):
    for k, v in (over or {}).items():
        if k not in base:
            raise Err(f"unknown setting '{where}{k}' in the config file")
        if where == "" and k == "cv":            # one CV (a dict) or several (a list): checked in parse_cvs
            base[k] = v
        elif isinstance(base[k], dict) and not base[k]:    # free-form section such as run.env
            base[k] = dict(v or {})
        elif isinstance(base[k], dict):
            if not isinstance(v, dict):
                raise Err(f"setting '{where}{k}' must contain sub-settings")
            merge(base[k], v, f"{where}{k}.")
        else:
            base[k] = v
    return base


# ---- collective variables
NM_TYPES = ("distance", "x", "y", "z", "gyration")
CV_ALLOWED = {
    "distance": {"group1", "group2"}, "x": {"group1", "group2"}, "y": {"group1", "group2"},
    "z": {"group1", "group2"}, "gyration": {"group", "whole"},
    "coordination": {"group1", "group2", "r0", "d0", "nn", "mm"},
    "angle": {"atoms"}, "torsion": {"atoms"}, "plumed": {"lines", "periodic", "unit"},
}
CV_COMMON = {"name", "type", "min", "max", "sigma"}
CV_NAME = {"distance": "d", "x": "x", "y": "y", "z": "z", "gyration": "rg", "coordination": "cn",
           "angle": "ang", "torsion": "tor"}
CV_UNIT = {"distance": "nm", "x": "nm", "y": "nm", "z": "nm", "gyration": "nm", "coordination": "",
           "angle": "rad", "torsion": "rad", "plumed": ""}
CV_NEED = {"x": ("min", "max"), "y": ("min", "max"), "z": ("min", "max"), "plumed": ("min", "max"),
           "gyration": ("max",), "coordination": ("max",)}
CV_SIGMA = {"distance": (0.01, 0.05), "x": (0.01, 0.05), "y": (0.01, 0.05), "z": (0.01, 0.05),
            "gyration": (0.01, 0.05), "coordination": (0.05, 1.0), "angle": (0.05, 0.3),
            "torsion": (0.05, 0.3), "plumed": (0.0, None)}
NATURAL_LO = {"distance": 0.0, "gyration": 0.0, "coordination": 0.0}


def num(x):
    """number, or text such as pi, -pi, pi/2, 2*pi"""
    if x is None:
        return None
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return float(x)
    s = str(x).strip().lower()
    if re.fullmatch(r"[0-9.+\-*/pi() ]+", s):
        try:
            return float(eval(s, {"__builtins__": {}}, {"pi": math.pi}))
        except Exception:
            pass
    raise Err(f"'{x}' is not a number")


def parse_cvs(c, groups):
    raw = c["cv"]
    old = isinstance(raw, dict) or raw is None
    items = [raw or {}] if old else list(raw)
    if not 1 <= len(items) <= 2:
        raise Err("cv: give one CV (1D free-energy curve) or two CVs (2D map). Free energy maps of three or "
                  "more variables cannot be drawn.")
    out, used = [], set()
    for i, r in enumerate(items, 1):
        if not isinstance(r, dict):
            raise Err(f"cv #{i} must contain settings (type: ..., min: ..., max: ...)")
        t = str(r.get("type", "distance")).lower()
        if t not in CV_ALLOWED:
            raise Err(f"cv #{i}: type '{t}' is unknown. Use one of: {', '.join(CV_ALLOWED)}")
        bad = set(r) - CV_COMMON - CV_ALLOWED[t]
        if bad:
            raise Err(f"cv #{i} ({t}): unknown setting '{sorted(bad)[0]}'. "
                      f"Allowed: {', '.join(sorted(CV_COMMON | CV_ALLOWED[t]))}")
        name = r.get("name") or ("d" if old and t in ("distance", "x", "y", "z") else CV_NAME.get(t))
        if not name:
            raise Err(f"cv #{i} (plumed): 'name' is needed. It must be the label that your PLUMED lines define.")
        name = str(name)
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) or name.lower().startswith("mg_") or name == "metad":
            raise Err(f"cv #{i}: the name '{name}' is not allowed. Use letters, digits and _ (not starting with a "
                      "digit, not 'metad', not starting with 'mg_').")
        if name in used:
            name = f"{name}{i}"
        used.add(name)
        q = {"name": name, "type": t, "unit": CV_UNIT[t], "sigma": None if r.get("sigma") is None else float(r["sigma"]),
             "min": num(r.get("min")), "max": num(r.get("max")), "periodic": t == "torsion"}
        if t == "torsion":
            q["min"] = -math.pi if q["min"] is None else q["min"]
            q["max"] = math.pi if q["max"] is None else q["max"]
        if t == "angle":
            q["min"] = 0.0 if q["min"] is None else q["min"]
            q["max"] = math.pi if q["max"] is None else q["max"]
        if t == "plumed":
            q["periodic"] = bool(r.get("periodic", False))
            q["unit"] = str(r.get("unit", ""))
            lines = r.get("lines")
            if isinstance(lines, str):
                lines = [lines]
            if not lines or not all(isinstance(x, str) for x in lines):
                raise Err(f"cv #{i} (plumed): 'lines' must be a list of PLUMED input lines")
            if not any(re.match(rf"\s*{re.escape(name)}\s*:", x) for x in lines):
                raise Err(f"cv #{i} (plumed): none of your lines defines the label '{name}'. "
                          f"Write for example  \"{name}: DISTANCE ATOMS=1,2\"  (or change 'name').")
            q["lines"] = [x.rstrip() for x in lines]
        q["need_max"] = False
        for k in CV_NEED.get(t, ()):
            if q[k] is None:
                if t in ("gyration", "coordination") and k == "max":
                    q["need_max"] = True        # asked after the probe, when the observed range is known
                elif len(CV_NEED[t]) == 2:
                    raise Err(f"cv '{name}' ({t}) needs both min and max (the range that the walls allow)")
                else:
                    raise Err(f"cv '{name}' ({t}) needs 'max' (upper wall)")
        if t in ("distance", "x", "y", "z", "coordination"):
            g1 = r.get("group1") or c["group1"]
            g2 = r.get("group2") or c["group2"]
            for lab, gname in (("group1", g1), ("group2", g2)):
                if not gname:
                    raise Err(f"cv '{name}': no {lab}. Set group1/group2 at the top of the file or inside the CV.")
                if gname not in groups:
                    raise Err(f"cv '{name}': {lab} = '{gname}' is not in the index file. "
                              f"Groups there: {', '.join(groups)}")
                if re.search(r"\s", gname):
                    raise Err(f"group name '{gname}' contains a space; PLUMED cannot read that. Rename it.")
            if set(groups[g1]) & set(groups[g2]):
                raise Err(f"cv '{name}': the two groups share atoms")
            q["group1"], q["group2"] = g1, g2
        if t == "coordination":
            if r.get("r0") is None:
                raise Err(f"cv '{name}' (coordination) needs r0, the switching distance in nm (for example 0.6)")
            q.update({"r0": float(r["r0"]), "d0": float(r.get("d0", 0.0)), "nn": int(r.get("nn", 6)),
                      "mm": int(r.get("mm", 12))})
        if t == "gyration":
            g = r.get("group") or c["group2"]
            if not g or g not in groups:
                raise Err(f"cv '{name}' (gyration): 'group' = '{g}' is not in the index file. "
                          f"Groups there: {', '.join(groups)}")
            if re.search(r"\s", g):
                raise Err(f"group name '{g}' contains a space; PLUMED cannot read that. Rename it.")
            q["group"], q["whole"] = g, bool(r.get("whole", True))
        if t in ("angle", "torsion"):
            n = 3 if t == "angle" else 4
            a = r.get("atoms")
            if not (isinstance(a, list) and len(a) == n and all(isinstance(x, int) and x > 0 for x in a)):
                raise Err(f"cv '{name}' ({t}): atoms must be a list of {n} atom numbers, e.g. atoms: "
                          f"{list(range(1, n + 1))} (numbers as in the .gro file, starting at 1)")
            q["atoms"] = a
        if q["min"] is not None and q["max"] is not None and q["min"] >= q["max"]:
            raise Err(f"cv '{name}': min must be smaller than max")
        q["walls_lo"] = q["min"] is not None and not q["periodic"] and not (t == "angle" and r.get("min") is None)
        q["walls_hi"] = q["max"] is not None and not q["periodic"] and not (t == "angle" and r.get("max") is None)
        out.append(q)
    return out


def load(path):
    path = Path(path).resolve()
    if not path.exists():
        raise Err(f"{path} not found. Create it first with: metadgen.py init ...")
    c = merge(copy.deepcopy(defaults()), yaml.safe_load(path.read_text()))
    c["_file"] = str(path)
    for k in ("gro", "top", "ndx", "mdp", "compare_pmf"):
        if c[k]:
            p = (path.parent / Path(str(c[k])).expanduser()).resolve()
            if not p.exists():
                raise Err(f"{k}: file not found: {p}")
            c[k] = str(p)
        elif k in ("gro", "top", "ndx"):
            raise Err(f"'{k}' is missing in {path.name}")
    c["workdir"] = str((path.parent / c["workdir"]).resolve())
    m, t = c["metad"], c["time"]
    if m["biasfactor"] <= 1:
        raise Err("metad.biasfactor must be larger than 1")
    if min(m["height"], m["pace_ps"], t["probe_ns"], t["first_ns"], t["extend_ns"]) <= 0:
        raise Err("heights and times must be positive")
    groups = read_ndx(c["ndx"])
    if not c["group1"] and not c["group2"] and len(groups) == 2:
        c["group1"], c["group2"] = groups
    for k in ("group1", "group2"):
        if c[k] and c[k] not in groups:
            raise Err(f"{k} = '{c[k]}' is not in the index file. Groups there: {', '.join(groups)}")
    c["cvs"] = parse_cvs(c, groups)
    pe = c["plumed_extra"]
    pe = [pe] if isinstance(pe, str) else pe
    if pe is not None and not (isinstance(pe, list) and all(isinstance(x, str) for x in pe)):
        raise Err("plumed_extra must be a list of PLUMED input lines")
    c["plumed_extra"] = [x.rstrip() for x in pe] if pe else []
    fix_run(c)
    a = c["analysis"]
    if str(a["zero"]).lower() not in ("auto", "far", "min"):
        raise Err("analysis.zero must be auto, far or min")
    if int(a["bins_2d"]) < 10:
        raise Err("analysis.bins_2d must be at least 10")
    return c


def fix_run(c):
    """YAML turns on/off into True/False; accept both spellings."""
    g = c["run"]["gpu"]
    g = "on" if g is True else "off" if g is False else str(g).lower()
    if g not in ("auto", "on", "off"):
        raise Err("run.gpu must be auto, on or off")
    c["run"]["gpu"] = g
    if c["run"]["ntomp"] is not None and int(c["run"]["ntomp"]) < 1:
        raise Err("run.ntomp must be at least 1")


def wd(c, *parts):
    return Path(c["workdir"]).joinpath(*parts)


# ------------------------------------------------------------------ file helpers
def read_ndx(path):
    out, cur = {}, None
    for line in Path(path).read_text().splitlines():
        line = line.split(";")[0].strip()
        if line.startswith("["):
            cur = line.strip("[] \t")
            out[cur] = []          # a repeated name: the last one wins
        elif line and cur is not None:
            out[cur] += [int(x) for x in line.split()]
    return out


def write_ndx(path, groups):
    with open(path, "w") as fh:
        for name, atoms in groups.items():
            fh.write(f"[ {name} ]\n")
            for i in range(0, len(atoms), 15):
                fh.write(" ".join(map(str, atoms[i:i + 15])) + "\n")


def box_vectors(gro):
    v = [float(x) for x in Path(gro).read_text().rstrip().splitlines()[-1].split()]
    v += [0.0] * (9 - len(v))
    return np.array([[v[0], v[3], v[4]], [v[5], v[1], v[6]], [v[7], v[8], v[2]]])


def min_image_limit(gro):
    """Half the shortest lattice vector: the largest distance that is unambiguous."""
    b = box_vectors(gro)
    return 0.5 * min(np.linalg.norm(np.dot(n, b))
                     for n in itertools.product((-1, 0, 1), repeat=3) if any(n)), b[2, 2]


def has_velocities(gro):
    line = Path(gro).read_text().splitlines()[2]
    return len(line.rstrip()) > 20 + 3 * 8 + 5


def table(path, ncol):
    """Read COLVAR/HILLS/xvg; keep complete rows, one per time (the latest)."""
    rows = {}
    with open(path, errors="replace") as fh:
        for line in fh:
            if line[0] in "#@":
                continue
            f = line.split()
            if len(f) >= ncol:
                try:
                    r = [float(x) for x in f[:ncol]]
                except ValueError:
                    continue
                rows[round(r[0], 4)] = r
    return np.array([rows[k] for k in sorted(rows)]).reshape(-1, ncol)


def norm(k):
    return k.strip().lower().replace("_", "-")


def read_mdp(text):
    out = {}
    for line in text.splitlines():
        line = line.split(";")[0]
        if "=" in line:
            k, v = line.split("=", 1)
            out[norm(k)] = v.strip()
    return out


def write_mdp(path, o):
    Path(path).write_text("; written by metadgen\n" + "".join(f"{k:<26}= {v}\n" for k, v in o.items()))


# ------------------------------------------------------------------ gromacs
def find_kernel(c):
    if c["run"]["plumed_kernel"]:
        p = Path(c["run"]["plumed_kernel"]).expanduser()
        if not p.exists():
            raise Err(f"run.plumed_kernel not found: {p}")
        return str(p)
    e = os.environ.get("PLUMED_KERNEL")
    if e and Path(e).exists():
        return e
    if e:
        print(f"note: PLUMED_KERNEL={e} does not exist, ignoring it")
    roots = []
    for exe in ("plumed", shlex.split(c["run"]["gmx"])[0]):
        w = shutil.which(exe)
        if w:
            roots += [Path(w).parent.parent, Path(w).resolve().parent.parent]
    if os.environ.get("CONDA_PREFIX"):
        roots.append(Path(os.environ["CONDA_PREFIX"]))
    for r in roots:
        for sub in ("lib", "lib64"):
            hit = glob.glob(str(r / sub / "lib[pP]lumedKernel.*"))
            if hit:
                return hit[0]
    return None


def gmx(c, args, cwd, log, stdin=""):
    cmd = shlex.split(c["run"]["gmx"]) + [str(a) for a in args]
    env = os.environ.copy()
    for k_, v_ in (c["run"]["env"] or {}).items():
        env[str(k_)] = os.path.expandvars(os.path.expanduser(str(v_)))
    k = find_kernel(c)
    if k:
        env["PLUMED_KERNEL"] = k
    wd(c, "logs").mkdir(parents=True, exist_ok=True)
    try:
        p = subprocess.run(cmd, cwd=cwd, env=env, input=stdin, text=True,
                           encoding="utf-8", errors="replace",   # odd characters in GROMACS output must not crash us
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except FileNotFoundError:
        raise Err(f"cannot run '{cmd[0]}'. Load GROMACS first, or give its name: --gmx NAME "
                  "(or run.gmx in the config file).")
    lf = wd(c, "logs", log + ".log")
    with open(lf, "a") as fh:
        fh.write(f"$ {' '.join(map(shlex.quote, cmd))}\n{p.stdout}\n")
    if p.returncode:
        i = p.stdout.find("rror")
        msg = p.stdout[max(0, i - 200):i + 1200] if i >= 0 else p.stdout[-1200:]
        raise Err(f"'gmx {args[0]}' failed. Full log: {lf}\n---\n{msg.strip()}")
    return p.stdout


def gmx_info(c):
    """Output of 'gmx --version' (asked once)."""
    if "_info" not in c:
        wd(c).mkdir(parents=True, exist_ok=True)
        c["_info"] = gmx(c, ["--version"], wd(c), "version")
    return c["_info"]


def gpu_support(c):
    m = re.search(r"GPU support:\s*(\S+)", gmx_info(c))
    return m.group(1) if m else "unknown"


def gpu_possible(c):
    """True when the user did not switch the GPU off and this GROMACS was built with GPU support."""
    return c["run"]["gpu"] != "off" and gpu_support(c).lower() not in ("disabled", "none")


GPU_SETS = [["-nb", "gpu", "-pme", "gpu", "-bonded", "gpu", "-update", "gpu"],
            ["-nb", "gpu", "-pme", "gpu", "-bonded", "gpu"],
            ["-nb", "gpu", "-pme", "gpu"],
            ["-nb", "gpu"]]
OWN_GPU_OPTS = ("-nb", "-pme", "-bonded", "-update", "-pmefft", "-gputasks")


def gpu_reason(text):
    """Why did GROMACS refuse the GPU options? Short text for the user."""
    m = re.search(r"not satisfied:\s*\n((?:[ \t]+\S.*\n?)+)", text)
    if m:
        return " ".join(m.group(1).split())[:400]
    for line in text.splitlines():
        if re.search(r"GPU|gpu", line) and re.search(r"cannot|can not|not |no ", line):
            return " ".join(line.split())[:300]
    i = text.find("rror")
    return " ".join(text[i:i + 300].split()) if i >= 0 else " ".join(text[-300:].split())


def mdrun_args(c, name, plumed, cpi=False, gpu=()):
    r = c["run"]
    a = ["mdrun", "-deffnm", name, "-plumed", plumed]
    if "thread_mpi" in gmx_info(c):
        a += ["-ntmpi", "1"]       # PLUMED does not work with several thread-MPI ranks
    if r["ntomp"]:
        a += ["-ntomp", str(r["ntomp"])]
    if gpu:
        if r["gpu_id"] is not None:
            a += ["-gpu_id", str(r["gpu_id"])]
        a += list(gpu)
    if cpi:
        a += ["-cpi", f"{name}.cpt"]
    return a + shlex.split(r["mdrun_extra"] or "")


def user_sets_gpu_options(c):
    return any(t in OWN_GPU_OPTS for t in shlex.split(c["run"]["mdrun_extra"] or ""))


def decide_gpu(c, tpr, plumed_text):
    """Find the fastest GPU option set that this GROMACS accepts for this system. Saved in gpu_flags.json."""
    r, d = c["run"], wd(c, "00_check")
    d.mkdir(parents=True, exist_ok=True)
    res = {"key": gpu_key(c), "flags": [], "note": ""}
    if user_sets_gpu_options(c):
        res["note"] = "you set -nb/-pme/-update yourself in run.mdrun_extra, so I add nothing"
    elif r["gpu"] == "off":
        res["note"] = "run.gpu is off: CPU only"
    elif not gpu_possible(c):
        if r["gpu"] == "on":
            raise Err("run.gpu is 'on' but this GROMACS was built without GPU support. Load a GPU build of "
                      "GROMACS (e.g. --gmx gmx_2025) or set run.gpu: auto.")
        res["note"] = "this GROMACS was built without GPU support: CPU only"
    else:
        shutil.copy(tpr, d / "gpu_test.tpr")
        (d / "gpu_plumed.dat").write_text(plumed_text)
        reasons = []
        for fl in GPU_SETS:
            try:
                args = mdrun_args(c, "gpu_test", "gpu_plumed.dat", gpu=fl)
                gmx(c, [args[0], "-s", "gpu_test.tpr", "-nsteps", "0"] + args[1:], d, "gpu_test")
            except Err as e:
                reasons.append((fl, gpu_reason(str(e))))
                continue
            res["flags"] = fl
            break
        if res["flags"]:
            if res["flags"] != GPU_SETS[0] and reasons:
                res["note"] = "update and constraints stay on the CPU because: " + reasons[0][1]
        else:
            why = reasons[-1][1] if reasons else "unknown"
            if r["gpu"] == "on":
                raise Err(f"run.gpu is 'on' but GROMACS cannot use a GPU here: {why}\n"
                          f"(details: {wd(c, 'logs', 'gpu_test.log')})")
            res["note"] = f"no usable GPU, running on the CPU. GROMACS said: {why}"
    wd(c, "gpu_flags.json").write_text(json.dumps(res, indent=1))
    return res


def gpu_key(c):
    r = c["run"]
    return [r["gmx"], r["gpu"], r["gpu_id"], r["ntomp"], r["mdrun_extra"]]


def gpu_known_unusable(c):
    """True when check already found that no GPU can be used here (then the thermostat is not changed)."""
    f = wd(c, "gpu_flags.json")
    if not f.exists():
        return False
    r = json.loads(f.read_text())
    return r.get("key") == gpu_key(c) and not r["flags"]


def gpu_flags(c, name, cwd):
    f = wd(c, "gpu_flags.json")
    if f.exists():
        res = json.loads(f.read_text())
        if res.get("key") == gpu_key(c):
            return res["flags"]
    # not decided yet (or the settings changed): decide now with the real run file
    res = decide_gpu(c, Path(cwd) / f"{name}.tpr", plumed_cvs(c) + "PRINT ARG=" + ",".join(
        q["name"] for q in c["cvs"]) + " STRIDE=1 FILE=gpu_colvar\n")
    return res["flags"]


def mdrun(c, name, plumed, cwd, cpi=False):
    gmx(c, mdrun_args(c, name, plumed, cpi, gpu_flags(c, name, cwd)), cwd, f"{name}_mdrun")


def grompp(c, mdp, conf, out, cwd, extra=()):
    return gmx(c, ["grompp", "-f", mdp, "-c", conf, "-p", c["top"], "-n", wd(c, "index.ndx"),
                   "-o", out, "-po", "mdout.mdp", *extra]
               + shlex.split(c["run"]["grompp_extra"] or ""), cwd, f"{Path(out).stem}_grompp")


def cpt_time(c, name, cwd):
    if not (Path(cwd) / f"{name}.cpt").exists():
        return None
    m = re.findall(r"time\s+([\d.eE+-]+)", gmx(c, ["check", "-f", f"{name}.cpt"], cwd, "check_cpt"))
    if not m:
        raise Err(f"could not read the time in {name}.cpt")
    return float(m[-1])


def performance(path):
    """ns/day of every mdrun segment in a GROMACS log, and whether the update ran on the GPU."""
    p = Path(path)
    if not p.exists():
        return {"ns_per_day": [], "update_on_cpu_because": None}
    t = p.read_text()
    out = [float(x) for x in re.findall(r"^Performance:\s+([\d.]+)", t, re.M)]
    m = re.search(r"Update task can not run on the GPU, because the following condition\(s\) were not "
                  r"satisfied:\s*\n((?:[ \t]+\S.*\n?)+)", t)
    dev = re.search(r"PP task will update and constrain coordinates on the (CPU|GPU)", t)
    return {"ns_per_day": out, "update_on_cpu_because": " ".join(m.group(1).split()) if m else None,
            "update_device": dev.group(1) if dev else None}


# ------------------------------------------------------------------ mdp
def detect_ff(c):
    """Recognise the force field from [ defaults ] of the fully expanded topology."""
    d = wd(c, "00_check")
    lines = [x.split(";")[0].strip() for x in (d / "processed.top").read_text().splitlines()]
    i = next(i for i, x in enumerate(lines) if re.match(r"\[\s*defaults\s*\]", x))
    f = next(x for x in lines[i + 1:] if x and not x.startswith("#")).split()
    comb = f[1]
    lj, qq = (float(f[3]), float(f[4])) if len(f) >= 5 else (1.0, 1.0)
    if comb == "3" and lj == 0.5 and qq == 0.5:
        return "opls"
    if comb == "2" and lj == 0.5 and abs(qq - 0.8333) < 0.001:
        return "amber"
    if comb == "2" and len(f) >= 5 and f[2].lower() == "yes" and lj == qq == 1.0:
        return "charmm"
    if comb == "2" and (len(f) < 3 or f[2].lower() == "no"):
        return "martini3"
    raise Err(f"force field not recognised from [ defaults ] = {' '.join(f)}. "
              "Give your own mdp file (setting 'mdp'), or set built_in_mdp.forcefield.")


def base_mdp(c):
    """Physics settings, either the user's own mdp (cleaned) or built-in ones. Returns (dict, T, notes)."""
    notes = []
    if c["mdp"]:
        o = read_mdp(Path(c["mdp"]).read_text())
        if o.get("integrator", "md").lower() not in ("md", "sd", "md-vv", "md-vv-avek", "bd"):
            raise Err(f"your mdp has integrator = {o['integrator']}; give an NPT/NVT/production mdp instead")
        if "POSRES" in o.get("define", "").upper():
            o["define"] = " ".join(x for x in o["define"].split() if "POSRES" not in x.upper())
            notes.append("removed position restraints (define = -DPOSRES) from your mdp")
        gone = [k for k in o if k.startswith(("pull", "awh", "annealing", "gen-", "simulated-temp"))]
        if any(k.startswith("pull") for k in gone):
            notes.append("removed the pull settings from your mdp (PLUMED does this job now)")
        for k in gone + ["nsteps", "tinit", "init-step", "continuation", "unconstrained-start"]:
            o.pop(k, None)
        o.setdefault("dt", "0.001")
        keep = str(c["run"]["gpu_thermostat"]).lower() == "keep"
        if not keep and o.get("tcoupl", "no").lower() in ("nose-hoover", "andersen", "andersen-massive") \
                and gpu_possible(c) and not gpu_known_unusable(c):
            new = str(c["run"]["gpu_thermostat"])
            notes.append(f"thermostat changed from {o['tcoupl']} to {new}, because {o['tcoupl']} cannot run on the "
                         "GPU (same temperature distribution). Keep yours with run.gpu_thermostat: keep")
            o["tcoupl"] = new
        temps = o.get("ref-t", "").split()
        if not temps:
            raise Err("your mdp has no ref-t (temperature)")
        if len(set(map(float, temps))) > 1:
            notes.append(f"your mdp has several temperatures; PLUMED uses the first, {temps[0]} K")
        return o, float(temps[0]), notes

    b = c["built_in_mdp"]
    ff = b["forcefield"] if b["forcefield"] != "auto" else detect_ff(c)
    if ff not in ("opls", "amber", "charmm", "martini3"):
        raise Err(f"unknown built_in_mdp.forcefield '{ff}'")
    notes.append(f"no mdp given: using built-in {ff.upper()} settings. Check them in 02_metad/metad.mdp")
    o = {"integrator": "md", "cutoff-scheme": "Verlet", "nstlist": 20, "pbc": "xyz"}
    if ff == "martini3":
        o.update({"dt": 0.02, "coulombtype": "reaction-field", "rcoulomb": 1.1, "epsilon-r": 15,
                  "epsilon-rf": 0, "vdwtype": "cutoff", "vdw-modifier": "Potential-shift-verlet",
                  "rvdw": 1.1, "constraints": "none"})
    else:
        o.update({"dt": 0.002, "coulombtype": "PME", "constraints": "h-bonds",
                  "constraint-algorithm": "lincs"})
        if ff == "charmm":
            o.update({"rcoulomb": 1.2, "rvdw": 1.2, "vdwtype": "cutoff", "vdw-modifier": "force-switch",
                      "rvdw-switch": 1.0, "DispCorr": "no"})
        else:
            o.update({"rcoulomb": 1.0, "rvdw": 1.0, "vdwtype": "cutoff", "DispCorr": "EnerPres"})
    T = float(b["temperature"])
    o.update({"tcoupl": "V-rescale", "tc-grps": "System", "tau-t": 1.0, "ref-t": T})
    p = b["pressure"]
    if p == "auto":
        p = "isotropic" if any(q["type"] == "distance" for q in c["cvs"]) else "none"
    comp = "3e-4" if ff == "martini3" else "4.5e-5"
    if p in ("none", None, False):
        o["pcoupl"] = "no"
    elif p in ("isotropic", "semiisotropic"):
        n = 1 if p == "isotropic" else 2
        o.update({"pcoupl": "C-rescale", "pcoupltype": p, "tau-p": 5.0 if ff != "martini3" else 12.0,
                  "ref-p": " ".join(["1.0"] * n), "compressibility": " ".join([comp] * n)})
    else:
        raise Err("built_in_mdp.pressure must be auto, isotropic, semiisotropic or none")
    return o, T, notes


def run_mdp(o, ns, first, out_ps):
    o = dict(o)
    dt = float(o["dt"])
    every = max(1, round(out_ps / dt))
    o.update({"nsteps": round(ns * 1000 / dt), "nstxout": 0, "nstvout": 0, "nstfout": 0,
              "nstxout-compressed": every, "nstenergy": every, "nstlog": every,
              "nstcalcenergy": min(100, every)})
    if every % o["nstcalcenergy"]:
        o["nstcalcenergy"] = every
    o["continuation"] = "no" if first == "new_vel" else "yes"
    o["gen-vel"] = "no"
    if first == "new_vel":
        o.update({"gen-vel": "yes", "gen-temp": str(o["ref-t"]).split()[0], "gen-seed": -1})
    return o


# ------------------------------------------------------------------ plumed
def plumed_cvs(c):
    """PLUMED lines that define every CV (labels = the CV names)."""
    ndx = wd(c, "index.ndx")
    groups, whole, body, done = [], [], [], set()
    lab = lambda s: re.sub(r"\W", "_", s)

    def grp(n):
        l = f"mg_{lab(n)}"
        if l not in done:
            groups.append(f"{l}: GROUP NDX_FILE={ndx} NDX_GROUP={n}")
            done.add(l)
        return l

    def com(n):
        g, l = grp(n), f"mg_c_{lab(n)}"
        if l not in done:
            body.append(f"{l}: COM ATOMS={g}")
            done.add(l)
        return l

    for q in c["cvs"]:
        n, t = q["name"], q["type"]
        if t == "distance":
            body.append(f"{n}: DISTANCE ATOMS={com(q['group1'])},{com(q['group2'])}")
        elif t in ("x", "y", "z"):
            body.append(f"{n}_v: DISTANCE ATOMS={com(q['group1'])},{com(q['group2'])} COMPONENTS")
            body.append(f"{n}: COMBINE ARG={n}_v.{t} PERIODIC=NO")
        elif t == "gyration":
            g = grp(q["group"])
            if q["whole"]:
                whole.append(f"WHOLEMOLECULES ENTITY0={g}")
            body.append(f"{n}: GYRATION TYPE=RADIUS ATOMS={g}")
        elif t == "coordination":
            body.append(f"{n}: COORDINATION GROUPA={grp(q['group1'])} GROUPB={grp(q['group2'])} "
                        f"R_0={q['r0']} D_0={q['d0']} NN={q['nn']} MM={q['mm']}")
        elif t == "angle":
            body.append(f"{n}: ANGLE ATOMS={','.join(map(str, q['atoms']))}")
        elif t == "torsion":
            body.append(f"{n}: TORSION ATOMS={','.join(map(str, q['atoms']))}")
        else:
            body += q["lines"]
    body += c.get("plumed_extra") or []
    head = ["# COM makes each group whole across the box edges by itself"] if any(
        x.startswith("mg_c_") for x in done) else []
    return "\n".join(groups + whole + head + body) + "\n"


def plumed_walls(c, cvs):
    k, s = c["metad"]["wall_k"], ""
    for q in cvs:
        if q.get("walls_hi") and q["max"] is not None:
            s += f"mg_up_{q['name']}: UPPER_WALLS ARG={q['name']} AT={q['max']} KAPPA={k}\n"
        if q.get("walls_lo") and q["min"] is not None:
            s += f"mg_lo_{q['name']}: LOWER_WALLS ARG={q['name']} AT={q['min']} KAPPA={k}\n"
    return "\n" + s if s else ""


def plumed_metad(c, P, restart):
    m, cs = c["metad"], P["cvs"]
    j = lambda key, f=repr: ",".join(f(q[key]) for q in cs)
    s = ("RESTART\n" if restart else "") + plumed_cvs(c) + plumed_walls(c, cs)
    s += (f"\nmetad: METAD ...\n  ARG={','.join(q['name'] for q in cs)}\n  HEIGHT={m['height']}\n"
          f"  SIGMA={j('sigma')}\n  PACE={P['pace']}\n  BIASFACTOR={m['biasfactor']}\n  TEMP={P['T']}\n"
          f"  GRID_MIN={j('grid_min')}\n  GRID_MAX={j('grid_max')}\n"
          f"  GRID_SPACING={j('spacing', lambda v: f'{v:.5f}')}\n  FILE=HILLS\n...\n"
          f"\nPRINT ARG={','.join(q['name'] for q in cs)},metad.bias STRIDE={max(1, P['pace'] // 5)} FILE=COLVAR\n")
    return s


# ------------------------------------------------------------------ stages
def smoke_test(c, d):
    """Start GROMACS with PLUMED for 0 steps. Finds library problems in seconds, not after the probe."""
    shutil.copy(d / "check.tpr", d / "smoke.tpr")
    names = ",".join(q["name"] for q in c["cvs"])
    (d / "smoke_plumed.dat").write_text(plumed_cvs(c) + f"PRINT ARG={names} STRIDE=1 FILE=smoke_colvar\n")
    args = mdrun_args(c, "smoke", "smoke_plumed.dat")        # plain CPU run: only PLUMED is tested here
    try:
        gmx(c, args, d, "smoke_mdrun")
    except Err as e:
        t = str(e)
        hint = ""
        if "CXXABI" in t or "GLIBCXX" in t:
            hint = ("\n\nWHY: GROMACS uses an older C++ library than your PLUMED needs. Fix: add this to metad.yaml\n"
                    "(use the folder of the conda environment where PLUMED is installed):\n"
                    "run:\n  env:\n    LD_PRELOAD: /path/to/conda/envs/NAME/lib/libstdc++.so.6\n"
                    "Find the folder with:  dirname $(dirname $(which plumed))")
        elif "PLUMED" in t:
            hint = "\n\nWHY: GROMACS could not start PLUMED. Check run.plumed_kernel in metad.yaml " \
                   "(or give --plumed-kernel PATH)."
        raise Err("GROMACS with PLUMED does not start.\n" + t + hint)
    print("start test: GROMACS + PLUMED work together")


def cv_text(q):
    t = q["type"]
    if t in ("distance", "x", "y", "z"):
        what = "distance" if t == "distance" else f"{t}-part of the vector"
        return f"{what} between the centres of mass of {q['group1']} and {q['group2']}"
    return {"gyration": f"radius of gyration of {q.get('group')}",
            "coordination": f"coordination number {q.get('group1')} - {q.get('group2')} (r0 {q.get('r0')} nm)",
            "angle": f"angle of atoms {q.get('atoms')}", "torsion": f"torsion of atoms {q.get('atoms')}",
            "plumed": "your own PLUMED definition"}[t]


def do_check(c):
    d = wd(c, "00_check")
    d.mkdir(parents=True, exist_ok=True)
    wd(c, "gpu_flags.json").unlink(missing_ok=True)          # decide again on this machine
    v = re.search(r"GROMACS version:\s*(\S+)", gmx_info(c))
    print(f"GROMACS   {v.group(1) if v else '?'}   (GPU support: {gpu_support(c)})")
    if "-plumed" not in gmx(c, ["mdrun", "-h"], d, "version"):
        raise Err("this GROMACS has no '-plumed' option. Use GROMACS 2025 or newer, "
                  "or an older one patched with PLUMED.")
    k = find_kernel(c)
    if not k:
        raise Err("PLUMED library not found. Find it with:  find / -name 'lib*lumedKernel.so' 2>/dev/null\n"
                  "then set run.plumed_kernel in metad.yaml to that path (or --plumed-kernel PATH). "
                  "No file found? Install it:  conda install -c conda-forge plumed")
    try:
        import ctypes
        ctypes.CDLL(k)
    except OSError as e:
        raise Err(f"PLUMED library found but it cannot be loaded: {k}\n{e}\n"
                  "Install PLUMED and GROMACS together in one conda environment, or set run.plumed_kernel.")
    print(f"PLUMED    {k}")

    # complete index: GROMACS default groups + yours (yours win)
    gmx(c, ["make_ndx", "-f", c["gro"], "-o", "default.ndx"], d, "make_ndx", stdin="q\n")
    g = read_ndx(d / "default.ndx")
    g.update(read_ndx(c["ndx"]))
    write_ndx(wd(c, "index.ndx"), g)
    for q in c["cvs"]:
        for key in ("group", "group1", "group2"):
            if key in q:
                print(f"group     {q[key]} ({len(g[q[key]])} atoms)  [cv {q['name']}]")
        print(f"cv        {q['name']}: {cv_text(q)}")

    # does gro + top + ff work together?  (throw-away tpr, warnings ignored here only)
    write_mdp(d / "check.mdp", {"integrator": "md", "nsteps": 0, "rcoulomb": 0.5, "rvdw": 0.5})
    gmx(c, ["grompp", "-f", "check.mdp", "-c", c["gro"], "-p", c["top"], "-o", "check.tpr",
            "-pp", "processed.top", "-po", "mdout.mdp", "-maxwarn", "20"], d, "check_grompp")
    o, T, notes = base_mdp(c)
    smoke_test(c, d)
    print(f"Temp.     {T:g} K, timestep {o['dt']} ps")
    B = box_vectors(c["gro"])
    lim, lz = min_image_limit(c["gro"])
    ax = {"x": B[0, 0], "y": B[1, 1], "z": B[2, 2]}
    for q in c["cvs"]:
        if q["type"] == "distance":
            print(f"Box       largest safe distance {lim:.2f} nm")
            if q["max"] and q["max"] >= lim:
                raise Err(f"cv.max = {q['max']} nm must be below {lim:.2f} nm (half the box). "
                          "Use a smaller cv.max or a bigger box.")
        elif q["type"] in ax and max(abs(q["min"]), abs(q["max"])) >= ax[q["type"]] / 2:
            raise Err(f"cv.min/cv.max must stay within +-{ax[q['type']] / 2:.2f} nm (half the box in {q['type']})")
    # GPU: which options does this GROMACS accept for this system?
    write_mdp(d / "gpu_test.mdp", run_mdp(o, 0.01, "keep", 1))
    grompp(c, "gpu_test.mdp", c["gro"], "gpu_test_in.tpr", d, ["-maxwarn", "20"])
    names = ",".join(q["name"] for q in c["cvs"])
    res = decide_gpu(c, d / "gpu_test_in.tpr", plumed_cvs(c) + f"PRINT ARG={names} STRIDE=1 FILE=gpu_colvar\n")
    print("GPU       " + (("using " + " ".join(res["flags"])) if res["flags"] else "not used"))
    if res["note"]:
        print(f"          {res['note']}")
    if not res["flags"]:
        o, T, notes = base_mdp(c)            # no GPU: your own thermostat is kept
    for n in notes:
        print(f"note: {n}")
    return o, T


def check_distance(c, d, g1, g2, comp):
    """Distance (or x/y/z part) between mass centres in probe.gro, without using atom order.
    Every atom is placed next to the group's circular mean, a point that ignores box edges."""
    L = (d / "probe.gro").read_text().rstrip().splitlines()
    box = box_vectors(d / "probe.gro")
    mass = {int(r[0]) + 1: r[1] for r in np.loadtxt(d / "masses", comments="#", usecols=(0, 1), ndmin=2)}
    g, com, fits = read_ndx(wd(c, "index.ndx")), [], True
    for name in (g1, g2):
        ids = g[name]
        X = np.array([[float(L[i + 1][20 + 8 * k:28 + 8 * k]) for k in range(3)] for i in ids])
        m = np.array([mass[i] for i in ids])
        f = X @ np.linalg.inv(box)
        mid = np.angle((m[:, None] * np.exp(2j * np.pi * f)).sum(0)) / (2 * np.pi)
        f = mid + (f - mid) - np.round(f - mid)
        fits &= bool((np.ptp(f, axis=0) < 0.5).all())
        com.append((m[:, None] * f).sum(0) / m.sum())
    df = com[1] - com[0]
    df -= np.round(df)
    vec = min((np.dot(df + n, box) for n in itertools.product((-1, 0, 1), repeat=3)), key=np.linalg.norm)
    return float(vec["xyz".index(comp)] if comp else np.linalg.norm(vec)), fits


def grid_limits(p, box):
    """PLUMED grid for the hills. Wider than the walls, so one odd frame cannot crash the run."""
    t, s = p["type"], p["sigma"]
    if p["periodic"]:
        return p["min"], p["max"]
    if t == "distance":
        bound = 0.5 * float(np.sqrt(sum(np.abs(box[:, i]).sum() ** 2 for i in range(3))))
        return 0.0, max(p["max"] + 1.0, bound)
    if t in ("x", "y", "z"):
        b = 0.5 * float(np.abs(box[:, "xyz".index(t)]).sum())
        return min(p["min"], -b) - 0.2, max(p["max"], b) + 0.2
    if t == "angle":
        return p["min"] - 0.1, p["max"] + 0.1
    lo_w = p["min"] if p["min"] is not None else NATURAL_LO.get(t, 0.0)
    pad = max(0.25 * (p["max"] - lo_w), 5 * s)
    return (p["min"] - pad if p["min"] is not None else NATURAL_LO.get(t, lo_w - pad)), p["max"] + pad


def fit_grid(cvs):
    """Hill grid spacing sigma/5; for 2D maps the grid must stay a reasonable size."""
    for q in cvs:
        q["spacing"] = q["sigma"] / 5
    if len(cvs) < 2:
        return
    npts = lambda: float(np.prod([(q["grid_max"] - q["grid_min"]) / q["spacing"] for q in cvs]))
    if npts() > 4e6:
        f = math.sqrt(npts() / 4e6)
        for q in cvs:
            q["spacing"] = min(q["spacing"] * f, q["sigma"] / 2)
    if npts() > 8e6:
        for q in cvs:
            if q["walls_hi"]:
                q["grid_max"] = q["max"] + 5 * q["sigma"]
            if q["walls_lo"]:
                q["grid_min"] = q["min"] - 5 * q["sigma"]
        print("note: the 2D hill grid was large, so it now ends 5 hill widths beyond the walls")


def block_std(x):
    n = max(1, len(x) // 10)
    return float(np.median([x[i:i + n].std() for i in range(0, len(x) - n + 1, n)]))


def build_cv_params(c, X, box, lim):
    """Per CV: range, hill width and grid from the probe run (X columns = CVs)."""
    out = []
    for i, q in enumerate(c["cvs"]):
        x = X[:, i]
        p = {k: q[k] for k in ("name", "type", "unit", "periodic", "min", "max", "walls_lo", "walls_hi")}
        stats = {"probe_mean": float(x.mean()), "probe_std": block_std(x), "probe_min": float(x.min()),
                 "probe_max": float(x.max())}
        if q["type"] == "distance" and p["max"] is None:
            p["max"] = round(min(lim - 0.15, float(np.median(x)) + 2.0), 2)
            p["walls_hi"] = True
        if q["need_max"] and p["max"] is None:
            raise Err(f"cv '{q['name']}' ({q['type']}): set 'max' (upper wall). In the probe run it went from "
                      f"{x.min():.3g} to {x.max():.3g} (mean {x.mean():.3g}, std {stats['probe_std']:.3g}). "
                      "Choose a value well above what you want to explore; then run again (the probe is not repeated).")
        if (p["walls_hi"] and x[-1] > p["max"] + (0.15 if q["unit"] == "nm" else 0.1 * abs(p["max"] - x.min()))) or \
           (p["walls_lo"] and x[-1] < p["min"] - (0.15 if q["unit"] == "nm" else 0.1 * abs(x.max() - p["min"]))):
            raise Err(f"cv '{q['name']}' is at {x[-1]:.3g} at the end of the probe, outside the allowed range "
                      f"({p['min']} to {p['max']}). Change min/max, or use a bigger box.")
        lo, hi = CV_SIGMA["distance" if (q["type"] == "plumed" and q["unit"] == "nm") else q["type"]]
        sig = q["sigma"] or c["metad"]["sigma"]
        if not sig:
            sig = 0.5 * stats["probe_std"]
            sig = max(sig, lo) if hi is None else float(np.clip(sig, lo, hi))
            if sig <= 0:
                raise Err(f"cv '{q['name']}' did not change at all in the probe run. Is it defined correctly? "
                          "Or set 'sigma' yourself.")
            sig = round(float(sig), 4 if sig < 1 else 3)
        p["sigma"] = float(sig)
        p["grid_min"], p["grid_max"] = grid_limits(p, box)
        p.update(stats)
        out.append(p)
    fit_grid(out)
    return out


def upgrade_params(c, P):
    """Settings saved by version 0.1 had one CV without a list. Convert them (nothing is recomputed)."""
    if "cvs" in P:
        return P
    q = c["cvs"][0]
    p = {k: q[k] for k in ("name", "type", "unit", "periodic", "walls_lo", "walls_hi")}
    p.update({"min": P["min"], "max": P["max"], "sigma": P["sigma"], "probe_mean": P["probe_mean"],
              "probe_std": P["probe_std"]})
    pg = wd(c, "01_probe", "probe.gro")
    p["grid_min"], p["grid_max"] = grid_limits(p, box_vectors(pg if pg.exists() else c["gro"]))
    p["walls_hi"] = p["max"] is not None
    fit_grid([p])
    P = dict(P)
    P["cvs"] = [p]
    return P


def do_probe(c):
    d = wd(c, "01_probe")
    pf = wd(c, "params.json")
    if pf.exists():
        P = upgrade_params(c, json.loads(pf.read_text()))
        now = {k: str(v) for k, v in base_mdp(c)[0].items()}
        if now != P["mdp"]:
            print("WARNING: the mdp or GPU settings changed after the probe. The saved settings (params.json) are "
                  "still used,\n         so the change has NO effect in this working directory. To use the new "
                  "settings, start a new workdir\n         (or delete params.json, 01_probe and 02_metad "
                  "to start from scratch).", file=sys.stderr)
        return P
    o, T = do_check(c)
    d.mkdir(parents=True, exist_ok=True)
    dt = float(o["dt"])
    pace = max(1, round(c["metad"]["pace_ps"] / dt))
    lim = min_image_limit(c["gro"])[0]
    names = [q["name"] for q in c["cvs"]]
    if not (d / "probe.gro").exists():
        ns = c["time"]["probe_ns"]
        print(f"\nprobe: {ns} ns of normal MD ...", flush=True)
        first = "keep" if has_velocities(c["gro"]) else "new_vel"
        write_mdp(d / "probe.mdp", run_mdp(o, ns, first, 5))
        grompp(c, "probe.mdp", c["gro"], "probe.tpr", d)
        stride = max(1, round(0.5 / dt))
        # the walls are on here too, so weakly bound groups cannot drift out of range
        pw = []
        for q in c["cvs"]:
            w = dict(q)
            if q["type"] == "distance":
                w["max"], w["walls_hi"] = q["max"] or round(lim - 0.15, 3), True
            pw.append(w)
        (d / "plumed.dat").write_text(plumed_cvs(c) + plumed_walls(c, pw) +
                                      f"PRINT ARG={','.join(names)} STRIDE={stride} FILE=COLVAR\n"
                                      "DUMPMASSCHARGE FILE=masses\n")
        for f in d.glob("COLVAR*"):
            f.unlink()
        mdrun(c, "probe", "plumed.dat", d)
        perf = performance(d / "probe.log")
        if perf["ns_per_day"]:
            print(f"speed:    {perf['ns_per_day'][-1]:.1f} ns/day" +
                  (f"  (update on the CPU because: {perf['update_on_cpu_because']})"
                   if perf["update_on_cpu_because"] else ""))
    cv = table(d / "COLVAR", 1 + len(names))
    X = cv[:, 1:]

    # Independent check of the PLUMED distance on the last frame. Also right for groups made of many
    # molecules (e.g. a micelle) that cross the box edge.
    for i, q in enumerate(c["cvs"]):
        if q["type"] in ("distance", "x", "y", "z"):
            mine, fits = check_distance(c, d, q["group1"], q["group2"], None if q["type"] == "distance" else q["type"])
            print(f"check {q['name']}: PLUMED {X[-1, i]:.3f} nm, independent calculation {mine:.3f} nm")
            if not fits:
                print("note: a group is wider than half the box, so its centre is not well defined. Check it by eye.")
            elif abs(mine - X[-1, i]) > 0.05:
                raise Err("the two distances disagree. PLUMED could not make a group whole across the box edge. "
                          "List the atoms of each group molecule by molecule, or use a more compact group.")
    cvp = build_cv_params(c, X, box_vectors(d / "probe.gro"), lim)
    P = {"T": T, "dt": dt, "pace": pace, "cvs": cvp, "mdp": {k: str(v) for k, v in o.items()}}
    pf.write_text(json.dumps(P, indent=1))
    for p in cvp:
        print(f"probe done: {p['name']} {p['probe_mean']:.3f} {p['unit']}, fluctuation {p['probe_std']:.3f}")
        print(f"chosen:     {p['name']}: hill width {p['sigma']}" +
              (f", wall at {p['max']}" if p["walls_hi"] else "") + f", one hill per {pace} steps")
    return P


def trim(path, tmax):
    """Drop rows written after the checkpoint, so no hill is counted twice after a crash."""
    if not path.exists():
        return
    keep = []
    for line in path.read_text().splitlines(True):
        if not line.endswith("\n"):
            continue
        f = line.split()
        if line.startswith("#") or (f and float(f[0]) <= tmax + 1e-4):
            keep.append(line)
    path.write_text("".join(keep))


def metad_to(c, P, ns):
    """Run or continue metadynamics up to ns nanoseconds."""
    d = wd(c, "02_metad")
    d.mkdir(parents=True, exist_ok=True)
    goal = ns * 1000
    if not (d / "metad.tpr").exists():
        write_mdp(d / "metad.mdp", run_mdp(P["mdp"], ns, "keep", 10))
        pr = wd(c, "01_probe")
        grompp(c, "metad.mdp", pr / "probe.gro", "metad.tpr", d, ["-t", pr / "probe.cpt"])
    t = cpt_time(c, "metad", d)
    if t is not None and t >= goal - P["dt"]:
        return
    if t is not None:
        gmx(c, ["convert-tpr", "-s", "metad.tpr", "-until", goal, "-o", "new.tpr"], d, "extend")
        os.replace(d / "new.tpr", d / "metad.tpr")
        for f in ("HILLS", "COLVAR"):
            if not (d / f).exists():
                raise Err(f"{d / f} is missing, so the run cannot be continued safely")
            trim(d / f, t)
        print(f"metadynamics: continuing from {t / 1000:.2f} to {ns:g} ns ...", flush=True)
    else:
        for f in ("HILLS", "COLVAR"):
            (d / f).unlink(missing_ok=True)
        print(f"metadynamics: 0 to {ns:g} ns ...", flush=True)
    (d / "plumed.dat").write_text(plumed_metad(c, P, restart=t is not None))
    mdrun(c, "metad", "plumed.dat", d, cpi=t is not None)
    perf = performance(d / "metad.log")
    if perf["ns_per_day"]:
        print(f"speed:    {perf['ns_per_day'][-1]:.1f} ns/day")
    end = cpt_time(c, "metad", d)
    if end is None or end < goal - P["dt"]:
        raise Err(f"mdrun stopped early at {(end or 0) / 1000:.2f} ns. Run the same command again to continue.")


def do_run(c):
    P = do_probe(c)
    t = c["time"]
    ns, top = float(t["first_ns"]), max(float(t["max_ns"]), float(t["first_ns"]))
    done = cpt_time(c, "metad", wd(c, "02_metad")) if wd(c, "02_metad").exists() else None
    while done and ns < done / 1000 - 1e-6:      # extended in an earlier session
        ns = min(ns + t["extend_ns"], max(top, done / 1000))
    while True:
        metad_to(c, P, ns)
        r = do_analyze(c)
        if r["converged"]:
            return r
        if ns >= top - 1e-6:
            print(f"\nNOT converged at the maximum of {ns:g} ns. Raise time.max_ns and run again to continue.")
            return r
        ns = min(ns + t["extend_ns"], top)
        print(f"\nnot converged yet, extending to {ns:g} ns")


# ------------------------------------------------------------------ analysis
def hills_pmf(h, x, fractions=(1.0,), period=None):
    """Minus the sum of hills. For well-tempered runs PLUMED stores heights already scaled
    by g/(g-1), so this is the free energy itself (same as 'plumed sum_hills')."""
    out, v, a = [], np.zeros_like(x), 0
    for f in fractions:
        b = int(round(f * len(h)))
        for i in range(a, b, 2000):
            q = h[i:min(i + 2000, b)]
            dx = x[:, None] - q[:, 1]
            if period:
                dx -= period * np.round(dx / period)
            u = dx / q[:, 2]
            v += (q[:, 3] * np.exp(-0.5 * u * u)).sum(1)
        a = b
        out.append(-v.copy())
    return out


def hills_field_2d(h, gx, gy, per, tcuts):
    """Sum of 2D hills on a grid, after each time in tcuts (cumulative). Columns of h:
    time, x, y, sigma_x, sigma_y, height, biasfactor. Returns the (scaled) sum, not yet the free energy."""
    out, V, a = [], np.zeros((len(gx), len(gy))), 0
    for tc in tcuts:
        b = max(a, int(np.searchsorted(h[:, 0], tc, side="right")))
        for i in range(a, b, 1500):
            q = h[i:min(i + 1500, b)]
            dx = gx[:, None] - q[:, 1]
            dy = gy[:, None] - q[:, 2]
            if per[0]:
                dx -= per[0] * np.round(dx / per[0])
            if per[1]:
                dy -= per[1] * np.round(dy / per[1])
            V += (np.exp(-0.5 * (dx / q[:, 3]) ** 2) * q[:, 5]) @ np.exp(-0.5 * (dy / q[:, 4]) ** 2).T
        a = b
        out.append(V.copy())
    return out


def interp2(gx, gy, V, x, y):
    ix = np.clip(np.searchsorted(gx, x) - 1, 0, len(gx) - 2)
    iy = np.clip(np.searchsorted(gy, y) - 1, 0, len(gy) - 2)
    tx = np.clip((x - gx[ix]) / (gx[ix + 1] - gx[ix]), 0, 1)
    ty = np.clip((y - gy[iy]) / (gy[iy + 1] - gy[iy]), 0, 1)
    return (V[ix, iy] * (1 - tx) * (1 - ty) + V[ix + 1, iy] * tx * (1 - ty) +
            V[ix, iy + 1] * (1 - tx) * ty + V[ix + 1, iy + 1] * tx * ty)


def round_trips(x, near, far):
    state, n = None, 0
    for s in np.where(x < near, 0, np.where(x > far, 1, -1)):
        if s >= 0 and s != state:
            n += state is not None
            state = s
    return n // 2


def zero_with(f, ref):
    v = f[ref]
    v = v[np.isfinite(v)]
    return f - (v.mean() if len(v) else np.nanmin(f))


def count_jumps(cv):
    """Jumps of a CV between two printed frames that are larger than a quarter of its range: not physical."""
    n = 0
    for i in range(cv.shape[1] - 2):
        x = cv[:, 1 + i]
        rng = float(np.ptp(x))
        n += int((np.abs(np.diff(x)) > 0.25 * rng).sum()) if rng > 0 else 0
    return n


def analyze_1d(c, P, h, cv):
    p = P["cvs"][0]
    kT, g, s = KB * P["T"], float(c["metad"]["biasfactor"]), p["sigma"]
    dist = p["type"] == "distance"
    per = (p["max"] - p["min"]) if p["periodic"] else None
    vis = cv[:, 1]
    if p["periodic"]:
        lo, hi = p["min"], p["max"]
    else:
        lo = float(np.percentile(vis, 0.1))
        if p["walls_lo"]:
            lo = max(lo, p["min"] + 2 * s)
        hi = float(vis.max())
        if p["walls_hi"]:
            hi = min(hi, p["max"] - 2 * s)
    wid = max(1e-9, (hi - lo) / 400) if not dist else 0.01
    nb = max(20, min(400, int((hi - lo) / (wid if dist else max(wid, 1e-9)))))
    edges = np.linspace(lo, hi, nb + 1)
    x = 0.5 * (edges[1:] + edges[:-1])
    xb = np.linspace(lo, hi, 2000)
    tend = cv[-1, 0]

    def weighted(f):
        """values and weights using the first fraction f of the run"""
        q = cv[(cv[:, 0] >= 0.2 * f * tend) & (cv[:, 0] <= f * tend), 1]
        q = q[(q >= lo) & (q <= hi)]
        v = -hills_pmf(h[h[:, 0] <= f * tend], xb, period=per)[0] * (g - 1) / g
        w = np.interp(q, xb, v)
        return q, np.exp((w - w.max()) / kT)

    def hist_pmf(q, w):
        with np.errstate(divide="ignore"):
            f = -kT * np.log(np.histogram(q, edges, weights=w)[0])
        f[~np.isfinite(f)] = np.nan
        return f
    fr = (0.2, 0.4, 0.6, 0.8, 1.0)
    mode = str(c["analysis"]["zero"]).lower()
    mode = ("far" if dist else "min") if mode == "auto" else mode
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")           # empty bins
        raw = [hist_pmf(*weighted(f)) for f in fr]
        if mode == "far":
            ref = x >= hi - 0.1 * (hi - lo)
        else:
            ref = raw[-1] <= np.nanmin(raw[-1]) + kT
        zero = lambda f: zero_with(f, ref)
        curves = [zero(f) for f in raw]
        pmf = curves[-1]
        q, w = weighted(1.0)
        B = np.linspace(0, len(q), 6).astype(int)
        blk = np.array([zero(hist_pmf(q[a:b], w[a:b])) for a, b in zip(B[:-1], B[1:])])
        err = np.nanstd(blk, axis=0, ddof=1) / np.sqrt(5)
        full = zero(hills_pmf(h, x, period=per)[0])        # second estimate: minus the sum of hills
        # PMF without the "more room at larger distance" effect: + 2kT ln(r)
        corr = zero(pmf + 2 * kT * np.log(x)) if dist else pmf.copy()

        wmax = p["max"] if p["walls_hi"] else hi
        span = wmax - lo
        trips = None if p["periodic"] else round_trips(vis, lo + 0.25 * span, wmax - 0.25 * span)
        low = pmf <= np.nanmin(pmf) + 15               # ignore the steep repulsive part when comparing
        rms = lambda a, b: float(np.sqrt(np.nanmean((a - b)[low] ** 2)))
        change = max(rms(curves[2], pmf), rms(curves[3], pmf))
        agree = rms(full, pmf)
        i = int(np.nanargmin(pmf))
        # work from the lowest point to the far end, and the highest point on the way (volume-corrected for 3D distance)
        ic = int(np.nanargmin(corr))
        far_level = float(np.nanmean(corr[x >= hi - 0.1 * (hi - lo)]))
        j = ic + int(np.nanargmax(corr[ic:]))
    cw = c["converged_when"]
    tests = {"PMF change": (change <= cw["pmf_change"], f"{change:.2f} kJ/mol (need <= {cw['pmf_change']})"),
             "two estimates agree": (agree <= 2 * cw["pmf_change"],
                                     f"{agree:.2f} kJ/mol (need <= {2 * cw['pmf_change']})")}
    if trips is not None:
        tests = {"round trips": (trips >= cw["round_trips"], f"{trips} (need {cw['round_trips']})"), **tests}
    last = float(np.median(h[-max(10, len(h) // 10):, 3]) * (g - 1) / g)
    r = {"converged": all(v[0] for v in tests.values()), "time_ns": float(cv[-1, 0] / 1000), "kind": "1D",
         "cv": p["name"], "minimum": float(x[i]), "minimum_nm": float(x[i]), "depth_kJ": float(pmf[i]),
         "error_kJ": float(err[i]), "depth_volume_corrected_kJ": float(np.nanmin(corr)),
         "round_trips": trips, "pmf_change_kJ": change, "estimates_differ_kJ": agree, "recent_hill_kJ": last,
         "far_level_kJ": far_level, "extraction_kJ": far_level - float(corr[ic]),
         "highest_beyond_minimum": float(x[j]), "highest_beyond_minimum_kJ": float(corr[j] - corr[ic]),
         "zero": mode, "jumps": count_jumps(cv)}
    return {"r": r, "tests": tests, "x": x, "pmf": pmf, "err": err, "full": full, "corr": corr, "curves": curves,
            "fr": fr, "ref": ref, "lo": lo, "hi": hi, "mode": mode, "i": i, "dist": dist, "last": last}


def lowest_spots(F, cx, cy, widths, kmax=4, cap=20.0):
    """Deepest separate regions of a 2D map (at least 10% of the range apart). Saddles are not checked."""
    order = np.argsort(np.where(np.isfinite(F), F, np.inf), axis=None)
    fmin = np.nanmin(F)
    out = []
    for k in order:
        i, j = np.unravel_index(k, F.shape)
        if not np.isfinite(F[i, j]) or F[i, j] > fmin + cap:
            break
        if all(abs(cx[i] - a) > 0.1 * widths[0] or abs(cy[j] - b) > 0.1 * widths[1] for a, b, _ in out):
            out.append((float(cx[i]), float(cy[j]), float(F[i, j])))
            if len(out) == kmax:
                break
    return out


def analyze_2d(c, P, h, cv):
    cs = P["cvs"]
    kT, g = KB * P["T"], float(c["metad"]["biasfactor"])
    per = [(q["max"] - q["min"]) if q["periodic"] else None for q in cs]
    tend = cv[-1, 0]
    nb = int(c["analysis"]["bins_2d"])
    lo, hi, edges, cen, fine = [], [], [], [], []
    for i, q in enumerate(cs):
        vis = cv[:, 1 + i]
        if q["periodic"]:
            a, b = q["min"], q["max"]
        else:
            a = float(np.percentile(vis, 0.1))
            if q["walls_lo"]:
                a = max(a, q["min"] + 2 * q["sigma"])
            b = float(vis.max())
            if q["walls_hi"]:
                b = min(b, q["max"] - 2 * q["sigma"])
        lo.append(a)
        hi.append(b)
        edges.append(np.linspace(a, b, nb + 1))
        cen.append(0.5 * (edges[-1][1:] + edges[-1][:-1]))
        fine.append(np.linspace(a, b, int(np.clip(math.ceil(2 * (b - a) / q["sigma"]), 100, 400))))
    fr = (0.2, 0.4, 0.6, 0.8, 1.0)
    Vs = hills_field_2d(h, fine[0], fine[1], per, [f * tend for f in fr])    # sum of scaled hills, cumulative
    inside = (cv[:, 1] >= lo[0]) & (cv[:, 1] <= hi[0]) & (cv[:, 2] >= lo[1]) & (cv[:, 2] <= hi[1])

    def hist(f, idx=None):
        m = inside & (cv[:, 0] >= 0.2 * f * tend) & (cv[:, 0] <= f * tend)
        if idx is not None:
            m &= idx
        k = fr.index(f) if f in fr else -1
        V = Vs[k] * (g - 1) / g
        w = interp2(fine[0], fine[1], V, cv[m, 1], cv[m, 2])
        Hn, _, _ = np.histogram2d(cv[m, 1], cv[m, 2], edges, weights=np.exp((w - V.max()) / kT))
        return Hn

    def fes(Hn):
        with np.errstate(divide="ignore"):
            F = -kT * np.log(Hn)
        F[~np.isfinite(F)] = np.nan
        return F

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Hs = [hist(f) for f in fr]
        raw = [fes(Hn) for Hn in Hs]
        Fm = raw[-1]
        fmin = np.nanmin(Fm)
        ref = Fm <= fmin + 5.0
        zero = lambda F: zero_with(F, ref)
        curves = [zero(F) for F in raw]
        F = curves[-1]
        # blocks of the run -> error bars
        idx = np.arange(len(cv))
        B = np.linspace(0, len(cv), 6).astype(int)
        inside_f = inside & (cv[:, 0] >= 0.2 * tend)
        blk = []
        Vf = Vs[-1] * (g - 1) / g
        for a, b in zip(B[:-1], B[1:]):
            m = inside_f & (idx >= a) & (idx < b)
            w = interp2(fine[0], fine[1], Vf, cv[m, 1], cv[m, 2])
            Hn, _, _ = np.histogram2d(cv[m, 1], cv[m, 2], edges, weights=np.exp((w - Vf.max()) / kT))
            blk.append(zero(fes(Hn)))
        err = np.nanstd(np.array(blk), axis=0, ddof=1) / np.sqrt(5)
        # second estimate: minus the sum of hills, on the bin centres
        X, Y = np.meshgrid(cen[0], cen[1], indexing="ij")
        full = zero(-interp2(fine[0], fine[1], Vs[-1], X.ravel(), Y.ravel()).reshape(X.shape))
        # projections on each CV: F(x) = -kT ln sum_y p(x,y)
        proj, perr = [], []
        for ax_ in (1, 0):                         # sum over the other CV
            pr = fes(Hs[-1].sum(ax_))
            pc = [fes(Hn.sum(ax_)) for Hn in Hs]
            pb = []
            for a, b in zip(B[:-1], B[1:]):
                m = inside_f & (idx >= a) & (idx < b)
                w = interp2(fine[0], fine[1], Vf, cv[m, 1], cv[m, 2])
                Hn, _, _ = np.histogram2d(cv[m, 1], cv[m, 2], edges, weights=np.exp((w - Vf.max()) / kT))
                pb.append(fes(Hn.sum(ax_)))
            pm = fes(Hs[-1].sum(ax_)) <= np.nanmin(pr) + kT
            proj.append((zero_with(pr, pm), [zero_with(f, pm) for f in pc]))
            perr.append(np.nanstd(np.array([zero_with(f, pm) for f in pb]), axis=0, ddof=1) / np.sqrt(5))
        low = F <= np.nanmin(F) + 15
        rms = lambda a, b: float(np.sqrt(np.nanmean((a - b)[low & np.isfinite(a) & np.isfinite(b)] ** 2)))
        change = max(rms(curves[2], F), rms(curves[3], F))
        agree = rms(full, F)
        trips = []
        for i, q in enumerate(cs):
            if q["periodic"]:
                continue
            wmax = q["max"] if q["walls_hi"] else hi[i]
            span = wmax - lo[i]
            trips.append(round_trips(cv[:, 1 + i], lo[i] + 0.25 * span, wmax - 0.25 * span))
        spots = lowest_spots(F, cen[0], cen[1], [hi[0] - lo[0], hi[1] - lo[1]])
    cw = c["converged_when"]
    tests = {"PMF change": (change <= cw["pmf_change"], f"{change:.2f} kJ/mol (need <= {cw['pmf_change']})"),
             "two estimates agree": (agree <= 2 * cw["pmf_change"],
                                     f"{agree:.2f} kJ/mol (need <= {2 * cw['pmf_change']})")}
    if trips:
        tests = {"round trips": (min(trips) >= cw["round_trips"],
                                 f"{' and '.join(map(str, trips))} per CV (need {cw['round_trips']} for each)"), **tests}
    last = float(np.median(h[-max(10, len(h) // 10):, 5]) * (g - 1) / g)
    r = {"converged": all(v[0] for v in tests.values()), "time_ns": float(tend / 1000), "kind": "2D",
         "cv": [q["name"] for q in cs], "lowest_spots": spots, "round_trips": trips or None,
         "pmf_change_kJ": change, "estimates_differ_kJ": agree, "recent_hill_kJ": last,
         "zero": "lowest region", "jumps": count_jumps(cv)}
    return {"r": r, "tests": tests, "cen": cen, "F": F, "err": err, "full": full, "curves": curves, "fr": fr,
            "proj": proj, "perr": perr, "lo": lo, "hi": hi, "spots": spots, "last": last, "edges": edges}


def do_analyze(c, quiet=False):
    P = upgrade_params(c, json.loads(wd(c, "params.json").read_text()))
    d, out = wd(c, "02_metad"), wd(c, "03_analysis")
    out.mkdir(exist_ok=True)
    n = len(P["cvs"])
    h, cv = table(d / "HILLS", 3 + 2 * n), table(d / "COLVAR", 2 + n)
    if len(h) < 20:
        raise Err("too few hills so far to analyse")
    A = analyze_1d(c, P, h, cv) if n == 1 else analyze_2d(c, P, h, cv)
    write_outputs(c, P, A, h, cv, out)
    r = A["r"]
    if not quiet:
        summary_print(c, P, A, out)
    return r


def summary_print(c, P, A, out):
    r, tests = A["r"], A["tests"]
    q = P["cvs"][0]
    if r["kind"] == "1D":
        x, pmf, err, i = A["x"], A["pmf"], A["err"], A["i"]
        ref = A["ref"]
        where = (f"far end of the range, {x[ref][0]:.2f}-{x[ref][-1]:.2f} {q['unit']}" if A["mode"] == "far"
                 else "lowest region")
        print(f"\nresult after {r['time_ns']:.1f} ns  (zero = {where})")
        print(f"  minimum at {x[i]:.3f} {q['unit']}, depth {pmf[i]:.2f} +- {err[i]:.2f} kJ/mol")
        if A["dist"]:
            print(f"  depth after volume correction (+2kT ln r): {np.nanmin(A['corr']):.2f} kJ/mol")
    else:
        print(f"\nresult after {r['time_ns']:.1f} ns  (2D map, zero = lowest region)")
        for k, (a, b, f) in enumerate(A["spots"][:3]):
            print(f"  low region {k + 1}: {P['cvs'][0]['name']} = {a:.3g}, {P['cvs'][1]['name']} = {b:.3g}, "
                  f"F = {f:.1f} kJ/mol")
    for k, (ok, txt) in tests.items():
        print(f"  [{'OK' if ok else '--'}] {k}: {txt}")
    if r["kind"] == "1D" and tests["PMF change"][0] and not tests["two estimates agree"][0]:
        print(f"  advice: hills ({q['sigma']} {q['unit']}) look too wide for the well. Set metad.sigma to about "
              f"{max(0.005, q['sigma'] / 2):.3f} and start in a new workdir.")
    print(f"  recent hill height {A['last']:.3f} kJ/mol (started at {c['metad']['height']})")
    if r["jumps"]:
        print(f"  WARNING: {r['jumps']} jump(s) of a CV between two frames. Look at cv_time.png; see README.")
    print(f"  files: {out}   (summary: result.txt)")


# ------------------------------------------------------------------ output files
def write_dat(path, title, cols, arr, fmt="%.6g"):
    np.savetxt(path, arr, fmt=fmt, comments="# ",
               header=title + "\ncolumns: " + "  ".join(f"{i + 1}={n}" for i, n in enumerate(cols)))


def lab(q):
    return f"{q['name']} ({q['unit']})" if q["unit"] else q["name"]


def get_plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        print("note: matplotlib not installed, no plots (the .dat files are written)")
        return None


def clean(a):
    a.spines[["top", "right"]].set_visible(False)


def one(plt, out, name, fn, size=(6.5, 4.5)):
    fig, ax = plt.subplots(figsize=size, constrained_layout=True)
    fn(ax, fig)
    clean(ax)
    fig.savefig(out / name, dpi=150)
    plt.close(fig)


BLUE, ORANGE, GREEN = "#1f4e79", "#d9772b", "#3a7d44"


def nice_step(v):
    for s in (0.5, 1, 2, 2.5, 5, 10, 20, 25, 50):
        if v / s <= 12:
            return s
    return 100


def draw_pmf(ax, c, P, A, ylim=None):
    q = P["cvs"][0]
    x, y, err = A["x"], A["pmf"], A["err"]
    ax.plot(x, y, color=BLUE, lw=2, label="metadynamics")
    ax.fill_between(x, y - err, y + err, color=BLUE, alpha=.2, lw=0)
    ax.plot(x, A["full"], color=ORANGE, lw=1.2, ls="--", label="sum of hills (check)")
    if c["compare_pmf"]:
        qq = np.genfromtxt(c["compare_pmf"], delimiter=",", skip_header=1)[:, :2]
        m = (qq[:, 0] >= x[int(.9 * len(x))]) & (qq[:, 0] <= x[-1])
        if m.any():
            ax.plot(qq[:, 0], qq[:, 1] - qq[m, 1].mean(), color=GREEN, lw=1.5, label="umbrella sampling")
        else:
            print("note: compare_pmf does not reach the zero region, so it is not drawn")
    top = np.nanmax(y[np.argmax(y <= np.nanmin(y) + 15):])   # skip the steep repulsive part
    ax.set_ylim(*(ylim or (np.nanmin(y) - 2, max(top, 0) + 5)))
    ax.set(title="PMF", xlabel=lab(q), ylabel="kJ/mol")
    ax.legend(frameon=False)


def draw_pmf_time(plt, ax, P, A, ylim):
    for i, (f, y) in enumerate(zip(A["fr"], A["curves"])):
        ax.plot(A["x"], y, color=plt.cm.Blues(.3 + .7 * i / 4), label=f"{f:.0%} of run")
    ax.set_ylim(*ylim)
    ax.set(title="PMF over time (should overlap)", xlabel=lab(P["cvs"][0]), ylabel="kJ/mol")
    ax.legend(frameon=False)


def draw_cv_time(ax, cv, P, i):
    q = P["cvs"][i]
    k = max(1, len(cv) // 20000)
    ax.plot(cv[::k, 0] / 1000, cv[::k, 1 + i], ",", color=BLUE)
    if q["walls_hi"]:
        ax.axhline(q["max"], color="#999999", ls=":")
    if q["walls_lo"]:
        ax.axhline(q["min"], color="#999999", ls=":")
    ax.set(title=f"{q['name']} (should go up and down many times)", xlabel="time (ns)", ylabel=lab(q))


def draw_hills(ax, h, g, col):
    ax.plot(h[:, 0] / 1000, h[:, col] * (g - 1) / g, ",", color=BLUE)
    ax.set(title="Hill height (should become small)", xlabel="time (ns)", ylabel="kJ/mol")


def draw_fes2d(ax, fig, c, P, A, F=None, title="Free energy (kJ/mol)"):
    cx, cy = A["cen"]
    F = A["F"] if F is None else F
    cap = c["analysis"]["fes_max"] or min(float(np.nanmax(A["F"])), 40.0)
    lo = float(np.floor(np.nanmin(A["F"])))
    step = nice_step(cap - lo)
    levels = np.arange(np.floor(lo / step) * step, cap + step, step)
    Z = np.ma.masked_invalid(F).T
    cs = ax.contourf(cx, cy, Z, levels=levels, cmap="viridis", extend="max")
    ax.contour(cx, cy, Z, levels=levels, colors="k", linewidths=.3, alpha=.5)
    if fig is not None:
        fig.colorbar(cs, ax=ax, label="kJ/mol")
    for a, b, _ in A["spots"][:3]:
        ax.plot(a, b, "x", color="w", ms=6, mew=1.5)
    ax.set(title=title, xlabel=lab(P["cvs"][0]), ylabel=lab(P["cvs"][1]))


def draw_proj(ax, P, A, k):
    q = P["cvs"][k]
    x = A["cen"][k]
    y = A["proj"][k][0]
    e = A["perr"][k]
    ax.plot(x, y, color=BLUE, lw=2)
    ax.fill_between(x, y - e, y + e, color=BLUE, alpha=.2, lw=0)
    top = np.nanmax(y[np.argmax(y <= np.nanmin(y) + 15):])
    ax.set_ylim(np.nanmin(y) - 2, max(top, 0) + 5)
    ax.set(title=f"Free energy along {q['name']}", xlabel=lab(q), ylabel="kJ/mol")


def write_outputs(c, P, A, h, cv, out):
    r, n = A["r"], len(P["cvs"])
    g = float(c["metad"]["biasfactor"])
    k = max(1, len(cv) // 20000)
    names = [q["name"] for q in P["cvs"]]
    write_dat(out / "cv_time.dat", f"collective variables during metadynamics (every {k}th printed frame)",
              ["time_ns"] + names + ["bias_kJ"], np.c_[cv[::k, 0] / 1000, cv[::k, 1:]], "%.5g")
    kh = max(1, len(h) // 20000)
    write_dat(out / "hill_height.dat", "height of each hill actually added (kJ/mol)", ["time_ns", "height_kJ"],
              np.c_[h[::kh, 0] / 1000, h[::kh, 1 + 2 * n] * (g - 1) / g], "%.6g")
    plt = get_plt()
    if n == 1:
        x, q = A["x"], P["cvs"][0]
        write_dat(out / "pmf.dat", f"free energy along {q['name']} ({q['unit'] or 'no unit'}); zero = {A['mode']}",
                  [q["name"], "pmf_kJ", "err_kJ", "pmf_sum_of_hills_kJ", "pmf_volume_corrected_kJ"],
                  np.c_[x, A["pmf"], A["err"], A["full"], A["corr"]], "%.5f")
        np.savetxt(out / "pmf.csv", np.c_[x, A["pmf"], A["err"], A["full"], A["corr"]], fmt="%.5f", delimiter=",",
                   comments="", header="x_nm,pmf_kJ,err_kJ,pmf_sum_of_hills_kJ,pmf_volume_corrected_kJ")
        write_dat(out / "pmf_time.dat", "free energy using the first 20, 40, 60, 80, 100 % of the run (should overlap)",
                  [q["name"]] + [f"pmf_{int(f * 100)}pct_kJ" for f in A["fr"]], np.c_[(x, *A["curves"])], "%.5f")
        if plt:
            y = A["pmf"]
            top = np.nanmax(y[np.argmax(y <= np.nanmin(y) + 15):])
            yl = (np.nanmin(y) - 2, max(top, 0) + 5)
            one(plt, out, "pmf.png", lambda a, f: draw_pmf(a, c, P, A))
            one(plt, out, "pmf_time.png", lambda a, f: draw_pmf_time(plt, a, P, A, yl))
            one(plt, out, "cv_time.png", lambda a, f: draw_cv_time(a, cv, P, 0))
            one(plt, out, "hill_height.png", lambda a, f: draw_hills(a, h, g, 3))
            fig, ax = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)
            draw_pmf(ax[0, 0], c, P, A)
            draw_pmf_time(plt, ax[0, 1], P, A, ax[0, 0].get_ylim())
            draw_cv_time(ax[1, 0], cv, P, 0)
            draw_hills(ax[1, 1], h, g, 3)
            for a in ax.flat:
                clean(a)
            fig.savefig(out / "metad_report.png", dpi=150)
            plt.close(fig)
    else:
        cx, cy = A["cen"]
        X, Y = np.meshgrid(cx, cy, indexing="ij")
        with open(out / "fes2d.dat", "w") as fh:
            fh.write(f"# free energy map of {names[0]} (column 1) and {names[1]} (column 2); zero = lowest region\n"
                     f"# columns: 1={names[0]} 2={names[1]} 3=F_kJ 4=err_kJ 5=F_sum_of_hills_kJ "
                     "(empty bins: nan; blank line after each column-1 value, ready for gnuplot splot)\n")
            for i in range(len(cx)):
                for j in range(len(cy)):
                    fh.write(f"{cx[i]:.5f} {cy[j]:.5f} {A['F'][i, j]:.4f} {A['err'][i, j]:.4f} "
                             f"{A['full'][i, j]:.4f}\n")
                fh.write("\n")
        with open(out / "fes2d_time.dat", "w") as fh:
            fh.write(f"# map using the first 20, 40, 60, 80, 100 % of the run\n# columns: 1={names[0]} 2={names[1]} "
                     + " ".join(f"{3 + i}=F{int(f * 100)}pct_kJ" for i, f in enumerate(A["fr"])) + "\n")
            for i in range(len(cx)):
                for j in range(len(cy)):
                    fh.write(f"{cx[i]:.5f} {cy[j]:.5f} " + " ".join(f"{m[i, j]:.4f}" for m in A["curves"]) + "\n")
                fh.write("\n")
        for kk, q in enumerate(P["cvs"]):
            pr, pc = A["proj"][kk]
            cols = np.c_[(A["cen"][kk], pr, A["perr"][kk], *pc)]
            extra = []
            if q["type"] == "distance":
                kT = KB * P["T"]
                cols = np.c_[cols, pr + 2 * kT * np.log(A["cen"][kk])]
                extra = ["F_volume_corrected_kJ"]
            write_dat(out / f"fes_{q['name']}.dat", f"free energy along {q['name']} after summing over "
                      f"{names[1 - kk]}", [q["name"], "F_kJ", "err_kJ"] + [f"F_{int(f * 100)}pct_kJ" for f in A["fr"]]
                      + extra, cols, "%.5f")
        if plt:
            def draw_all(ax, fig):
                draw_fes2d(ax, fig, c, P, A)
            one(plt, out, "fes2d.png", draw_all, (7.5, 5.5))
            fig, ax = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True, sharex=True, sharey=True)
            for a, f, F in zip(ax.flat, A["fr"], A["curves"]):
                draw_fes2d(a, None, c, P, A, F, f"first {f:.0%} of the run")
            ax.flat[-1].axis("off")
            fig.savefig(out / "fes2d_time.png", dpi=130)
            plt.close(fig)
            for kk in (0, 1):
                one(plt, out, f"fes_{names[kk]}.png", lambda a, f, kk=kk: draw_proj(a, P, A, kk))
            for i in (0, 1):
                one(plt, out, f"cv_time_{names[i]}.png", lambda a, f, i=i: draw_cv_time(a, cv, P, i))
            one(plt, out, "hill_height.png", lambda a, f: draw_hills(a, h, g, 5))

            def plane(ax, fig):
                kp = max(1, len(cv) // 20000)
                ax.plot(cv[::kp, 1], cv[::kp, 2], ",", color=BLUE)
                ax.set(title="Path of the system (should cover the map)", xlabel=lab(P["cvs"][0]),
                       ylabel=lab(P["cvs"][1]))
            one(plt, out, "cv_plane.png", plane, (6.5, 5.5))
            fig, ax = plt.subplots(2, 3, figsize=(16, 8.5), constrained_layout=True)
            draw_fes2d(ax[0, 0], fig, c, P, A)
            draw_proj(ax[0, 1], P, A, 0)
            draw_proj(ax[0, 2], P, A, 1)
            draw_cv_time(ax[1, 0], cv, P, 0)
            draw_cv_time(ax[1, 1], cv, P, 1)
            draw_hills(ax[1, 2], h, g, 5)
            for a in ax.flat[1:]:
                clean(a)
            fig.savefig(out / "metad_report.png", dpi=140)
            plt.close(fig)
    (out / "result.json").write_text(json.dumps(r, indent=1, default=float))
    write_result_txt(c, P, A, h, cv, out)


# ------------------------------------------------------------------ result.txt
def write_result_txt(c, P, A, h, cv, out):
    r, n, g = A["r"], len(P["cvs"]), float(c["metad"]["biasfactor"])
    L, add = [], None
    add = L.append
    kT = KB * P["T"]
    d1, d2 = wd(c, "01_probe"), wd(c, "02_metad")
    try:
        natoms = int(Path(c["gro"]).read_text().splitlines()[1])
    except Exception:
        natoms = "?"
    B = box_vectors(c["gro"])
    try:
        ff = detect_ff(c).upper()
    except Exception:
        ff = "not detected"
    ndx = read_ndx(wd(c, "index.ndx")) if wd(c, "index.ndx").exists() else {}
    mdp = P["mdp"]
    gf = json.loads(wd(c, "gpu_flags.json").read_text()) if wd(c, "gpu_flags.json").exists() else {}
    pp, pm = performance(d1 / "probe.log"), performance(d2 / "metad.log")
    segs = len(re.findall(r"^Started mdrun", (d2 / "metad.log").read_text(), re.M)) if (d2 / "metad.log").exists() else 0
    rule = lambda t: (add(""), add(t), add("-" * len(t)))
    add("metadgen - summary of the whole simulation")
    add("=" * 44)
    add(f"written    : {time.strftime('%Y-%m-%d %H:%M')}   (metadgen {__version__})")
    add(f"work folder: {c['workdir']}")

    rule("1. SYSTEM")
    add(f"structure  : {Path(c['gro']).name}, {natoms} atoms, box {B[0, 0]:.3f} x {B[1, 1]:.3f} x {B[2, 2]:.3f} nm")
    add(f"topology   : {Path(c['top']).name}   (force field: {ff})")
    done = set()
    for q in P["cvs"]:
        full = next((x for x in c["cvs"] if x["name"] == q["name"]), {})
        for key in ("group", "group1", "group2"):
            if key in full and full[key] not in done:
                done.add(full[key])
                add(f"group      : {full[key]} ({len(ndx.get(full[key], []))} atoms)")
    add(f"temperature : {P['T']:g} K, time step {P['dt']} ps, integrator {mdp.get('integrator', 'md')}, "
        f"thermostat {mdp.get('tcoupl', 'none')}, pressure coupling {mdp.get('pcoupl', 'no')}")

    rule("2. COLLECTIVE VARIABLES (what the free energy is plotted against)")
    for q in P["cvs"]:
        full = next((x for x in c["cvs"] if x["name"] == q["name"]), {"type": q["type"]})
        add(f"{q['name']:<8}: {cv_text(full)}")
        wl = f"lower wall {q['min']:g}" if q["walls_lo"] else "no lower wall"
        wh = f"upper wall {q['max']:g}" if q["walls_hi"] else "no upper wall"
        add(f"          hill width {q['sigma']:g} {q['unit']}, {wl}, {wh}"
            + (", periodic" if q["periodic"] else ""))
        add(f"          probe run: mean {q['probe_mean']:.3f}, fluctuation (std) {q['probe_std']:.3f} {q['unit']}")

    rule("3. METADYNAMICS SETTINGS")
    add(f"first hill {c['metad']['height']} kJ/mol, one hill every {P['pace'] * P['dt']:g} ps ({P['pace']} steps), "
        f"bias factor {g:g}")
    add(f"well-tempered: hills shrink as exp(-bias / {kT * (g - 1):.1f} kJ/mol)  (kB*(T_eff - T)); "
        f"the free energy is -{g / (g - 1):.3f} x bias")

    rule("4. WHAT WAS RUN")
    add(f"probe (normal MD)  : {c['time']['probe_ns']} ns")
    add(f"metadynamics       : {r['time_ns']:.2f} ns, {len(h)} hills" + (f", {segs} mdrun segments" if segs else ""))
    gtxt = (" ".join(gf.get("flags", [])) or "none (CPU only)") if gf else "not recorded (run made before this was saved)"
    add(f"GPU options        : {gtxt}")
    if gf.get("note"):
        add(f"                     {gf['note']}")
    for nm, pf in (("probe", pp), ("metadynamics", pm)):
        if pf["ns_per_day"]:
            add(f"speed {nm:<13}: " + ", ".join(f"{x:.1f}" for x in pf["ns_per_day"]) + " ns/day"
                + (f"; update on {pf['update_device']}" if pf["update_device"] else ""))
    sp = (pm["ns_per_day"] or pp["ns_per_day"] or [None])[-1]
    if sp:
        hrs = 100 / sp * 24
        add("at this speed       : 100 ns takes about " + (f"{hrs:.0f} hours" if hrs >= 2 else f"{hrs * 60:.0f} minutes"))

    rule("5. RESULT" + (" (free energy curve)" if n == 1 else " (2D free energy map)"))
    if n == 1:
        q = P["cvs"][0]
        add(f"lowest point        : {q['name']} = {r['minimum']:.3f} {q['unit']}")
        add(f"depth               : {r['depth_kJ']:.2f} +- {r['error_kJ']:.2f} kJ/mol  ({r['depth_kJ'] / kT:.1f} kT)  "
            f"relative to the zero below")
        add(f"zero of the scale   : {'far end of the range' if r['zero'] == 'far' else 'lowest region'}")
        if A["dist"]:
            add(f"with volume correction: {r['depth_volume_corrected_kJ']:.2f} kJ/mol "
                f"({r['depth_volume_corrected_kJ'] / kT:.1f} kT)   [adds 2kT ln r: removes the extra room at large r]")
        else:
            add("volume correction    : not used (only for a 3D distance)")
        vc = " (volume-corrected)" if A["dist"] else ""
        add(f"far end - lowest point{vc}: {r['extraction_kJ']:.2f} kJ/mol ({r['extraction_kJ'] / kT:.1f} kT)  "
            "= free energy to go from the lowest point to the end of the range")
        add(f"highest point beyond the lowest point{vc}: {q['name']} = {r['highest_beyond_minimum']:.3f}, "
            f"{r['highest_beyond_minimum_kJ']:.2f} kJ/mol above the lowest point")
    else:
        a, b = P["cvs"]
        add("zero of the scale   : average of the lowest region (bins within 5 kJ/mol of the lowest)")
        for k, (u, v, f) in enumerate(A["spots"]):
            add(f"low region {k + 1}       : {a['name']} = {u:.3g}, {b['name']} = {v:.3g}, F = {f:.1f} kJ/mol")
        add("(regions are at least 10% of the range apart; whether two of them are separated by a barrier must be "
            "read from fes2d.png)")

    rule("6. HAS IT CONVERGED?")
    for k, (ok, txt) in A["tests"].items():
        add(f"[{'OK' if ok else '--'}] {k}: {txt}")
    add(f"recent hill height {A['last']:.3f} kJ/mol (started at {c['metad']['height']})")
    add("VERDICT: " + ("CONVERGED by the tests above. Still look at the plots." if r["converged"] else
        "NOT converged. Run longer (time.max_ns) before trusting the numbers."))

    rule("7. WARNINGS")
    w = []
    if r["jumps"]:
        w.append(f"{r['jumps']} jump(s) of a CV between two printed frames, larger than a quarter of its range. "
                 "This is not motion; look at cv_time.png.")
    if pm["update_on_cpu_because"] or pp["update_on_cpu_because"]:
        w.append("integration ran on the CPU because: " + (pm["update_on_cpu_because"] or
                 pp["update_on_cpu_because"]).rstrip(".") + ". See README, section 'Speed'.")
    if A["last"] > 0.1 * float(c["metad"]["height"]):
        w.append("hills are still large: the bias is still growing, the free energy may still change.")
    if r["kind"] == "1D" and not A["tests"]["two estimates agree"][0]:
        w.append("the two estimates differ: hills may be too wide for narrow wells (try a smaller sigma).")
    for x in w or ["none"]:
        add(f"- {x}")

    rule("8. FILES (in 03_analysis)")
    if n == 1:
        files = [("pmf.dat / pmf.png", "free energy curve with error and the sum-of-hills check"),
                 ("pmf_time.dat / .png", "curve after 20, 40, 60, 80, 100 % of the run (should overlap)"),
                 ("cv_time.dat / .png", "the CV and the bias against time"),
                 ("hill_height.dat / .png", "height of every hill against time"),
                 ("metad_report.png", "the four plots on one page")]
    else:
        nm = [q["name"] for q in P["cvs"]]
        files = [("fes2d.dat / fes2d.png", "the 2D free energy map"),
                 ("fes2d_time.dat / .png", "the map after 20 ... 100 % of the run"),
                 (f"fes_{nm[0]}.dat, fes_{nm[1]}.dat (+ .png)", "map summed onto one CV"),
                 ("cv_time.dat, cv_time_<name>.png, cv_plane.png", "path of the system"),
                 ("hill_height.dat / .png", "height of every hill"), ("metad_report.png", "overview")]
    files += [("result.txt / result.json", "this summary / the same numbers for programs")]
    for a, b in files:
        add(f"{a:<46} {b}")
    (out / "result.txt").write_text("\n".join(L) + "\n")


# ------------------------------------------------------------------ commands
def cmd_init(a):
    out = Path(a.config)
    if out.exists() and not a.force:
        raise Err(f"{out} already exists (use --force to overwrite)")
    base = out.resolve().parent
    rel = lambda p: os.path.relpath(Path(p).resolve(), base) if p else "null"
    for p in (a.gro, a.top, a.ndx, a.mdp):
        if p and not Path(p).exists():
            raise Err(f"file not found: {p}")
    names = list(read_ndx(a.ndx))
    g1, g2 = a.group1, a.group2
    if not (g1 and g2):
        if len(names) != 2:
            raise Err("tell me the two groups with -1 NAME -2 NAME. Groups in the index file: " + ", ".join(names))
        g1, g2 = names
    q = json.dumps
    out.write_text(TEMPLATE.format(gro=q(rel(a.gro)), top=q(rel(a.top)), ndx=q(rel(a.ndx)), group1=q(g1),
                                   group2=q(g2), mdp=q(rel(a.mdp)) if a.mdp else "null",
                                   gmx=q(a.gmx) if a.gmx else "gmx"))
    load(out)
    print(f"wrote {out}  (groups: {g1}, {g2})\nnext: metadgen.py check")


OVERRIDES = [("gmx", "--gmx", "run", "gmx"), ("plumed_kernel", "--plumed-kernel", "run", "plumed_kernel"),
             ("gpu", "--gpu", "run", "gpu"), ("gpu_id", "--gpu-id", "run", "gpu_id"),
             ("ntomp", "--ntomp", "run", "ntomp"), ("mdrun_extra", "--mdrun-extra", "run", "mdrun_extra")]


def add_overrides(q):
    q.add_argument("--gmx", help="GROMACS command, e.g. gmx_2025, gmx_mpi or a full path")
    q.add_argument("--plumed-kernel", help="path to libplumedKernel.so")
    q.add_argument("--workdir", help="folder for all results (default: workdir in the config file)")
    q.add_argument("--gpu", choices=["auto", "on", "off"], help="use the GPU: auto (default), on, off")
    q.add_argument("--gpu-id", help='GPU number, e.g. "0"')
    q.add_argument("--ntomp", type=int, help="CPU threads")
    q.add_argument("--mdrun-extra", help='extra options for mdrun, e.g. "-pin on"')


def apply_overrides(c, a):
    for dest, _, sec, key in OVERRIDES:
        v = getattr(a, dest, None)
        if v is not None:
            c[sec][key] = v
    if getattr(a, "workdir", None):
        c["workdir"] = str(Path(a.workdir).resolve())
    fix_run(c)


def passthrough(a):
    s = []
    for dest, flag, _, _ in OVERRIDES:
        v = getattr(a, dest, None)
        if v is not None:
            s += [flag, str(v)]
    if getattr(a, "workdir", None):
        s += ["--workdir", str(Path(a.workdir).resolve())]
    return s


def cmd_slurm(c, a):
    s = c["slurm"]
    L = ["#!/bin/bash", "#SBATCH --job-name=metad", "#SBATCH --nodes=1", "#SBATCH --ntasks=1",
         f"#SBATCH --cpus-per-task={s['cpus']}", f"#SBATCH --time={s['time']}",
         f"#SBATCH --output={wd(c)}/slurm_%j.out"]
    if s["gpus"]:
        L.append(f"#SBATCH --gres=gpu:{s['gpus']}")
    for k in ("partition", "account"):
        if s[k]:
            L.append(f"#SBATCH --{k}={s[k]}")
    extra = " ".join(shlex.quote(x) for x in passthrough(a))
    L += [""] + list(s["setup"]) + [f"export OMP_NUM_THREADS={s['cpus']}",
          f"python3 {shlex.quote(str(Path(__file__).resolve()))} run -c {shlex.quote(c['_file'])} {extra}".rstrip(), ""]
    wd(c).mkdir(parents=True, exist_ok=True)
    f = wd(c, "metad.sbatch")
    f.write_text("\n".join(L))
    print(f"wrote {f}")
    if not a.submit:
        print("submit with: metadgen.py slurm --submit [--jobs N]")
        return
    if not shutil.which("sbatch"):
        raise Err("sbatch not found; run this on the cluster login node")
    prev = None
    for _ in range(a.jobs):
        p = subprocess.run(["sbatch", "--parsable"] + ([f"--dependency=afterany:{prev}"] if prev else []) + [str(f)],
                           capture_output=True, text=True)
        if p.returncode:
            raise Err(f"sbatch failed: {p.stderr.strip()}")
        prev = p.stdout.strip().split(";")[0]
        print(f"submitted job {prev}")


def cmd_status(c):
    if not wd(c, "params.json").exists():
        print("probe run not finished yet")
        return
    f = wd(c, "02_metad", "COLVAR")
    if not f.exists():
        print("probe done, metadynamics not started")
        return
    n = len(c["cvs"])
    cv = table(f, 1 + n)
    print(f"metadynamics at {cv[-1, 0] / 1000:.2f} ns (maximum {c['time']['max_ns']} ns)")
    for i, q in enumerate(c["cvs"]):
        x = cv[:, 1 + i]
        print(f"  {q['name']}: now {x[-1]:.3g}, visited {x.min():.3g} to {x.max():.3g} {q['unit']}")
    perf = performance(wd(c, "02_metad", "metad.log"))
    if perf["ns_per_day"]:
        print(f"  speed {perf['ns_per_day'][-1]:.1f} ns/day")


def main(argv=None):
    p = argparse.ArgumentParser(prog="metadgen.py", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)
    helps = {"init": "write the settings file", "check": "test your files, GROMACS, PLUMED and GPU (a minute)",
             "probe": "short normal MD, choose hill width", "run": "do everything; also continues a stopped run",
             "analyze": "PMF / 2D map and convergence from what exists now", "status": "progress",
             "slurm": "write/submit a SLURM job"}
    for n, t in helps.items():
        q = sub.add_parser(n, help=t)
        q.add_argument("-c", "--config", default="metad.yaml")
        if n == "init":
            for f in ("gro", "top", "ndx"):
                q.add_argument(f"--{f}", required=True)
            q.add_argument("--mdp")
            q.add_argument("--gmx", help="GROMACS command to write into the settings file")
            q.add_argument("-1", "--group1")
            q.add_argument("-2", "--group2")
            q.add_argument("--force", action="store_true")
        else:
            add_overrides(q)
        if n == "slurm":
            q.add_argument("--submit", action="store_true")
            q.add_argument("--jobs", type=int, default=1, help="chain N jobs, each continuing the last")
    a = p.parse_args(argv)
    try:
        if a.cmd == "init":
            cmd_init(a)
            return 0
        c = load(a.config)
        apply_overrides(c, a)
        if a.cmd == "slurm":
            cmd_slurm(c, a)
        elif a.cmd == "analyze":
            if not wd(c, "02_metad", "HILLS").exists():
                raise Err("no metadynamics data yet; use 'run' first")
            do_analyze(c)
        else:
            {"check": do_check, "probe": do_probe, "run": do_run, "status": cmd_status}[a.cmd](c)
            if a.cmd == "check":
                print("\nall checks passed. next: metadgen.py run")
    except Err as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
