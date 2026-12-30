#!/usr/bin/env python3
"""funnelgen - funnel metadynamics for a ligand in a binding pocket (works with metadgen.py).

  funnelgen.py setup   find the funnel axis from your structure, write the PLUMED lines and a metadgen config
  funnelgen.py correct turn the free-energy curve along the funnel axis into a standard binding free energy

Needs only numpy and pyyaml. Theory in README.md ("Funnel metadynamics").
"""
import argparse
import itertools
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

__version__ = "0.1.0"
KB = 0.0083144626            # kJ/mol/K
C0 = 1 / 1.66054             # standard concentration 1 mol/L in molecules per nm^3


class Err(RuntimeError):
    pass


# ----------------------------------------------------------------------------- files
def read_gro(path):
    lines = Path(path).read_text().splitlines()
    n = int(lines[1])
    rows = lines[2:2 + n]
    names = [r[10:15].strip() for r in rows]
    xyz = np.array([[float(r[20:28]), float(r[28:36]), float(r[36:44])] for r in rows])
    b = [float(x) for x in lines[2 + n].split()]
    box = np.zeros((3, 3))
    box[0, 0], box[1, 1], box[2, 2] = b[:3]
    if len(b) >= 9:
        box[0, 1], box[0, 2], box[1, 0], box[1, 2], box[2, 0], box[2, 1] = b[3:9]
    return names, xyz, box


def read_ndx(path):
    g, cur = {}, None
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if s.startswith("["):
            cur = s.strip("[] ")
            g[cur] = []
        elif s and cur:
            g[cur] += [int(x) for x in s.split()]
    return g


def ranges(idx):
    """[1,2,3,7] -> '1-3,7' (PLUMED accepts ranges)"""
    idx, out, i = sorted(set(int(i) for i in idx)), [], 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and idx[j + 1] == idx[j] + 1:
            j += 1
        out.append(f"{idx[i]}-{idx[j]}" if j > i else str(idx[i]))
        i = j + 1
    return ",".join(out)


# ----------------------------------------------------------------------------- geometry
SHIFTS = np.array(list(itertools.product((-1, 0, 1), repeat=3)), float)


def min_image(d, box):
    """shortest periodic image of the difference vectors d (N,3)"""
    cand = d[:, None, :] + (SHIFTS @ box)[None]
    return cand[np.arange(len(d)), np.argmin((cand ** 2).sum(-1), axis=1)]


def center(p, box):
    """geometric centre the way PLUMED's CENTER makes a group whole: other atoms are placed next to the first"""
    return p[0] + min_image(p - p[0], box).mean(0)


def is_heavy(name):
    n = name.lstrip("0123456789")
    return not n.upper().startswith("H")


def fibonacci(n):
    k = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * k / n)
    th = math.pi * (1 + 5 ** 0.5) * k
    return np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]


def clearance(points, atoms):
    """distance from every point to the nearest atom"""
    a2 = (atoms ** 2).sum(1)
    out = np.empty(len(points))
    for s in range(0, len(points), 2000):
        p = points[s:s + 2000]
        d2 = (p ** 2).sum(1)[:, None] + a2[None] - 2 * p @ atoms.T
        out[s:s + 2000] = np.sqrt(np.maximum(d2.min(1), 0))
    return out


def find_axis(L0, rec, probe=0.30, tmax=2.0, nrays=800):
    """Send rays out of the ligand and take the way out that crosses the least protein.
    Returns direction, exit distance, blocked length and the clearance profile of the chosen ray."""
    u = fibonacci(nrays)
    t = np.arange(0.0, tmax + 1e-9, 0.04)
    pts = (L0[None, None, :] + t[None, :, None] * u[:, None, :]).reshape(-1, 3)
    clear = clearance(pts, rec).reshape(nrays, len(t))
    blocked = (clear < probe).sum(1) * 0.04
    best = blocked <= blocked.min() + 1e-9
    win = (t >= 0.3) & (t <= 1.5)
    width = np.where(best, clear[:, win].min(1), -1)         # among the least blocked: the widest channel
    k = int(np.argmax(width))
    bad = np.where(clear[k] < probe)[0]
    exit_t = float((bad[-1] + 1) * 0.04) if len(bad) else 0.0
    return u[k], exit_t, float(blocked[k]), float(clear[k][win].min())


def funnel_radius(z, p):
    z = np.asarray(z, float)
    return p["rcyl"] + np.where(z > p["zcc"], z - p["zcc"], 0.0) * math.tan(p["alpha"])


def area_eff(z, p, T):
    """cross-section of the funnel at z, including the soft wall (wall energy k*(rho-R)^2 outside R)"""
    kT, k, R = KB * T, p["kappa"], funnel_radius(z, p)
    return math.pi * R ** 2 + math.pi * R * math.sqrt(math.pi * kT / k) + math.pi * kT / k


# ----------------------------------------------------------------------------- PLUMED text
def plumed_lines(p, cv2=False):
    """returns (lines of the z variable, lines of rho, wall lines, z wall lines)"""
    A, B, L = (ranges(p[k]) for k in ("pocket_atoms", "gate_atoms", "ligand_atoms"))
    z = [f"fa: CENTER ATOMS={A}", f"fb: CENTER ATOMS={B}", f"fl: CENTER ATOMS={L}",
         "fab: DISTANCE ATOMS=fa,fb COMPONENTS", "fal: DISTANCE ATOMS=fa,fl COMPONENTS",
         "fz: CUSTOM ARG=fab.x,fab.y,fab.z,fal.x,fal.y,fal.z VAR=ax,ay,az,lx,ly,lz "
         "FUNC=(ax*lx+ay*ly+az*lz)/sqrt(ax*ax+ay*ay+az*az) PERIODIC=NO"]
    rho = ["rho: CUSTOM ARG=fal.x,fal.y,fal.z,fz VAR=lx,ly,lz,pz FUNC=sqrt(lx*lx+ly*ly+lz*lz-pz*pz+0.000001) PERIODIC=NO"]
    t = math.tan(p["alpha"])
    wall = [f"fw: CUSTOM ARG=fz,rho VAR=pz,pr FUNC=pr-({p['rcyl']}+step(pz-{p['zcc']})*(pz-{p['zcc']})*{t:.6f}) "
            "PERIODIC=NO",
            f"funnel_wall: UPPER_WALLS ARG=fw AT=0.0 KAPPA={p['kappa']} EXP=2"]
    zw = [f"funnel_zlo: LOWER_WALLS ARG=fz AT={p['zmin']} KAPPA={p['kappa']} EXP=2",
          f"funnel_zhi: UPPER_WALLS ARG=fz AT={p['zmax']} KAPPA={p['kappa']} EXP=2"]
    return z, rho, wall, zw


def py_cvs(p, xyz, box):
    """fz and rho of one structure, the same maths as the PLUMED lines"""
    A = center(xyz[np.array(p["pocket_atoms"]) - 1], box)
    B = center(xyz[np.array(p["gate_atoms"]) - 1], box)
    L = center(xyz[np.array(p["ligand_atoms"]) - 1], box)
    ab = min_image((B - A)[None], box)[0]
    al = min_image((L - A)[None], box)[0]
    z = float(al @ ab / np.linalg.norm(ab))
    return z, float(math.sqrt(max(al @ al - z * z, 0) + 1e-6))


def write_shape(path, p, A, ax):
    """a PDB with the funnel outline (atoms named FUN) for VMD / PyMOL"""
    u = ax / np.linalg.norm(ax)
    e1 = np.cross(u, [1, 0, 0] if abs(u[0]) < 0.9 else [0, 1, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    rows, n = [], 0
    for z in np.arange(p["zmin"], p["zmax"] + 1e-9, 0.25):
        R = float(funnel_radius(z, p))
        for a in np.linspace(0, 2 * math.pi, 16, endpoint=False):
            xyz = (A + z * u + R * (math.cos(a) * e1 + math.sin(a) * e2)) * 10
            n += 1
            rows.append("HETATM%5d  C   FUN X   1    %8.3f%8.3f%8.3f  1.00  0.00           C" % (n % 100000, *xyz))
    for z in (p["zmin"], 0.0, p["zcc"], p["zmax"]):
        n += 1
        rows.append("HETATM%5d  O   AXS X   2    %8.3f%8.3f%8.3f  1.00  0.00           O"
                    % (n % 100000, *((A + z * u) * 10)))
    Path(path).write_text("REMARK funnel outline from funnelgen.py: FUN = funnel wall, AXS = axis at z=min,0,zcc,max\n"
                          + "\n".join(rows) + "\nEND\n")


# ----------------------------------------------------------------------------- setup
def cmd_setup(a):
    names, xyz, box = read_gro(a.gro)
    groups = read_ndx(a.ndx)
    for k in (a.receptor, a.ligand):
        if k not in groups:
            raise Err(f"group '{k}' is not in {a.ndx}. Groups there: {', '.join(groups)}")
    lig_all = np.array(groups[a.ligand])
    rec_all = np.array(groups[a.receptor])
    if set(lig_all) & set(rec_all):
        raise Err("receptor and ligand share atoms")
    heavy = lambda idx: np.array([i for i in idx if is_heavy(names[i - 1])])
    lig, rec = heavy(lig_all), heavy(rec_all)
    if len(lig) == 0 or len(rec) < 10:
        raise Err("too few heavy atoms in the ligand or receptor group")
    if a.ligand_atoms:                                  # user-chosen ligand atoms (index group)
        lig = np.array(groups[a.ligand_atoms])
    Lp = xyz[lig - 1]
    L0 = center(Lp, box)
    Lw = Lp[0] + min_image(Lp - Lp[0], box)            # whole ligand
    R = L0 + min_image(xyz[rec - 1] - L0, box)         # receptor atoms next to the ligand
    dist_to_lig = np.sqrt(((R[:, None, :] - Lw[None]) ** 2).sum(-1)).min(1)
    notes = []

    # pocket atoms (define z = 0)
    if a.pocket_group:
        pocket = np.array(groups[a.pocket_group])
    else:
        cut = a.pocket_cutoff
        while (dist_to_lig < cut).sum() < 6 and cut < 1.0:
            cut += 0.1
        pocket = rec[dist_to_lig < cut]
        if len(pocket) > 60:
            pocket = pocket[np.argsort(dist_to_lig[dist_to_lig < cut])[:60]]
    # direction out of the pocket
    near = np.sqrt(((R - L0) ** 2).sum(1)) < 3.5
    u, exit_t, blocked, width = find_axis(L0, R[near], a.probe_radius)
    if blocked > 0.2:
        notes.append(f"the best way out of the pocket still crosses {blocked:.2f} nm of protein: the ligand is buried. "
                     "Look at funnel_shape.pdb; the pocket may need to open (induced fit) or the axis be chosen by "
                     "hand (--gate-group).")
    # gate atoms (define the end of the axis): the protein atoms next to the point where the free path leaves
    # the protein; the point moves outward until the axis is at least 0.6 nm long
    A = center(xyz[pocket - 1], box)
    if a.gate_group:
        gate = np.array(groups[a.gate_group])
        B = center(xyz[gate - 1], box)
    else:
        gate, B = None, None
        rel = R - L0
        s_ = rel @ u
        lat = np.sqrt(np.maximum((rel ** 2).sum(1) - s_ ** 2, 0))
        for off in np.arange(max(exit_t + 0.3, 0.5), 2.01, 0.2):
            sel = np.where((np.abs(s_ - off) < 0.4) & (lat < 1.0))[0]
            if len(sel) < 4:
                sel = np.where((np.abs(s_ - off) < 0.6) & (lat < 1.5))[0]
            if len(sel) < 4:
                sel = np.argsort(np.sqrt(((R - (L0 + off * u)) ** 2).sum(1)))[:6]
            elif len(sel) > 16:
                sel = sel[np.argsort(lat[sel])[:16]]
            g = rec[sel]
            Bg = center(xyz[g - 1], box)
            gate, B = g, Bg
            if np.linalg.norm(min_image((Bg - A)[None], box)[0]) >= 0.6:
                break
    ab = min_image((B - A)[None], box)[0]
    gap = float(np.linalg.norm(ab))
    if gap < 0.5:
        raise Err(f"pocket centre and gate centre are only {gap:.2f} nm apart, so the axis is undefined. "
                  "Give them yourself: --pocket-group NAME and --gate-group NAME (index groups of atoms deep in the "
                  "pocket and at its entrance).")
    ang = math.degrees(math.acos(float(np.clip(ab @ u / gap, -1, 1))))
    if ang > 35:
        notes.append(f"the axis (pocket centre to gate centre) is {ang:.0f} degrees away from the free path found "
                     "from the ligand. Check funnel_shape.pdb by eye.")

    p = {"pocket_atoms": [int(i) for i in pocket], "gate_atoms": [int(i) for i in gate],
         "ligand_atoms": [int(i) for i in lig], "kappa": float(a.kappa), "alpha": math.radians(a.angle)}
    # start position inside the funnel
    p.update({"rcyl": 0.1, "zcc": 1.0, "zmin": -1.0, "zmax": 1.0})
    z0, rho0 = py_cvs(p, xyz, box)
    rcyl = a.rcyl if a.rcyl else max(0.1, math.ceil((rho0 * 1.3 + 0.03) / 0.05) * 0.05)
    zmin = a.zmin if a.zmin is not None else min(0.0, z0) - 0.5
    zcc = a.zcc if a.zcc is not None else max(gap, z0 + 0.4)
    half = float(0.5 * min(np.linalg.norm(box[i]) for i in range(3)))
    zmax = a.zmax if a.zmax is not None else zcc + a.bulk_length
    if zmax > half - 0.4 + 1e-9 and a.zmax is None:
        zmax = round(half - 0.5, 2)
        notes.append(f"the box is small: the funnel was shortened to zmax = {zmax} nm (half the box minus 0.5 nm), "
                     "so the unbound part is short. A larger box gives a more reliable unbound reference.")
    if zmax < zcc + 0.8:
        raise Err(f"the funnel would have only {zmax - zcc:.2f} nm of unbound region (box half length {half:.2f} nm). "
                  "Use a bigger box, or set --zcc/--zmax yourself.")
    if a.zmax is not None and zmax > half - 0.3:
        notes.append("zmax is close to half the box: the ligand may meet the periodic image of the protein.")
    p.update({"rcyl": round(float(rcyl), 3), "zmin": round(float(zmin), 3), "zcc": round(float(zcc), 3),
              "zmax": round(float(zmax), 3)})
    if rho0 > p["rcyl"] * 0.9:
        notes.append(f"the ligand starts {rho0:.2f} nm from the axis, close to the cylinder radius {p['rcyl']} nm. "
                     "Raise --rcyl (or choose the axis by hand).")
    if not p["zmin"] < z0 < p["zcc"]:
        notes.append(f"the ligand starts at z = {z0:.2f} nm, outside the cylinder part ({p['zmin']} to {p['zcc']}).")
    p["start"] = {"z": round(z0, 4), "rho": round(rho0, 4)}
    p["axis_gap_nm"] = round(gap, 4)
    p["axis_angle_to_free_path_deg"] = round(ang, 1)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    zl, rl, wl, zw = plumed_lines(p, a.cv2 == "rho")
    text = ["# funnel restraint made by funnelgen.py (atom numbers as in " + Path(a.gro).name + ")",
            "# fz = position along the axis (nm, 0 = centre of the pocket atoms), rho = distance from the axis (nm)"]
    text += zl + rl + wl + zw
    plumed_file = out / "funnel.plumed"
    plumed_file.write_text("\n".join(text) + "\n")
    (out / "funnel.json").write_text(json.dumps(p, indent=1))
    write_shape(out / "funnel_shape.pdb", p, A, ab)

    # independent check: PLUMED itself on the structure
    plumed = shutil.which("plumed")
    if plumed and not a.no_driver:
        chk = out / "funnel_check.dat"
        chk.write_text("\n".join(zl + rl + wl) + "\nPRINT ARG=fz,rho,fw STRIDE=1 FILE=funnel_check.colvar\n")
        r = subprocess.run([plumed, "driver", "--plumed", chk.name, "--igro", str(Path(a.gro).resolve()),
                            "--timestep", "0.002"], cwd=out, capture_output=True, text=True)
        f = out / "funnel_check.colvar"
        if r.returncode or not f.exists():
            raise Err("PLUMED did not accept the funnel lines:\n" + (r.stdout + r.stderr)[-1500:])
        v = np.loadtxt(f)
        v = v.reshape(-1, v.shape[-1])[-1]
        if abs(v[1] - z0) > 2e-3 or abs(v[2] - rho0) > 2e-3:
            raise Err(f"PLUMED gives fz={v[1]:.4f}, rho={v[2]:.4f} but funnelgen computed {z0:.4f}, {rho0:.4f}")
        print(f"check: PLUMED agrees (fz = {v[1]:.3f} nm, rho = {v[2]:.3f} nm at the start structure)")
    else:
        print("note: plumed was not found, so the lines were not tested here (metadgen check tests them)")

    # metadgen config
    base = yaml.safe_load(Path(a.base).read_text()) if a.base else {}
    if not a.base:
        for k, v in (("gro", a.gro), ("top", a.top), ("ndx", a.ndx), ("mdp", a.mdp)):
            base[k] = str(Path(v).resolve()) if v else None
    else:
        bd = Path(a.base).resolve().parent
        for k in ("gro", "top", "ndx", "mdp"):
            if base.get(k):
                base[k] = str((bd / str(base[k])).resolve())
        if base.get("compare_pmf"):
            base["compare_pmf"] = str((bd / str(base["compare_pmf"])).resolve())
    for k in ("group1", "group2"):
        base.pop(k, None)
    cvs = [{"name": "fz", "type": "plumed", "unit": "nm", "lines": zl, "min": p["zmin"], "max": p["zmax"]}]
    pr = ["PRINT ARG=fz,rho,fw STRIDE=250 FILE=FUNNEL_COLVAR"]      # lets 'correct' check the cylinder
    extra = list(wl)
    if a.cv2 == "rho":
        cvs.append({"name": "rho", "type": "plumed", "unit": "nm", "lines": rl, "min": 0.0,
                    "max": round(float(funnel_radius(p["zmax"], p)) + 0.1, 3)})
    else:
        extra = rl + wl
    base["cv"] = cvs
    base["plumed_extra"] = extra + pr
    base["workdir"] = "metad_funnel"
    base.setdefault("analysis", {})
    base["analysis"] = {**(base["analysis"] or {}), "zero": "far"}
    cfg = out / "metad_funnel.yaml"
    cfg.write_text("# made by funnelgen.py. Start with:  python3 metadgen.py check -c metad_funnel.yaml\n" +
                   yaml.safe_dump(base, sort_keys=False, width=120))
    print(f"\nfunnel found (atoms from {a.gro}):")
    print(f"  pocket atoms {len(pocket)}, gate atoms {len(gate)}, ligand atoms {len(lig)}")
    print(f"  axis length (pocket centre to gate centre) {gap:.2f} nm; free path found: blocked {blocked:.2f} nm")
    print(f"  cylinder radius {p['rcyl']} nm, cone half-angle {a.angle:.0f} deg, kappa {p['kappa']:g}")
    print(f"  z from {p['zmin']} to {p['zmax']} nm; cone starts at zcc = {p['zcc']} nm")
    print(f"  ligand starts at z = {z0:.2f} nm, {rho0:.2f} nm from the axis")
    for n in notes:
        print("NOTE:", n)
    print(f"\nwrote in {out}/: funnel.plumed, funnel.json, funnel_shape.pdb, metad_funnel.yaml")
    print("next: look at funnel_shape.pdb with your structure (VMD/PyMOL), then")
    print(f"      python3 metadgen.py run -c {cfg} --gmx <your gmx>")
    print(f"      python3 funnelgen.py correct --pmf <workdir>/03_analysis/pmf.dat --funnel {out}/funnel.json")
    return 0


# ----------------------------------------------------------------------------- correct
def load_pmf(path):
    d = np.loadtxt(path, comments="#")
    if d.ndim != 2 or d.shape[1] < 2:
        raise Err(f"{path} is not a pmf.dat from metadgen (needs columns: cv, pmf)")
    return d


def binding_dg(z, W, p, T, site_max, unbound_from):
    """standard binding free energy (kJ/mol) from the PMF W(z) of the funnel-restrained system"""
    kT = KB * T
    Aeff = np.array([area_eff(x, p, T) for x in z])
    Aref = area_eff(p["zmin"], p, T)                       # cylinder
    ub = (z >= unbound_from) & np.isfinite(W)
    if ub.sum() < 3:
        raise Err(f"no unbound region in the PMF: the curve ends at z = {z.max():.2f} nm, the unbound region "
                  f"starts at {unbound_from:.2f} nm")
    Wc = W + kT * np.log(Aeff / Aref)                      # should be flat in the unbound region
    ref = float(Wc[ub].mean())
    flat = float(Wc[ub].std())
    s = (z <= site_max) & np.isfinite(W)
    dz = np.gradient(z)
    K = C0 * Aref * float(np.sum(np.exp(-(W[s] - ref) / kT) * dz[s]))
    return -kT * math.log(K), flat, ref


def cmd_correct(a):
    p = json.loads(Path(a.funnel).read_text())
    T = a.temperature
    kT = KB * T
    d = load_pmf(a.pmf)
    z, W = d[:, 0], d[:, 1]
    zcc = p["zcc"]
    ub0 = a.unbound_from if a.unbound_from is not None else zcc + 0.5 * (z.max() - zcc)
    smax = a.site_max if a.site_max is not None else zcc
    if smax > zcc + 1e-9:
        print("note: the bound region reaches into the cone part; this is allowed, but check the scan below.")
    dg, flat, ref = binding_dg(z, W, p, T, smax, ub0)
    zmin_b = float(z[(z <= zcc) & np.isfinite(W)][np.nanargmin(W[(z <= zcc) & np.isfinite(W)])])
    lines = [f"funnel binding free energy   ({Path(a.pmf).name}, T = {T} K)", "",
             f"  funnel: cylinder radius {p['rcyl']} nm up to z = {zcc} nm, then a cone of {math.degrees(p['alpha']):.0f} deg",
             f"  bound region used      : z from {z.min():.2f} to {smax:.2f} nm  (lowest point of the PMF at z = {zmin_b:.2f} nm)",
             f"  unbound reference      : z >= {ub0:.2f} nm (the PMF there, corrected for the funnel cross-section, "
             f"is flat to {flat:.2f} kJ/mol)",
             "", f"  standard binding free energy   dG0 = {dg:.2f} kJ/mol  = {dg / 4.184:.2f} kcal/mol"
             f"   (Kd about {math.exp(dg / kT):.2e} mol/L)"]
    warn = []
    if flat > 1.0:
        warn.append(f"the unbound part is not flat ({flat:.2f} kJ/mol): the run is too short, or the funnel is too "
                    "short for the ligand to move freely. dG0 is not reliable.")
    # does the bound ligand stay inside the cylinder?
    fc = Path(a.pmf).resolve().parent.parent / "02_metad" / "FUNNEL_COLVAR"
    if fc.exists():
        v = np.loadtxt(fc, comments="#")
        v = v.reshape(-1, v.shape[-1])
        okp = np.isfinite(W) & (z <= zcc)
        fr = v[(v[:, 1] <= smax) & (v[:, 1] >= p["zmin"])]
        if len(fr) > 50 and okp.sum() > 3:
            # the metadynamics run visits all z about equally: weight every frame by the Boltzmann factor of its z
            # (divided by how often that z was visited) to get the distribution of rho in the bound state itself
            edges = np.r_[z[okp][0] - 1e-9, 0.5 * (z[okp][1:] + z[okp][:-1]), z[okp][-1] + 1e-9]
            ib = np.clip(np.digitize(fr[:, 1], edges) - 1, 0, okp.sum() - 1)
            seen = np.bincount(ib, minlength=okp.sum()).astype(float)
            wz = np.interp(fr[:, 1], z[okp], W[okp])
            w = np.exp(-(wz - wz.min()) / kT) / seen[ib]
            o = np.argsort(fr[:, 2])
            cw = np.cumsum(w[o]) / w.sum()
            r99 = float(fr[o, 2][min(np.searchsorted(cw, 0.99), len(o) - 1)])
            lines.insert(5, f"  cylinder check         : in the bound state the ligand is within {r99:.3f} nm of the axis "
                            f"99 % of the time; the cylinder radius is {p['rcyl']} nm")
            if r99 > 0.9 * p["rcyl"]:
                warn.append(f"the bound ligand reaches {r99:.2f} nm from the axis, close to the cylinder radius "
                            f"{p['rcyl']} nm. The wall cuts off part of the bound state: make the cylinder wider "
                            "(--rcyl) and run again.")
    # other estimates: sum of hills, and the first 60 / 80 % of the run
    est = []
    if d.shape[1] >= 4:
        est.append(("sum of hills (second estimator)", d[:, 3]))
    tp = Path(a.pmf).with_name("pmf_time.dat")
    if tp.exists():
        t = load_pmf(tp)
        for k, f in ((2, 40), (3, 60), (4, 80)):
            if t.shape[1] > k and len(t) == len(d) and np.allclose(t[:, 0], z):
                est.append((f"first {f} % of the run", t[:, k]))
    lines += ["", "  other estimates (they should agree within about 1 kJ/mol if the run has converged):"]
    vals = []
    for name, w in est:
        try:
            g, fl, _ = binding_dg(z, w, p, T, smax, ub0)
            vals.append(g)
            lines.append(f"    {name:34s}: {g:7.2f} kJ/mol")
        except Err:
            pass
    if vals:
        late = vals[-3:]
        if max(late) - min(late) > 2.0:
            warn.append("the estimates differ by more than 2 kJ/mol: not converged. Run longer "
                        "(metadgen.py run again extends it).")
    # scan of the bound-region limit
    sc = np.arange(max(zmin_b + 0.2, z.min() + 0.2), min(z.max(), zcc + 0.6) + 1e-9, 0.1)
    scan = np.array([[s, binding_dg(z, W, p, T, s, ub0)[0]] for s in sc])
    lines += ["", "  dG0 for different ends of the bound region (it should be flat where the ligand is bound; if it keeps "
                  "falling, the region contains unbound space):"]
    for s, g in scan[::max(1, len(scan) // 8)]:
        lines.append(f"    z <= {s:5.2f} nm : {g:7.2f} kJ/mol")
    lines += ["", "  What this number is: the free energy of moving one ligand from 1 mol/L solution into the bound",
              "  state. It uses the exact funnel area (cylinder, cone and the soft wall). It is only right if the ligand",
              "  in the bound state stays inside the cylinder (check: the rho of the ligand in COLVAR stays below the",
              f"  radius {p['rcyl']} nm) and if only one bound pose matters."]
    if warn:
        lines += ["", "  WARNINGS"] + [f"   - {w}" for w in warn]
    out = Path(a.out or Path(a.pmf).with_name("funnel_dg.txt"))
    out.write_text("\n".join(lines) + "\n")
    np.savetxt(out.with_name("funnel_dg_scan.dat"), scan, fmt="%.5f", header="site_max_nm dG0_kJ_per_mol")
    Wc = W + kT * np.log(np.array([area_eff(x, p, T) for x in z]) / area_eff(p["zmin"], p, T))
    np.savetxt(out.with_name("funnel_pmf_corrected.dat"), np.c_[z, W - ref, Wc - ref], fmt="%.5f",
               header="z_nm  pmf_kJ(zero=unbound, as simulated)  pmf_kJ_corrected_for_cone_area(flat when unbound)")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        ax.plot(z, W - ref, label="PMF from metadgen")
        ax.plot(z, Wc - ref, "--", label="corrected for the cone cross-section")
        ax.axvspan(z.min(), smax, color="0.9", label="bound region")
        ax.axvspan(ub0, z.max(), color="#cfe8cf", label="unbound reference")
        ax.set_xlabel("z along the funnel axis (nm)")
        ax.set_ylabel("free energy (kJ/mol)")
        ax.set_title(f"dG0 = {dg:.1f} kJ/mol")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out.with_name("funnel_pmf.png"), dpi=150)
        plt.close(fig)
    except ImportError:
        pass
    print("\n".join(lines))
    print(f"\nwrote {out.name}, funnel_dg_scan.dat, funnel_pmf_corrected.dat, funnel_pmf.png in {out.parent}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="funnel metadynamics helper for metadgen", prog="funnelgen.py")
    ap.add_argument("--version", action="version", version=__version__)
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("setup", help="find the funnel and write the PLUMED lines + a metadgen config")
    s.add_argument("--gro", required=True, help="structure with the ligand in the pocket (equilibrated)")
    s.add_argument("--ndx", required=True)
    s.add_argument("--receptor", required=True, help="index group of the protein (or other host)")
    s.add_argument("--ligand", required=True, help="index group of the ligand")
    s.add_argument("--base", help="your metadgen yaml: its settings are copied (top, mdp, run, time ...)")
    s.add_argument("--top"), s.add_argument("--mdp")
    s.add_argument("--out", default="funnel", help="folder for the results (default funnel)")
    s.add_argument("--pocket-group", help="index group of atoms around the pocket (instead of automatic)")
    s.add_argument("--gate-group", help="index group of atoms at the pocket entrance (instead of automatic)")
    s.add_argument("--ligand-atoms", help="index group of the ligand atoms that define its position (default: all heavy atoms)")
    s.add_argument("--pocket-cutoff", type=float, default=0.5, help="nm, receptor atoms this close to the ligand define the pocket")
    s.add_argument("--probe-radius", type=float, default=0.30, help="nm, clearance needed for the ligand to pass")
    s.add_argument("--rcyl", type=float, help="cylinder radius, nm (default 0.1 or larger if the ligand sits off axis)")
    s.add_argument("--angle", type=float, default=30.0, help="cone half-angle in degrees (default 30)")
    s.add_argument("--zmin", type=float), s.add_argument("--zcc", type=float), s.add_argument("--zmax", type=float)
    s.add_argument("--bulk-length", type=float, default=2.0, help="nm of cone beyond the pocket (default 2.0)")
    s.add_argument("--kappa", type=float, default=10000.0, help="wall stiffness kJ/mol/nm^2 (default 10000)")
    s.add_argument("--cv2", choices=("none", "rho"), default="none",
                   help="rho = also use the distance from the axis as a second CV (2D map)")
    s.add_argument("--no-driver", action="store_true", help="do not test the lines with plumed driver")
    c = sp.add_parser("correct", help="standard binding free energy from pmf.dat")
    c.add_argument("--pmf", required=True, help="pmf.dat written by metadgen (3-column format: z, pmf, ...)")
    c.add_argument("--funnel", required=True, help="funnel.json written by setup")
    c.add_argument("--temperature", type=float, default=300.0)
    c.add_argument("--site-max", type=float, help="end of the bound region in z, nm (default: end of the cylinder)")
    c.add_argument("--unbound-from", type=float, help="start of the unbound reference region, nm")
    c.add_argument("--out")
    a = ap.parse_args(argv)
    try:
        return {"setup": cmd_setup, "correct": cmd_correct}[a.cmd](a)
    except Err as e:
        print("ERROR:", e, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
