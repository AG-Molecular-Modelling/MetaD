"""Run: pytest tests/   Physics tests need gmx + PLUMED and are skipped without them (~6 min)."""
import argparse, json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np, pytest, yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import metadgen as M

needs = pytest.mark.skipif(not shutil.which("gmx"), reason="GROMACS not installed")
kT = M.KB * 300
MDP = """integrator = sd
define = -DPOSRES
dt = 0.004
nsteps = 5
rvdw = 1.6
rcoulomb = 1.6
vdw-modifier = none
coulombtype = cutoff
tc_grps = System
tau_t = 0.5
ref_t = 300
comm-mode = none
pull = yes
"""


def pair(d, x2=4.7, defaults="1 2 no 1.0 1.0", **over):
    """Two Lennard-Jones particles (eps 12 kJ/mol, sigma 0.34 nm) across the box edge."""
    (d / "topol.top").write_text(f"[ defaults ]\n{defaults}\n[ atomtypes ]\nAR 18 39.948 0.0 A 0.34 12.0\n"
        "[ moleculetype ]\nARG 1\n[ atoms ]\n1 AR 1 ARG AR 1 0.0 39.948\n[ system ]\npair\n[ molecules ]\nARG 2\n")
    row = lambda i, x: "%5d%-5s%5s%5d%8.3f%8.3f%8.3f\n" % (i, "ARG", "AR", i, x, 2, 2)
    (d / "eq.gro").write_text("pair\n 2\n" + row(1, .1) + row(2, x2) + "   5.0 5.0 5.0\n")
    (d / "index.ndx").write_text("[ A ]\n1\n[ B ]\n2\n")
    (d / "my.mdp").write_text(MDP)
    c = {"gro": "eq.gro", "top": "topol.top", "ndx": "index.ndx", "mdp": "my.mdp",
         "time": {"probe_ns": .5, "first_ns": 20, "max_ns": 20}, "run": {"mdrun_extra": "-ntomp 1"}}
    c.update(over)
    (d / "metad.yaml").write_text(yaml.safe_dump(c))
    return str(d / "metad.yaml")


def lj(r):
    u = 48 * ((.34 / r) ** 12 - (.34 / r) ** 6)
    return np.where(r > 1.6, 0, u)


@needs
def test_exact_answer_distance(tmp_path):
    f = pair(tmp_path)
    assert M.main(["run", "-c", f]) == 0
    q = np.genfromtxt(tmp_path / "metad_run/03_analysis/pmf.csv", delimiter=",", skip_header=1)
    x, h = q[:, 0], (q[1, 0] - q[0, 0]) / 2
    r = x[:, None] + np.linspace(-h, h, 41)
    ex = -kT * np.log((r ** 2 * np.exp(-lj(r) / kT)).mean(1))
    ref = x >= x[-1] - .1 * (x[-1] - x[0])
    ex -= ex[ref].mean()
    m = ex < ex.min() + 15
    rms = np.sqrt(np.nanmean((q[m, 1] - ex[m]) ** 2))
    print("rms error", rms)
    assert rms < 0.8
    mdp = M.read_mdp((tmp_path / "metad_run/02_metad/metad.mdp").read_text())
    assert "POSRES" not in mdp["define"] and "pull" not in mdp
    out = tmp_path / "metad_run/03_analysis"
    for f in ("pmf.dat", "pmf_time.dat", "cv_time.dat", "hill_height.dat", "result.txt", "result.json",
              "pmf.png", "pmf_time.png", "cv_time.png", "hill_height.png", "metad_report.png"):
        assert (out / f).stat().st_size > 100, f
    dat = np.loadtxt(out / "pmf.dat")
    assert dat.shape[1] == 5 and np.allclose(dat[:, 1], q[:, 1], atol=1e-4)
    txt = (out / "result.txt").read_text()
    assert "VERDICT" in txt and "1. SYSTEM" in txt and "far end - lowest point" in txt
    hh = np.loadtxt(out / "hill_height.dat")
    assert hh[:5, 1].mean() > 5 * hh[-5:, 1].mean()          # hills shrink (and the right column is written)


@needs
def test_z_mode_runs(tmp_path):
    f = pair(tmp_path, cv={"type": "z", "min": -1.5, "max": 1.5}, time={"probe_ns": .1, "first_ns": 2, "max_ns": 2})
    assert M.main(["run", "-c", f]) == 0
    q = np.genfromtxt(tmp_path / "metad_run/03_analysis/pmf.csv", delimiter=",", skip_header=1)
    assert q[0, 0] < -1.2 and q[-1, 0] > 1.2


@needs
def test_errors_are_clear(tmp_path, capsys):
    f = pair(tmp_path, cv={"type": "distance", "max": 2.6})
    assert M.main(["check", "-c", f]) == 1 and "half the box" in capsys.readouterr().err
    f = pair(tmp_path, group1="A", group2="NOPE")
    assert M.main(["check", "-c", f]) == 1 and "Groups there: A, B" in capsys.readouterr().err
    f = pair(tmp_path, typo=1)
    assert M.main(["check", "-c", f]) == 1 and "typo" in capsys.readouterr().err


@pytest.mark.parametrize("line,ff", [("1 3 yes 0.5 0.5", "opls"), ("1 2 yes 0.5 0.8333", "amber"),
                                     ("1 2 yes 1.0 1.0", "charmm"), ("1 2", "martini3")])
def test_detect_ff(tmp_path, line, ff):
    (tmp_path / "00_check").mkdir()
    (tmp_path / "00_check/processed.top").write_text(f"; x\n[ defaults ]\n; c\n{line}\n")
    assert M.detect_ff({"workdir": str(tmp_path)}) == ff


def test_trim_and_trips(tmp_path):
    p = tmp_path / "HILLS"
    p.write_text("#! FIELDS time d\n 1 0.5\n 2 0.5\n 3 0.5\n 4 0.")
    M.trim(p, 2)
    assert p.read_text() == "#! FIELDS time d\n 1 0.5\n 2 0.5\n"
    assert M.round_trips(np.array([.1, .5, .9, .5, .9, .1, .9]), .3, .7) == 1


def test_box_limit(tmp_path):
    g = tmp_path / "a.gro"
    g.write_text("t\n 0\n 5 5 5\n")
    assert M.min_image_limit(g)[0] == pytest.approx(2.5)
    g.write_text("t\n 0\n 5 5 3.53553 0 0 0 0 2.5 2.5\n")      # rhombic dodecahedron
    assert M.min_image_limit(g)[0] == pytest.approx(2.5, abs=1e-3)


def test_env_setting_is_accepted_and_expanded(tmp_path):
    f = pair(tmp_path, run={"env": {"LD_PRELOAD": "$HOME/lib/libstdc++.so.6"}})
    c = M.load(f)
    assert c["run"]["env"] == {"LD_PRELOAD": "$HOME/lib/libstdc++.so.6"}
    with pytest.raises(M.Err, match="unknown setting"):
        M.load(pair(tmp_path, run={"typo": 1}))


# ---------------------------------------------------------------- new in 0.2: CV list, GPU, command line
def ndx_files(d):
    (d / "index.ndx").write_text("[ A ]\n" + " ".join(map(str, range(1, 11))) + "\n[ B ]\n" + " ".join(
        map(str, range(11, 21))) + "\n[ C ]\n" + " ".join(map(str, range(21, 31))) + "\n")
    (d / "t.gro").write_text("x\n 0\n 5 5 5\n")
    (d / "t.top").write_text("x")


def cfg(d, cv, **over):
    ndx_files(d)
    c = {"gro": "t.gro", "top": "t.top", "ndx": "index.ndx", "group1": "A", "group2": "B", "cv": cv}
    c.update(over)
    (d / "m.yaml").write_text(yaml.safe_dump(c))
    return str(d / "m.yaml")


def test_cv_parsing_and_messages(tmp_path):
    c = M.load(cfg(tmp_path, {"type": "distance"}))                    # old style: one CV called d
    assert [q["name"] for q in c["cvs"]] == ["d"]
    c = M.load(cfg(tmp_path, [{"type": "distance"}, {"type": "gyration", "group": "C", "max": 1.5},
                             {"type": "torsion", "atoms": [1, 2, 3, 4]}][:2]))
    assert [q["name"] for q in c["cvs"]] == ["d", "rg"] and c["cvs"][1]["walls_hi"]
    t = M.load(cfg(tmp_path, {"type": "torsion", "atoms": [1, 2, 3, 4]}))["cvs"][0]
    assert t["periodic"] and t["min"] == pytest.approx(-3.14159, abs=1e-4) and not t["walls_hi"]
    assert M.load(cfg(tmp_path, {"type": "z", "min": "-pi", "max": "pi/2"}))["cvs"][0]["min"] == pytest.approx(-np.pi)
    bad = [([{"type": "distance"}] * 3, "one CV"),
           ({"type": "z"}, "needs both min and max"),
           ({"type": "gyration", "group": "NOPE"}, "Groups there"),
           ({"type": "angle", "atoms": [1, 2]}, "list of 3"),
           ({"type": "coordination"}, "r0"),
           ({"type": "plumed", "name": "v", "lines": ["w: DISTANCE ATOMS=1,2"], "min": 0, "max": 1}, "defines the label"),
           ({"type": "wiggle"}, "unknown"),
           ({"type": "distance", "oops": 1}, "unknown setting 'oops'"),
           ([{"type": "distance", "name": "metad"}], "not allowed")]
    for cv, msg in bad:
        with pytest.raises(M.Err, match=msg):
            M.load(cfg(tmp_path, cv))


@pytest.mark.skipif(not shutil.which("plumed"), reason="plumed command not installed")
def test_generated_plumed_input_is_valid(tmp_path):
    cvs = [{"name": "d", "type": "distance"}, {"name": "zz", "type": "z", "min": -1, "max": 1},
           {"name": "rg", "type": "gyration", "group": "C", "max": 1.5},
           {"name": "cn", "type": "coordination", "r0": 0.6, "max": 20},
           {"name": "an", "type": "angle", "atoms": [1, 2, 3]}, {"name": "tor", "type": "torsion", "atoms": [1, 2, 3, 4]},
           {"name": "my", "type": "plumed", "lines": ["my: DISTANCE ATOMS=1,25"], "min": 0, "max": 2}]
    for q in cvs:
        c = M.load(cfg(tmp_path, [q]))
        M.wd(c).mkdir(exist_ok=True)
        M.write_ndx(M.wd(c, "index.ndx"), M.read_ndx(c["ndx"]))
        f = tmp_path / f"{q['name']}.dat"
        f.write_text(M.plumed_cvs(c) + M.plumed_walls(c, c["cvs"]) + f"PRINT ARG={q['name']} STRIDE=1 FILE=o\n")
        p = subprocess.run(["plumed", "driver", "--plumed", str(f), "--parse-only", "--natoms", "40", "--kt", "2.5"],
                           capture_output=True, text=True, cwd=tmp_path)
        assert "ERROR" not in p.stdout + p.stderr, (q["name"], p.stdout + p.stderr)


FAKE = """#!/bin/bash
if [ "$1" = "--version" ]; then echo "GROMACS version:    2025.4"; echo "GPU support:        %s"; echo "MPI library:        thread_mpi"; exit 0; fi
if [ "$1" = "mdrun" ]; then
  case "$*" in
    *"-update gpu"*) echo "Update task can not run on the GPU, because the following condition(s) were not satisfied:"; echo "  Nose-Hoover temperature coupling is not supported."; echo ""; exit 1;;
    *) exit 0;;
  esac
fi
exit 0
"""


def fake_gmx(d, support="CUDA"):
    f = d / "fakegmx"
    f.write_text(FAKE % support)
    f.chmod(0o755)
    return str(f)


def test_gpu_choice_with_fake_gromacs(tmp_path):
    (tmp_path / "x.tpr").write_text("tpr")
    c = M.load(cfg(tmp_path, {"type": "distance"}, run={"gmx": fake_gmx(tmp_path), "ntomp": 4, "gpu_id": "1"}))
    r = M.decide_gpu(c, tmp_path / "x.tpr", "# plumed\n")
    assert r["flags"] == ["-nb", "gpu", "-pme", "gpu", "-bonded", "gpu"] and "Nose-Hoover" in r["note"]
    assert M.gpu_flags(c, "x", tmp_path) == r["flags"]                      # read back from gpu_flags.json
    a = M.mdrun_args(c, "x", "p.dat", gpu=r["flags"])
    assert a[:5] == ["mdrun", "-deffnm", "x", "-plumed", "p.dat"] and "-ntomp" in a and "-gpu_id" in a
    c = M.load(cfg(tmp_path, {"type": "distance"}, run={"gmx": fake_gmx(tmp_path, "disabled")}))
    assert M.decide_gpu(c, tmp_path / "x.tpr", "")["flags"] == []
    c = M.load(cfg(tmp_path, {"type": "distance"}, run={"gmx": fake_gmx(tmp_path, "disabled"), "gpu": "on"}))
    with pytest.raises(M.Err, match="without GPU support"):
        M.decide_gpu(c, tmp_path / "x.tpr", "")
    c = M.load(cfg(tmp_path, {"type": "distance"}, run={"gmx": fake_gmx(tmp_path), "gpu": "off"}))
    assert M.decide_gpu(c, tmp_path / "x.tpr", "")["flags"] == []
    c = M.load(cfg(tmp_path, {"type": "distance"}, run={"gmx": fake_gmx(tmp_path), "mdrun_extra": "-nb cpu"}))
    assert M.decide_gpu(c, tmp_path / "x.tpr", "")["flags"] == []


def test_thermostat_is_replaced_only_when_a_gpu_can_be_used(tmp_path):
    f = cfg(tmp_path, {"type": "distance"}, mdp="my.mdp")
    (tmp_path / "my.mdp").write_text("integrator = md\ndt = 0.002\ntcoupl = Nose-Hoover\ntc-grps = System\nref-t = 300\n")
    c = M.load(f)
    c["_info"] = "GPU support: CUDA\n"
    o, T, notes = M.base_mdp(c)
    assert o["tcoupl"] == "V-rescale" and any("thermostat changed" in n for n in notes)
    c["run"]["gpu_thermostat"] = "keep"
    assert M.base_mdp(c)[0]["tcoupl"] == "Nose-Hoover"
    c["run"]["gpu_thermostat"] = "Berendsen"
    assert M.base_mdp(c)[0]["tcoupl"] == "Berendsen"
    c["_info"] = "GPU support: disabled\n"
    assert M.base_mdp(c)[0]["tcoupl"] == "Nose-Hoover"
    c["_info"], c["run"]["gpu"], c["run"]["gpu_thermostat"] = "GPU support: CUDA\n", "off", "V-rescale"
    assert M.base_mdp(c)[0]["tcoupl"] == "Nose-Hoover"


def test_command_line_options(tmp_path, capsys):
    f = cfg(tmp_path, {"type": "distance"})
    assert M.main(["check", "-c", f, "--gmx", "definitely_not_gromacs"]) == 1
    assert "definitely_not_gromacs" in capsys.readouterr().err
    c = M.load(f)
    a = argparse.Namespace(gmx="gmx_2025", plumed_kernel="/x/libplumedKernel.so", gpu="off", gpu_id="0", ntomp=6,
                           mdrun_extra="-pin on", workdir=str(tmp_path / "elsewhere"))
    M.apply_overrides(c, a)
    assert c["run"]["gmx"] == "gmx_2025" and c["run"]["gpu"] == "off" and c["run"]["ntomp"] == 6
    assert c["workdir"] == str(tmp_path / "elsewhere") and c["run"]["plumed_kernel"] == "/x/libplumedKernel.so"
    assert "--gmx" in M.passthrough(a) and "--workdir" in M.passthrough(a)
    for sub in ("check", "probe", "run", "analyze", "status", "slurm"):
        with pytest.raises(SystemExit) as e:
            M.main([sub, "--help"])
        assert e.value.code == 0
    assert "--gmx" in capsys.readouterr().out
    M.main(["init", "--gro", str(tmp_path / "t.gro"), "--top", str(tmp_path / "t.top"), "--ndx", str(tmp_path / "index.ndx"),
            "-1", "A", "-2", "B", "--gmx", "gmx_2025", "-c", str(tmp_path / "new.yaml")])
    assert M.load(tmp_path / "new.yaml")["run"]["gmx"] == "gmx_2025"


def test_changed_mdp_after_probe_is_reported(tmp_path, capsys):
    c = M.load(cfg(tmp_path, {"type": "distance"}, built_in_mdp={"forcefield": "opls"}))
    c["_info"] = "GPU support: disabled\n"
    M.wd(c).mkdir()
    q = c["cvs"][0]
    cvp = {k: q[k] for k in ("name", "type", "unit", "periodic", "min", "max", "walls_lo", "walls_hi")}
    cvp.update({"sigma": 0.03, "grid_min": 0, "grid_max": 9, "spacing": 0.006, "probe_mean": 1, "probe_std": .1})
    M.wd(c, "params.json").write_text(json.dumps({"T": 300, "dt": 0.002, "pace": 500, "cvs": [cvp],
                                                 "mdp": {"tcoupl": "Nose-Hoover"}}))
    M.do_probe(c)
    assert "NO effect" in capsys.readouterr().err


def test_old_params_file_is_upgraded(tmp_path):
    c = M.load(cfg(tmp_path, {"type": "distance"}))
    (tmp_path / "01_probe").mkdir()
    P = M.upgrade_params(c, {"T": 300, "dt": .002, "pace": 500, "sigma": 0.0333, "min": None, "max": 3.08,
                             "probe_mean": 1.09, "probe_std": .066, "mdp": {}})
    q = P["cvs"][0]
    assert q["name"] == "d" and q["sigma"] == 0.0333 and q["walls_hi"] and q["grid_max"] > 4.08
    assert M.upgrade_params(c, P) is P


@needs
def test_two_cv_map_matches_exact_answer(tmp_path):
    """Two Lennard-Jones particles; CVs = x and y part of their distance vector. The exact map is
    F(x,y) = -kT ln( integral over z of exp(-u/kT) )."""
    f = pair(tmp_path, cv=[{"type": "x", "min": -1.5, "max": 1.5}, {"type": "y", "min": -1.5, "max": 1.5}],
             time={"probe_ns": .3, "first_ns": 40, "max_ns": 40})
    assert M.main(["run", "-c", f]) == 0
    out = tmp_path / "metad_run/03_analysis"
    for n in ("fes2d.dat", "fes2d.png", "fes2d_time.dat", "fes2d_time.png", "fes_x.dat", "fes_y.dat", "fes_x.png",
              "fes_y.png", "cv_plane.png", "cv_time.dat", "hill_height.dat", "metad_report.png", "result.txt"):
        assert (out / n).stat().st_size > 100, n
    x, y, F, err, Fh = np.loadtxt(out / "fes2d.dat").T
    z = np.linspace(-2.5, 2.5, 2501)
    ex = np.array([-kT * np.log(np.sum(np.exp(-lj(np.sqrt(a * a + b * b + z * z)) / kT)) * (z[1] - z[0]))
                   for a, b in zip(x, y)])
    m = np.isfinite(F) & (F < np.nanmin(F) + 15)
    for est in (F, Fh):
        dd = (est - ex)[m]
        rms = np.sqrt(np.mean((dd - dd.mean()) ** 2))
        print("2D rms error", rms)
        assert rms < 1.2
    r = json.loads((out / "result.json").read_text())
    assert r["kind"] == "2D" and len(r["lowest_spots"]) >= 2 and "2D free energy map" in (out / "result.txt").read_text()
