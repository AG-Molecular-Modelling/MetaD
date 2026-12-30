"""Tests for cvpick.py. The statistics tests need no GROMACS; the last test runs a short exploring run."""
import shutil, sys
from pathlib import Path
import numpy as np, pytest, yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cvpick as C
import metadgen as M
from test_metadgen import pair

needs = pytest.mark.skipif(not (shutil.which("gmx") and shutil.which("plumed")), reason="gmx/plumed missing")


def ou(n, tau, rng, dt=1.0):
    a, x = np.exp(-dt / tau), np.zeros(n)
    e = rng.standard_normal(n) * np.sqrt(1 - a * a)
    for i in range(1, n):
        x[i] = a * x[i - 1] + e[i]
    return x


def test_tau_int_of_known_process():
    rng = np.random.default_rng(1)
    x = ou(200000, 50.0, rng)
    assert C.tau_int(x, 1.0) == pytest.approx(50.0, rel=0.2)
    assert C.tau_int(rng.standard_normal(20000), 1.0) < 1.0


def double_well(n, rng, barrier=4.0, D=0.05, sub=20):
    """positions of a particle in U = barrier*(x^2-1)^2 (kT), noted every 1 ps: two states, slow hopping"""
    x, out, h = 1.0, np.empty(n), 1.0 / sub
    for i in range(n):
        for _ in range(sub):
            x += -D * 4 * barrier * x * (x * x - 1) * h + np.sqrt(2 * D * h) * rng.standard_normal()
        out[i] = x
    return out


def fake_colvar(path, n=60000):
    rng = np.random.default_rng(3)
    d = 1.5 + 0.4 * ou(n, 30.0, rng)                                  # main CV, relaxes in 30 ps
    copy = 2 * d + 0.02 * rng.standard_normal(n)                      # a function of d: no new information
    hidden = double_well(n, rng)                                      # two states with a barrier, independent of d
    noise = rng.standard_normal(n)                                    # fast
    from math import erf
    slow_flat = np.array([0.5 * (1 + erf(v / 2 ** 0.5)) for v in ou(n, 300.0, rng)])   # slow, uniform: like an orientation
    t = np.arange(n, dtype=float)
    cols = {"d": d, "copy": copy, "hidden": hidden, "noise": noise, "slow_flat": slow_flat}
    path.write_text("#! FIELDS time " + " ".join(cols) + "\n" +
                    "\n".join(" ".join(f"{v:.6g}" for v in r) for r in np.c_[t, *cols.values()]) + "\n")


def test_picks_the_hidden_slow_variable(tmp_path, capsys):
    f = pair(tmp_path)                                                # config + files (gmx is not run here)
    col = tmp_path / "fake.colvar"
    fake_colvar(col)
    cand = tmp_path / "cand.yaml"
    cand.write_text(yaml.safe_dump({"cv": [
        {"name": "copy", "type": "plumed", "lines": ["copy: DISTANCE ATOMS=1,2"], "min": 0, "max": 5},
        {"name": "hidden", "type": "plumed", "lines": ["hidden: DISTANCE ATOMS=1,2"], "min": -3, "max": 3},
        {"name": "noise", "type": "plumed", "lines": ["noise: DISTANCE ATOMS=1,2"], "min": -3, "max": 3},
        {"name": "slow_flat", "type": "plumed", "lines": ["slow_flat: DISTANCE ATOMS=1,2"], "min": 0, "max": 1}]}))
    out = tmp_path / "pick"
    assert C.main(["-c", f, "--candidates", str(cand), "--colvar", str(col), "--primary", "d", "--out", str(out),
                   "--lag-ps", "20"]) == 0
    txt = (out / "cvpick.txt").read_text()
    assert "use two CVs: d and hidden" in txt
    assert "copy of d" in txt and "TICA" in txt
    assert "slow, but no barrier" in txt.split("slow_flat")[1].splitlines()[0]     # slow variable without barrier is not chosen
    y = yaml.safe_load((out / "metad_auto.yaml").read_text())
    assert [q["name"] for q in y["cv"]] == ["d", "hidden"] and y["workdir"] == "metad_auto"
    assert y["cv"][1]["min"] == -3                                    # user's range is kept
    c = M.load(out / "metad_auto.yaml")                               # and metadgen accepts the file
    assert [q["name"] for q in c["cvs"]] == ["d", "hidden"]
    for fn in ("cv_ranking.dat", "cv_ranking.png", "cv_plane.png", "cv_candidates_time.dat"):
        assert (out / fn).stat().st_size > 50
    # one CV is enough when nothing hidden exists
    out2 = tmp_path / "pick2"
    assert C.main(["-c", f, "--candidates", str(cand), "--colvar", str(col), "--primary", "d", "--out", str(out2),
                   "--min-tau", "1000"]) == 0
    assert "d alone is enough" in (out2 / "cvpick.txt").read_text()
    y2 = yaml.safe_load((out2 / "metad_auto.yaml").read_text())
    assert [q["name"] for q in y2["cv"]] == ["d"]


def test_bad_input_messages(tmp_path, capsys):
    f = pair(tmp_path)
    (tmp_path / "x.colvar").write_text("1 2 3\n")
    assert C.main(["-c", f, "--colvar", str(tmp_path / "x.colvar")]) == 1
    assert "FIELDS" in capsys.readouterr().err
    assert C.main(["-c", f, "--colvar", str(tmp_path / "x.colvar"), "--primary", "nope"]) == 1
    assert "not a candidate" in capsys.readouterr().err


@needs
def test_explore_run_end_to_end(tmp_path):
    f = pair(tmp_path, group1="A", group2="B")
    out = tmp_path / "pick"
    assert C.main(["-c", f, "--explore-ns", "1", "--out", str(out)]) == 0
    assert (out / "cvpick.txt").exists() and (out / "metad_auto.yaml").exists()
    M.load(out / "metad_auto.yaml")
    assert "biased run" in (out / "cvpick.txt").read_text()
