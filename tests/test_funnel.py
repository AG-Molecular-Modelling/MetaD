"""Tests for funnelgen.py. Run: pytest tests/test_funnel.py   (the physics test needs gmx + PLUMED, about 5 min)"""
import json, math, shutil, sys
from pathlib import Path
import numpy as np, pytest, yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import funnelgen as F
import metadgen as M

needs_gmx = pytest.mark.skipif(not (shutil.which("gmx") and shutil.which("plumed")), reason="gmx/plumed missing")
needs_plumed = pytest.mark.skipif(not shutil.which("plumed"), reason="plumed missing")
T = 300.0
kT = F.KB * T
EPS, SIG = 20.0, 0.34


def bowl(d, box=6.0, ns=30):
    """A frozen cup of 31 LJ atoms (open towards +z) and one LJ ligand sitting on its floor."""
    c = np.array([box / 2] * 3)
    rec = [c]
    rec += [c + [0.5 * math.cos(a), 0.5 * math.sin(a), -0.3] for a in 2 * math.pi * np.arange(6) / 6]
    rec += [c + [0.55 * math.cos(a), 0.55 * math.sin(a), 0.40] for a in 2 * math.pi * np.arange(8) / 8]
    rec += [c + [0.70 * math.cos(a), 0.70 * math.sin(a), 0.80] for a in 2 * math.pi * np.arange(8) / 8 + 0.2]
    rec += [c + [0.90 * math.cos(a), 0.90 * math.sin(a), 1.30] for a in 2 * math.pi * np.arange(8) / 8 + 0.4]
    lig = c + [0.03, 0.02, 0.34]
    rows = [("%5d%-5s%5s%5d" % (1, "REC", f"C{i + 1}", i + 1)) + "%8.3f%8.3f%8.3f\n" % tuple(p) for i, p in enumerate(rec)]
    n = len(rec) + 1
    rows.append(("%5d%-5s%5s%5d" % (2, "LIG", "C1", n)) + "%8.3f%8.3f%8.3f\n" % tuple(lig))
    (d / "bowl.gro").write_text(f"bowl\n{n}\n" + "".join(rows) + f"   {box} {box} {box}\n")
    (d / "index.ndx").write_text("[ REC ]\n" + " ".join(map(str, range(1, n))) + f"\n[ LIG ]\n{n}\n")
    (d / "topol.top").write_text(
        f"[ defaults ]\n1 2 no 1.0 1.0\n[ atomtypes ]\nAR 18 39.948 0.0 A {SIG} {EPS}\n"
        "[ moleculetype ]\nREC 1\n[ atoms ]\n" +
        "".join(f"{i} AR 1 REC C{i} {i} 0.0 39.948\n" for i in range(1, n)) +
        "[ moleculetype ]\nLIG 1\n[ atoms ]\n1 AR 1 LIG C1 1 0.0 39.948\n[ system ]\nbowl\n[ molecules ]\nREC 1\nLIG 1\n")
    (d / "my.mdp").write_text("integrator = sd\ndt = 0.004\nnsteps = 5\nrvdw = 1.6\nrcoulomb = 1.6\nvdw-modifier = none\n"
                              "coulombtype = cutoff\ntc_grps = System\ntau_t = 0.5\nref_t = 300\ncomm-mode = none\n"
                              "freezegrps = REC\nfreezedim = Y Y Y\n")
    base = {"gro": "bowl.gro", "top": "topol.top", "ndx": "index.ndx", "mdp": "my.mdp",
            "time": {"probe_ns": 0.5, "first_ns": ns, "max_ns": ns}, "run": {"mdrun_extra": "-ntomp 1"}}
    (d / "metad.yaml").write_text(yaml.safe_dump(base))
    return np.array(rec), lig


def exact_W(p, rec, A, u, zs):
    """-kT ln of the Boltzmann integral over the funnel cross-section at each z (soft wall included)"""
    e1 = np.cross(u, [1, 0, 0]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    out = []
    for z in zs:
        R = float(F.funnel_radius(z, p))
        rho = np.arange(0.0025, R + 0.15, 0.005)
        phi = np.linspace(0, 2 * math.pi, 48, endpoint=False)
        r, ph = np.meshgrid(rho, phi)
        P = A + z * u + r[..., None] * (np.cos(ph)[..., None] * e1 + np.sin(ph)[..., None] * e2)
        d = np.linalg.norm(P[:, :, None, :] - rec[None, None], axis=-1)
        uu = np.where(d > 1.6, 0, 4 * EPS * ((SIG / d) ** 12 - (SIG / d) ** 6)).sum(-1)
        wall = np.where(r > R, p["kappa"] * (r - R) ** 2, 0)
        w = np.exp(-(uu + wall) / kT) * r * 0.005 * (2 * math.pi / 48)
        out.append(w.sum())
    return -kT * np.log(np.array(out))


def test_standard_state_formula_matches_direct_integral():
    """No simulation: a PMF made from a known potential, the free ligand in the cone, and the formula."""
    p = {"rcyl": 0.1, "zcc": 0.8, "zmin": -0.5, "zmax": 2.5, "alpha": math.radians(30), "kappa": 10000.0}
    z = np.linspace(-0.45, 2.45, 400)
    dz = z[1] - z[0]
    well = -40 * np.exp(-((z - 0.1) / 0.08) ** 2)                      # bound state at z = 0.1
    area = np.array([F.area_eff(x, p, T) for x in z])
    W = -kT * np.log(area) + well + 7.3                                 # arbitrary zero
    site = 0.8
    dg, flat, _ = F.binding_dg(z, W, p, T, site, 1.8)
    s = z <= site
    K = F.C0 * np.sum(area[s] * np.exp(-well[s] / kT)) * dz            # C0 * 3D integral of exp(-U/kT)
    assert dg == pytest.approx(-kT * math.log(K), abs=0.05) and flat < 0.01


@needs_plumed
def test_setup_finds_the_way_out(tmp_path):
    bowl(tmp_path)
    assert F.main(["setup", "--gro", str(tmp_path / "bowl.gro"), "--ndx", str(tmp_path / "index.ndx"),
                   "--receptor", "REC", "--ligand", "LIG", "--base", str(tmp_path / "metad.yaml"),
                   "--out", str(tmp_path / "f")]) == 0
    p = json.loads((tmp_path / "f/funnel.json").read_text())
    assert p["axis_angle_to_free_path_deg"] < 25 and p["start"]["rho"] < 0.9 * p["rcyl"]
    assert p["zmin"] < p["start"]["z"] < p["zcc"] < p["zmax"]
    c = M.load(tmp_path / "f/metad_funnel.yaml")            # metadgen accepts what funnelgen writes
    assert [q["name"] for q in c["cvs"]] == ["fz"] and any("funnel_wall" in x for x in c["plumed_extra"])
    assert "UPPER_WALLS" in M.plumed_cvs(c) and c["analysis"]["zero"] == "far"
    # 2D version
    assert F.main(["setup", "--gro", str(tmp_path / "bowl.gro"), "--ndx", str(tmp_path / "index.ndx"),
                   "--receptor", "REC", "--ligand", "LIG", "--base", str(tmp_path / "metad.yaml"),
                   "--out", str(tmp_path / "g"), "--cv2", "rho"]) == 0
    assert [q["name"] for q in M.load(tmp_path / "g/metad_funnel.yaml")["cvs"]] == ["fz", "rho"]


@needs_gmx
def test_funnel_simulation_matches_exact(tmp_path):
    rec, lig = bowl(tmp_path, ns=70)
    assert F.main(["setup", "--gro", str(tmp_path / "bowl.gro"), "--ndx", str(tmp_path / "index.ndx"),
                   "--receptor", "REC", "--ligand", "LIG", "--base", str(tmp_path / "metad.yaml"),
                   "--out", str(tmp_path / "f"), "--rcyl", "0.2"]) == 0
    assert M.main(["run", "-c", str(tmp_path / "f/metad_funnel.yaml")]) == 0
    out = tmp_path / "f/metad_funnel/03_analysis"
    d = np.loadtxt(out / "pmf.dat", comments="#")
    z, W = d[:, 0], d[:, 1]
    p = json.loads((tmp_path / "f/funnel.json").read_text())
    names, xyz, box = F.read_gro(tmp_path / "bowl.gro")
    A = F.center(xyz[np.array(p["pocket_atoms"]) - 1], box)
    B = F.center(xyz[np.array(p["gate_atoms"]) - 1], box)
    u = (B - A) / np.linalg.norm(B - A)
    ex = exact_W(p, xyz[:-1], A, u, z)
    ref = z >= z[-1] - 0.1 * (z[-1] - z[0])
    exz = ex - ex[ref].mean()
    m = exz < exz.min() + 15
    rms = float(np.sqrt(np.mean((W[m] - exz[m]) ** 2)))
    print("rms error of the PMF", rms)
    assert rms < 1.5
    # binding free energy from the simulation and from the exact curve
    assert F.main(["correct", "--pmf", str(out / "pmf.dat"), "--funnel", str(tmp_path / "f/funnel.json"),
                   "--temperature", "300"]) == 0
    dg_sim = F.binding_dg(z, W, p, T, p["zcc"], p["zcc"] + 0.5 * (z[-1] - p["zcc"]))[0]
    dg_ex = F.binding_dg(z, ex, p, T, p["zcc"], p["zcc"] + 0.5 * (z[-1] - p["zcc"]))[0]
    print("dG0 simulation", dg_sim, "exact", dg_ex)
    assert abs(dg_sim - dg_ex) < 1.5
    # the answer must not depend on the cylinder radius: exact curve for a 50 % wider cylinder
    p3 = dict(p, rcyl=0.3)
    ex3 = exact_W(p3, xyz[:-1], A, u, z)
    dg3 = F.binding_dg(z, ex3, p3, T, p["zcc"], p["zcc"] + 0.5 * (z[-1] - p["zcc"]))[0]
    print("dG0 exact with rcyl 0.3:", dg3)
    assert abs(dg_sim - dg3) < 1.5
    txt = (out / "funnel_dg.txt").read_text()
    assert "cylinder check" in txt
    for f in ("funnel_dg.txt", "funnel_dg_scan.dat", "funnel_pmf.png", "funnel_pmf_corrected.dat"):
        assert (out / f).stat().st_size > 50, f
