#!/usr/bin/env python3
"""cvpick - choose the collective variables for metadgen from data, and write the config for them.

You give it a metadgen config (the same file) and a list of candidate variables. It gets time series of all the
candidates, then asks:
  - which candidate has a free-energy barrier of its own, and is slow to cross it, even when the main variable
    (for example the distance) is held fixed? That is a hidden barrier: it must be a CV too.
    (A variable that is only slow, like the orientation of a molecule, has no barrier and is not chosen.)
  - which candidates are only a copy of the main CV (no new information)?
It writes a ranking, a short report in plain language and a metadgen config (metad_auto.yaml) with the chosen CVs.

Where the data come from (choose one):
  --colvar FILE   a PLUMED COLVAR file that you already have (columns = candidate names)
  --traj FILE     a trajectory (.xtc/.trr): the candidates are computed with 'plumed driver'
  (nothing)       a short exploring run is made: normal MD pushed along the main CV (well-tempered metadynamics).
                  This needs GROMACS + PLUMED, like metadgen.

Keep this file next to metadgen.py. Theory in README.md ("Choosing CVs automatically").
"""
import argparse
import re
import math
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metadgen as M  # noqa: E402

__version__ = "0.1.0"


# ----------------------------------------------------------------------------- candidates
def auto_candidates(c, groups):
    """Raw CV definitions (as written in the yaml) for the standard candidates of this system."""
    out = []
    g1, g2 = c["group1"], c["group2"]
    box = M.box_vectors(c["gro"])
    half = float(min(box[0, 0], box[1, 1], box[2, 2]) / 2 - 0.15)
    if g1 and g2:
        out.append({"name": "d", "type": "distance", "group1": g1, "group2": g2})
        for ax in "xyz":
            out.append({"name": f"d{ax}", "type": ax, "group1": g1, "group2": g2, "min": -half, "max": half})
        n1, n2 = len(groups[g1]), len(groups[g2])
        if n1 * n2 <= 2_000_000:
            for r0 in (0.5, 0.8):
                out.append({"name": f"cn{int(r0 * 10):02d}", "type": "coordination", "group1": g1, "group2": g2,
                            "r0": r0})
    if g2 and len(groups[g2]) >= 4:
        out.append({"name": "rg", "type": "gyration", "group": g2})
    return out


def build_pool(c, groups, extra_file):
    """All candidates as (raw, parsed) pairs: your yaml 'cv' first, then your file, then the standard ones."""
    raws = []
    cv = c["_raw_cv"]
    if cv:
        raws += [cv] if isinstance(cv, dict) else list(cv)
    if extra_file:
        d = yaml.safe_load(Path(extra_file).read_text())
        d = d.get("cv", d) if isinstance(d, dict) else d
        if isinstance(d, dict):
            d = [d]
        if not isinstance(d, list):
            raise M.Err(f"{extra_file}: give a list of CV definitions (like the 'cv:' list in metad.yaml)")
        raws += d
    pool, names = [], set()
    for raw in raws + auto_candidates(c, groups):
        raw = dict(raw)
        cc = dict(c)
        cc["cv"] = [raw]
        try:
            q = M.parse_cvs(cc, groups)[0]
        except M.Err as e:
            if raw in raws:
                raise
            print(f"note: standard candidate {raw.get('name')} skipped: {e}")
            continue
        if q["name"] in names:
            continue
        names.add(q["name"])
        raw["name"] = q["name"]
        pool.append((raw, q))
    if len(pool) < 2:
        raise M.Err("fewer than two candidates. Give more in --candidates FILE, or set group1/group2 in the config.")
    return pool


# ----------------------------------------------------------------------------- data
def read_colvar(path):
    names = None
    for line in Path(path).read_text().splitlines():
        if line.startswith("#! FIELDS"):
            names = line.split()[2:]
            break
    if not names:
        raise M.Err(f"{path} has no '#! FIELDS' header line (a PLUMED COLVAR file has one)")
    d = np.loadtxt(path, comments="#")
    d = d.reshape(-1, len(names))
    return names, d


def run_driver(c, pool, traj, out, frame_ps, plumed_exe):
    out.mkdir(parents=True, exist_ok=True)
    c2 = dict(c)
    c2["cvs"] = [q for _, q in pool]
    c2["plumed_extra"] = []
    if not frame_ps:
        r = subprocess.run(shlex.split(c["run"]["gmx"]) + ["check", "-f", str(traj)], capture_output=True, text=True,
                           stdin=subprocess.DEVNULL)
        t = [float(x) for x in re.findall(r"Reading frame\s+\d+ time\s+([0-9.]+)", r.stdout + r.stderr)[:2]]
        if len(t) < 2 or t[1] <= t[0]:
            raise M.Err("could not read the time between frames of the trajectory. Give it: --frame-ps 10")
        frame_ps = t[1] - t[0]
    names = [q["name"] for _, q in pool]
    (out / "driver.dat").write_text(M.plumed_cvs(c2) + f"PRINT ARG={','.join(names)} STRIDE=1 FILE=COLVAR_driver\n")
    flag = "--mf_xtc" if str(traj).endswith(".xtc") else "--mf_trr"
    r = subprocess.run([plumed_exe, "driver", "--plumed", "driver.dat", flag, str(Path(traj).resolve()),
                        "--timestep", str(frame_ps), "--trajectory-stride", "1"],
                       cwd=out, capture_output=True, text=True)
    if r.returncode or not (out / "COLVAR_driver").exists():
        raise M.Err("plumed driver failed:\n" + (r.stdout + r.stderr)[-1500:])
    nm, d = read_colvar(out / "COLVAR_driver")
    return nm, d


def explore(c, pool, primary, ns, out):
    """Short run: normal MD with a well-tempered metadynamics bias on the primary CV only. The other candidates are
    printed. Their behaviour at fixed primary CV is not changed by that bias."""
    o, T = M.do_check(c)
    d = M.wd(c, "cvpick_explore")
    d.mkdir(parents=True, exist_ok=True)
    c2 = dict(c)
    c2["cvs"] = [q for _, q in pool]
    c2["plumed_extra"] = []
    dt = float(o["dt"])
    first = "keep" if M.has_velocities(c["gro"]) else "new_vel"
    M.write_mdp(d / "explore.mdp", M.run_mdp(o, ns, first, 1))
    M.grompp(c, "explore.mdp", c["gro"], "explore.tpr", d)
    pq = next(q for _, q in pool if q["name"] == primary)
    sig = {"coordination": 0.2, "angle": 0.1, "torsion": 0.1}.get(pq["type"], 0.03)
    pace = max(1, round(1.0 / dt))
    lim = M.min_image_limit(c["gro"])[0]
    text = M.plumed_cvs(c2)
    if pq["type"] == "distance":
        text += f"cp_wall: UPPER_WALLS ARG={primary} AT={round(lim - 0.2, 3)} KAPPA=2000\n"
    elif pq["max"] is not None:
        text += f"cp_wall: UPPER_WALLS ARG={primary} AT={pq['max']} KAPPA=2000\n"
        if pq["min"] is not None and not pq["periodic"]:
            text += f"cp_wall_lo: LOWER_WALLS ARG={primary} AT={pq['min']} KAPPA=2000\n"
    names = ",".join(q["name"] for _, q in pool)
    text += (f"cp_metad: METAD ARG={primary} HEIGHT=1.5 SIGMA={sig} PACE={pace} BIASFACTOR=15 TEMP={T} FILE=HILLS\n"
             f"PRINT ARG={names},cp_metad.bias STRIDE={pace} FILE=COLVAR\n")
    (d / "plumed.dat").write_text(text)
    for f in ("COLVAR", "HILLS"):
        (d / f).unlink(missing_ok=True)
    print(f"exploring: {ns:g} ns of MD, with a bias on '{primary}' only ...", flush=True)
    M.mdrun(c, "explore", "plumed.dat", d)
    return read_colvar(d / "COLVAR")


# ----------------------------------------------------------------------------- statistics
def tau_int(x, dt):
    """integrated autocorrelation time in ps (FFT, window stops at 5 tau)"""
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    if n < 20 or x.std() == 0:
        return 0.0
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac /= ac[0]
    tau = 0.5
    for k in range(1, n // 2):
        tau += ac[k]
        if k >= 5 * tau:
            break
    return float(max(tau, 0.5) * dt)


def conditional_residual(x, p, nb=25):
    """x minus its average at the same value of p (equal-count bins of p)"""
    edges = np.quantile(p, np.linspace(0, 1, nb + 1))
    ib = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, nb - 1)
    m = np.array([x[ib == k].mean() if (ib == k).any() else 0.0 for k in range(nb)])
    return x - m[ib]


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def profile_barrier(x, periodic=False, nbin=30, kmin=0.1):
    """largest barrier (kT) of the histogram free energy of x, between two basins that each hold >= 10 % of the frames"""
    lo, hi = (-math.pi, math.pi) if periodic else (np.percentile(x, 0.5), np.percentile(x, 99.5))
    if hi <= lo:
        return 0.0
    p = np.histogram(np.clip(x, lo, hi), nbin, (lo, hi))[0].astype(float)
    k = np.array([0.1, 0.25, 0.3, 0.25, 0.1])
    ext = np.r_[p[-2:], p, p[:2]] if periodic else np.r_[p[:1].repeat(2), p, p[-1:].repeat(2)]
    p = np.convolve(ext, k, "valid")
    p = p / p.sum()
    F = -np.log(np.maximum(p, 1e-4))
    if periodic:                                   # start at the highest point so that the profile has two ends
        j = int(np.argmax(F))
        F, p = np.roll(F, -j), np.roll(p, -j)
    best, cum = 0.0, np.cumsum(p)
    for i in range(1, nbin - 1):
        if cum[i - 1] < kmin or 1 - cum[i] < kmin:
            continue
        best = max(best, F[i] - max(F[:i].min(), F[i + 1:].min()))
    return float(best)


def conditional_barrier(x, p, periodic=False, nb=8, min_frames=150):
    """barrier of x at fixed p: found in each of nb equal-count bins of p; the second largest is used"""
    edges = np.quantile(p, np.linspace(0, 1, nb + 1))
    ib = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, nb - 1)
    v = sorted((profile_barrier(x[ib == k], periodic) for k in range(nb) if (ib == k).sum() >= min_frames),
               reverse=True)
    return float(v[1] if len(v) > 1 else (v[0] if v else 0.0))


def tica(Z, lag):
    """slowest linear combinations of the standardised candidates; returns timescales (steps) and loadings"""
    A, B = Z[:-lag], Z[lag:]
    C0 = 0.5 * (A.T @ A + B.T @ B) / len(A)
    Ct = 0.5 * (A.T @ B + B.T @ A) / len(A)
    w, V = np.linalg.eigh(C0)
    keep = w > 1e-6 * w.max()
    W = V[:, keep] / np.sqrt(w[keep])
    lam, U = np.linalg.eigh(W.T @ Ct @ W)
    o = np.argsort(lam)[::-1]
    lam, U = lam[o], W @ U[:, o]
    ts = np.where((lam > 0) & (lam < 1), -lag / np.log(np.clip(lam, 1e-12, 1 - 1e-12)), np.nan)
    return ts, U


def analyse(names, X, t, primary, min_tau, min_barrier, biased, lag_ps, periodic):
    n, m = X.shape
    dt = float(np.median(np.diff(t)))
    ip = names.index(primary)
    Z = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    rows = []
    for i, nm in enumerate(names):
        r = {"name": nm, "tau_ps": tau_int(X[:, i], dt)}
        if i == ip:
            r.update({"explained": 1.0, "tau_resid_ps": float("nan"), "spearman": 1.0, "barrier_kT": float("nan")})
        else:
            res = conditional_residual(X[:, i], X[:, ip])
            r["explained"] = float(max(0.0, 1 - res.var() / X[:, i].var())) if X[:, i].var() > 0 else 1.0
            r["tau_resid_ps"] = tau_int(res, dt)
            r["spearman"] = spearman(X[:, i], X[:, ip])
            r["barrier_kT"] = conditional_barrier(X[:, i], X[:, ip], periodic.get(nm, False))
        rows.append(r)
    tic = None
    if not biased:
        lag = max(1, int(round(lag_ps / dt)))
        if n > 20 * lag and m >= 2:
            ts, U = tica(Z, lag)
            part = np.zeros(m)
            for k in range(min(2, len(ts))):
                if np.isfinite(ts[k]):
                    part += (np.abs(U[:, k]) / np.abs(U[:, k]).sum()) * ts[k]
            part = part / part.sum() if part.sum() > 0 else part
            for i, r in enumerate(rows):
                r["tica"] = float(part[i])
            tic = (ts[:3] * dt).tolist()
    for r in rows:
        r["ok2"] = bool(r["name"] != primary and r["explained"] <= 0.9 and abs(r["spearman"]) < 0.9
                        and r["tau_resid_ps"] >= min_tau and r["barrier_kT"] >= min_barrier)
    return rows, tic, dt


# ----------------------------------------------------------------------------- outputs
def make_yaml(c, pool, chosen, X, names, out_yaml, workdir):
    base = yaml.safe_load(Path(c["_file"]).read_text())
    cvs = []
    for nm in chosen:
        raw = dict(next(r for r, q in pool if q["name"] == nm))
        q = next(q for _, q in pool if q["name"] == nm)
        v = X[:, names.index(nm)]
        span = float(v.max() - v.min())
        if q["type"] in ("x", "y", "z", "plumed") and (raw.get("min") is None or raw.get("max") is None):
            raw["min"], raw["max"] = round(float(v.min() - 0.3 * span), 3), round(float(v.max() + 0.3 * span), 3)
        if q["type"] in ("gyration", "coordination") and raw.get("max") is None:
            raw["max"] = round(float(v.max() + 0.3 * span), 3)
        if q["type"] == "plumed" and "unit" not in raw:
            raw["unit"] = q["unit"]
        cvs.append(raw)
    base["cv"] = cvs
    base["workdir"] = workdir
    for k in ("group1", "group2"):
        if base.get(k) is None and c.get(k):
            base[k] = c[k]
    for k in ("gro", "top", "ndx", "mdp", "compare_pmf"):
        if base.get(k):
            base[k] = c[k]
    out_yaml.write_text("# made by cvpick.py. Start with:  python3 metadgen.py run -c " + out_yaml.name + "\n" +
                        yaml.safe_dump(base, sort_keys=False, width=120))


def plots(out, names, X, t, rows, primary, second):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    cand = [r for r in rows if r["name"] != primary]
    ax.barh([r["name"] for r in cand], [r["barrier_kT"] for r in cand],
            color=["#2a7" if r["name"] == second else "#89a" for r in cand])
    ax.set_xlabel(f"free-energy barrier of the candidate at fixed {primary} (kT)")
    ax.set_title("which candidate has a barrier of its own?")
    fig.tight_layout()
    fig.savefig(out / "cv_ranking.png", dpi=150)
    plt.close(fig)
    if second:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        sc = ax.scatter(X[:, names.index(primary)], X[:, names.index(second)], c=t / 1000, s=4, cmap="viridis")
        ax.set_xlabel(primary)
        ax.set_ylabel(second)
        fig.colorbar(sc, label="time (ns)")
        fig.tight_layout()
        fig.savefig(out / "cv_plane.png", dpi=150)
        plt.close(fig)


def cmd_pick(a):
    c = M.load(a.config)
    c["_raw_cv"] = yaml.safe_load(Path(a.config).read_text()).get("cv")
    M.apply_overrides(c, a)
    groups = M.read_ndx(c["ndx"])
    pool = build_pool(c, groups, a.candidates)
    pnames = [q["name"] for _, q in pool]
    primary = a.primary or pnames[0]
    if primary not in pnames:
        raise M.Err(f"--primary {primary} is not a candidate. Candidates: {', '.join(pnames)}")
    out = Path(a.out or M.wd(c, "cvpick"))
    out.mkdir(parents=True, exist_ok=True)

    if a.colvar:
        names, D = read_colvar(a.colvar)
        mode = "your COLVAR file"
        biased = a.biased or any(n.endswith(".bias") for n in names)
    elif a.traj:
        plumed = shutil.which("plumed")
        if not plumed:
            raise M.Err("'plumed' (the program) was not found, but --traj needs 'plumed driver'")
        names, D = run_driver(c, pool, a.traj, out, a.frame_ps, plumed)
        mode = "your trajectory"
        biased = a.biased
    else:
        names, D = explore(c, pool, primary, a.explore_ns, out)
        mode = f"a {a.explore_ns:g} ns exploring run with a bias on {primary}"
        biased = True
    t = D[:, 0]
    keep = [n for n in pnames if n in names]
    lost = [n for n in pnames if n not in names]
    if primary not in keep:
        raise M.Err(f"the data have no column '{primary}'")
    X = D[:, [names.index(n) for n in keep]]
    ok = np.isfinite(X).all(1)
    X, t = X[ok], t[ok]
    n0 = int(0.1 * len(t))
    X, t = X[n0:], t[n0:]
    if len(t) < 500:
        raise M.Err(f"only {len(t)} frames. At least 500 are needed for the statistics. Use a longer run or a "
                    "smaller stride.")
    periodic = {q["name"]: bool(q["periodic"]) for _, q in pool}
    rows, tica_ts, dt = analyse(keep, X, t, primary, a.min_tau, a.min_barrier, biased, a.lag_ps, periodic)
    best = sorted([r for r in rows if r["ok2"]], key=lambda r: -r["barrier_kT"])
    second = best[0]["name"] if best else None
    if a.second == "none":
        second = None
    elif a.second == "force" and second is None:
        cand = sorted([r for r in rows if r["name"] != primary], key=lambda r: -r["barrier_kT"])
        second = cand[0]["name"] if cand else None
    elif a.second not in ("auto", "none", "force"):
        if a.second not in keep:
            raise M.Err(f"--second {a.second} is not a candidate. Candidates: {', '.join(keep)}")
        second = a.second
    chosen = [primary] + ([second] if second else [])

    # files
    cols = ["tau_ps", "explained", "tau_resid_ps", "barrier_kT", "spearman"] + (["tica"] if "tica" in rows[0] else [])
    with open(out / "cv_ranking.dat", "w") as f:
        f.write("# candidate  tau_ps(own relaxation)  explained_by_primary(0-1)  tau_resid_ps(at fixed primary)  "
                "barrier_kT(at fixed primary)  spearman_with_primary" + ("  tica_share" if "tica" in rows[0] else "") + "  chosen\n")
        for r in sorted(rows, key=lambda r: -(r["tau_resid_ps"] if np.isfinite(r["tau_resid_ps"]) else 1e9)):
            f.write(f"{r['name']:12s}" + "".join(f" {r[k]:12.4g}" for k in cols) +
                    f" {int(r['name'] in chosen)}\n")
    np.savetxt(out / "cv_candidates_time.dat", np.c_[t, X], fmt="%.6g", header="time_ps " + " ".join(keep))
    L = [f"CV choice   ({mode}; {len(t)} frames, {dt:g} ps apart; {len(keep)} candidates)", ""]
    L.append(f"Main CV: {primary}. All other candidates are judged by what they do when {primary} is held fixed.")
    L.append("")
    L.append(f"{'candidate':12s} {'own time':>9s} {'info beyond '+primary:>12s} {'slow at fixed '+primary:>16s} "
             f"{'barrier at fixed '+primary:>20s}  verdict")
    order = sorted(rows, key=lambda r: -(r["barrier_kT"] if np.isfinite(r["barrier_kT"]) else 1e9))
    for r in order:
        if r["name"] == primary:
            v = "main CV"
        elif r["name"] == second:
            v = "CHOSEN as second CV"
        elif r["explained"] > 0.9 or abs(r["spearman"]) >= 0.9:
            v = f"copy of {primary} (explained {100 * r['explained']:.0f} %): no new information"
        elif r["tau_resid_ps"] < a.min_tau and r["barrier_kT"] < a.min_barrier:
            v = "fast and without barrier: not needed"
        elif r["barrier_kT"] < a.min_barrier:
            v = "slow, but no barrier at fixed main CV (diffusion, e.g. orientation): not needed"
        elif r["tau_resid_ps"] < a.min_tau:
            v = "has a barrier, but crosses it fast: not needed"
        else:
            v = "slow with a barrier, but another candidate is stronger"
        tr = "" if r["name"] == primary else f"{r['tau_resid_ps']:.1f} ps"
        ex = "" if r["name"] == primary else f"{100 * (1 - r['explained']):.0f} %"
        br = "" if r["name"] == primary else f"{r['barrier_kT']:.1f} kT"
        L.append(f"{r['name']:12s} {r['tau_ps']:7.1f} ps {ex:>12s} {tr:>16s} {br:>20s}  {v}")
    L.append("")
    if second:
        s = next(r for r in rows if r["name"] == second)
        L.append(f"RESULT: use two CVs: {primary} and {second}.")
        L.append(f"  Reason: with {primary} held fixed, {second} has a free-energy barrier of {s['barrier_kT']:.1f} kT "
                 f"(limit {a.min_barrier:g}), needs {s['tau_resid_ps']:.0f} ps to relax (limit {a.min_tau:g}) and "
                 f"{100 * (1 - s['explained']):.0f} % of its variation is not set by {primary}.")
        L.append("  A one-CV run would show hysteresis (the curve depends on the direction of travel). "
                 "The 2D map (metadgen) needs about 5-10 times more simulation time.")
    else:
        L.append(f"RESULT: {primary} alone is enough on this evidence: no candidate has a barrier of its own that is slow to cross.")
        if a.second != "none":
            L.append(f"  (limits used: relaxation {a.min_tau:g} ps, barrier {a.min_barrier:g} kT; change with "
                     "--min-tau and --min-barrier, or force one with --second NAME.)")
    if tica_ts:
        L.append("")
        L.append("TICA (slowest linear combinations of all candidates): time scales " +
                 ", ".join(f"{x:.0f} ps" for x in tica_ts if np.isfinite(x)) +
                 ". Column 'tica' in cv_ranking.dat = share of the two slowest modes carried by each candidate.")
    notes = []
    if biased:
        notes.append("the data come from a biased run: the numbers 'own time' are distorted by the bias and are not "
                     "used for the choice. Only the behaviour at fixed main CV is used, which the bias does not change.")
    if lost:
        notes.append(f"not in the data (skipped): {', '.join(lost)}")
    if second is None and len(t) * dt < 20 * a.min_tau:
        notes.append(f"the data cover only {len(t) * dt / 1000:.1f} ns: a variable relaxing slower than "
                     f"{len(t) * dt / 20:.0f} ps cannot be seen. Run longer (--explore-ns) before you trust 'one CV is enough'.")
    notes.append("this tells you which variables are slow in the explored states. It does not prove that the chosen CVs "
                 "are complete; the check is in metadgen: round trips, and the convergence of the PMF.")
    L += ["", "NOTES"] + [f"  - {x}" for x in notes]
    (out / "cvpick.txt").write_text("\n".join(L) + "\n")
    plots(out, keep, X, t, rows, primary, second)
    outy = out / "metad_auto.yaml"
    make_yaml(c, pool, chosen, X, keep, outy, "metad_auto")
    print("\n".join(L))
    print(f"\nwrote in {out}: cvpick.txt, cv_ranking.dat, cv_candidates_time.dat, cv_ranking.png"
          + (", cv_plane.png" if second else "") + ", metad_auto.yaml")
    if a.run:
        print("\nstarting metadgen with the chosen CVs ...")
        return M.main(["run", "-c", str(outy)] + M.passthrough(a))
    print(f"next: python3 metadgen.py run -c {outy}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="choose CVs for metadgen from data", prog="cvpick.py")
    ap.add_argument("--version", action="version", version=__version__)
    ap.add_argument("-c", "--config", required=True, help="your metadgen config (metad.yaml)")
    ap.add_argument("--candidates", help="yaml file with more candidates (a list like 'cv:' in metad.yaml)")
    ap.add_argument("--primary", help="main CV (a candidate name). Default: the first CV in your yaml, or 'd'")
    ap.add_argument("--colvar", help="PLUMED COLVAR file with a column for each candidate")
    ap.add_argument("--traj", help="trajectory (.xtc or .trr) to compute the candidates from")
    ap.add_argument("--frame-ps", type=float, help="time between trajectory frames, ps (default: read from the file)")
    ap.add_argument("--biased", action="store_true", help="the --colvar/--traj data come from a biased run")
    ap.add_argument("--explore-ns", type=float, default=5.0, help="length of the exploring run (default 5)")
    ap.add_argument("--second", default="auto", help="auto | none | force | a candidate name")
    ap.add_argument("--min-tau", type=float, default=20.0,
                    help="ps; a hidden barrier must take longer than this to cross at fixed main CV (default 20)")
    ap.add_argument("--min-barrier", type=float, default=2.5,
                    help="kT; a candidate needs a barrier this high at fixed main CV (default 2.5)")
    ap.add_argument("--lag-ps", type=float, default=10.0, help="lag time of TICA, ps")
    ap.add_argument("--out", help="folder for the results (default: <workdir>/cvpick)")
    ap.add_argument("--run", action="store_true", help="start metadgen with the chosen CVs afterwards")
    M.add_overrides(ap)
    a = ap.parse_args(argv)
    try:
        return cmd_pick(a)
    except M.Err as e:
        print("ERROR:", e, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
