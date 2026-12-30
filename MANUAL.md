# metadgen 0.3: command manual

Three programs, keep them in the same folder: `metadgen.py` (main), `funnelgen.py` (ligand in a pocket), `cvpick.py` (choose CVs).
Replace `gmx_2025` by your GROMACS command. Every command has `-h` for help.

## 0. First time only
    conda env create -f environment.yml && conda activate metadgen     # or: pip install -r requirements.txt
    python3 metadgen.py --version                                      # 0.3.0
If GROMACS complains about libstdc++ (CXXABI), put this in `metad.yaml` under `run:`
    env: {LD_PRELOAD: /path/to/conda/envs/NAME/lib/libstdc++.so.6}

## 1. Normal workflow (one CV or two CVs)
    python3 metadgen.py init --gro npt.gro --top topol.top --ndx umbrella_index.ndx --mdp smd.mdp -1 MICELLE_REST -2 PULLED --gmx gmx_2025
    python3 metadgen.py check  --gmx gmx_2025 --workdir metad_new      # 1 minute: files, GROMACS, PLUMED, GPU
    python3 metadgen.py run    --gmx gmx_2025 --workdir metad_new      # everything; repeat the same command to continue
    python3 metadgen.py status  --workdir metad_new                    # progress
    python3 metadgen.py analyze --workdir metad_new                    # results from what exists now
    python3 metadgen.py slurm --submit --jobs 3 --gmx gmx_2025 --workdir metad_new   # cluster

| command | what it does |
|---|---|
| `init` | writes `metad.yaml`. Options: `--gro --top --ndx` (needed), `--mdp`, `--gmx`, `-1 GROUP1`, `-2 GROUP2`, `-c FILE` (name of the settings file), `--force` (overwrite) |
| `check` | tests files, GROMACS, PLUMED (start test) and picks the fastest GPU options. Run it first. |
| `probe` | only the short normal MD that sets the hill width (`run` does it by itself) |
| `run` | probe, then metadynamics, then analysis; adds `extend_ns` until converged or `max_ns`. A stopped run continues. |
| `analyze` | writes the results now (works during a run) |
| `status` | time done, CVs, convergence |
| `slurm` | writes a job script; `--submit` sends it; `--jobs N` chains N jobs, each continues the last |

### Options on every command except `init`
| option | meaning |
|---|---|
| `-c FILE` | settings file (default `metad.yaml`) |
| `--gmx CMD` | `gmx_2025`, `gmx_mpi` or full path |
| `--plumed-kernel PATH` | path to `libplumedKernel.so` |
| `--workdir DIR` | folder for the results |
| `--gpu auto\|on\|off`, `--gpu-id 0` | GPU use and which GPU |
| `--ntomp N` | CPU threads |
| `--mdrun-extra "-pin on"` | extra mdrun options |

Use a NEW `--workdir` when you change the CV, mdp, hill settings or GPU settings.

## 2. Choose the CVs in `metad.yaml`
One CV = curve, two CVs = 2D map.

    cv:
      - {name: d,  type: distance, group1: A, group2: B}                 # centres of mass; min 0, max chosen automatically
      - {name: rg, type: gyration, group: PULLED, max: 1.2}               # radius of gyration (nm)
      - {name: z,  type: z, group1: A, group2: B, min: -3, max: 3}        # x|y|z part of the vector
      - {name: cn, type: coordination, group1: A, group2: B, r0: 0.6, max: 20}
      - {name: ang, type: angle,   atoms: [1, 2, 3]}                       # atom numbers as in the .gro
      - {name: phi, type: torsion, atoms: [5, 7, 9, 15]}                   # periodic, no walls
      - name: mycv                                                         # any PLUMED expression
        type: plumed
        unit: nm
        lines: ["mycv: DISTANCE ATOMS=10,250"]
        min: 0.2
        max: 2.0

Choosing `min`/`max`: lower wall just below the lowest state you study; upper wall where the CV is clearly "far", plus about
0.5 nm, below half the box. `check`/`probe` print what the CV did. Speed, time and convergence settings are in `metad.yaml`
(comments inside the file).

## 3. Funnel: ligand in a pocket
    python3 funnelgen.py setup --gro eq.gro --ndx index.ndx --receptor Protein --ligand LIG --base metad.yaml --out funnel
    #   look at funnel/funnel_shape.pdb with your structure in VMD/PyMOL
    python3 metadgen.py check --gmx gmx_2025 -c funnel/metad_funnel.yaml
    python3 metadgen.py run   --gmx gmx_2025 -c funnel/metad_funnel.yaml
    python3 funnelgen.py correct --pmf funnel/metad_funnel/03_analysis/pmf.dat --funnel funnel/funnel.json

`setup` options: `--gro --ndx --receptor --ligand` (needed); `--base FILE` (copy your settings) or `--top --mdp`; `--out DIR`;
`--pocket-group NAME`, `--gate-group NAME` (choose the axis yourself); `--ligand-atoms NAME`;
`--rcyl 0.2` (cylinder radius, nm), `--angle 30` (cone half-angle), `--zmin --zcc --zmax` (nm), `--bulk-length 2.0`,
`--kappa 10000`, `--pocket-cutoff 0.5`, `--probe-radius 0.3`, `--cv2 rho` (2D: also distance from the axis), `--no-driver`.
`correct` options: `--pmf --funnel` (needed), `--temperature 300`, `--site-max Z`, `--unbound-from Z`, `--out FILE`.
Outputs of `correct`: `funnel_dg.txt`, `funnel_dg_scan.dat`, `funnel_pmf_corrected.dat`, `funnel_pmf.png`.
The ligand's rho must stay below `rcyl` in the bound state (`funnel_dg.txt` warns if not): then repeat with a larger `--rcyl`.

## 4. Choose the CVs automatically
    python3 cvpick.py -c metad.yaml --explore-ns 5 --gmx gmx_2025          # makes a short exploring run
    python3 cvpick.py -c metad.yaml --colvar my.COLVAR                     # your own data (columns = candidate names)
    python3 cvpick.py -c metad.yaml --traj md.xtc --frame-ps 10            # trajectory, needs `plumed driver`
    python3 metadgen.py run -c <workdir>/cvpick/metad_auto.yaml --gmx gmx_2025

Options: `--candidates FILE` (more candidates, written like the `cv:` list), `--primary NAME` (main CV),
`--second auto|none|force|NAME`, `--min-tau 20` (ps), `--min-barrier 2.5` (kT), `--lag-ps 10`, `--biased`,
`--out DIR`, `--run` (start metadgen afterwards), and the same `--gmx --gpu --workdir ...` options as above.
Outputs: `cvpick.txt` (decision in words), `cv_ranking.dat/png`, `cv_plane.png`, `cv_candidates_time.dat`, `metad_auto.yaml`.

## 5. Results (`<workdir>/03_analysis`)
`result.txt` (summary and VERDICT), `result.json`; 1D: `pmf.dat/png`, `pmf_time.dat/png`, `cv_time.dat/png`,
`hill_height.dat/png`, `metad_report.png`; 2D: `fes2d.dat/png`, `fes2d_time`, `fes_<cv>.dat/png`, `cv_plane.png`.

## 6. Common problems
| message / symptom | do this |
|---|---|
| `-plumed` option missing | GROMACS older than 2025 or without PLUMED: use `--gmx` for the right one |
| CXXABI / GLIBCXX | `run: env: LD_PRELOAD: .../libstdc++.so.6` |
| group not found | name must match the `.ndx` exactly, no spaces (`check` lists them) |
| "outside the grid" / crash | restart with the same command; the new version uses a wide grid |
| mdp/GPU change has no effect | new `--workdir` (settings are saved in `params.json`) |
| not converged at max time | raise `time.max_ns`, run again; check `round trips` in `result.txt` |
| slow run | see `speed:` in `result.txt` and the GPU line printed by `check` |

## 7. Tests
    pytest tests/        # about 12 minutes, needs gmx + plumed
