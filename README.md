# metadgen 0.3: automatic metadynamics with GROMACS + PLUMED

Free energy along one variable (a curve) or two variables (a 2D map), with GPU support and automatic
convergence checks.

## You need
- Equilibrated `.gro`, `topol.top` (with your force-field files), and an index file with your groups
- Better results: your own NPT/production `.mdp` (the tool copies its cutoffs, thermostat, etc.)
- GROMACS 2025+ (or an older version patched with PLUMED), PLUMED, and Python 3.9+ with numpy, pyyaml, matplotlib

## Install
Everything in one go (GROMACS + PLUMED + Python packages, made with the same compiler):

    conda env create -f environment.yml
    conda activate metad

Only the Python packages (you already have GROMACS and PLUMED):

    pip install -r requirements.txt

### Cluster GROMACS + conda PLUMED
If `check` shows a `CXXABI` error, make GROMACS use conda's newer C++ library in `metad.yaml`:

    run:
      plumed_kernel: /path/to/conda/envs/NAME/lib/libplumedKernel.so
      env:
        LD_PRELOAD: /path/to/conda/envs/NAME/lib/libstdc++.so.6

## Use
    python metadgen.py init --gro eq.gro --top topol.top --ndx index.ndx --mdp npt.mdp -1 GroupA -2 GroupB
    python metadgen.py check --gmx gmx_2025   # a minute: files, GROMACS, PLUMED and GPU
    python metadgen.py run   --gmx gmx_2025   # everything; run the same command again to continue
    python metadgen.py status
    python metadgen.py analyze                # look at the result while it is still running
    python metadgen.py slurm --submit --jobs 3 --gmx gmx_2025

### Options on every command (except `init`; they win over `metad.yaml`)
| option | meaning |
|---|---|
| `--gmx NAME` | GROMACS command: `gmx_2025`, `gmx_mpi`, or a full path |
| `--plumed-kernel PATH` | `libplumedKernel.so` |
| `--workdir DIR` | folder for all results |
| `--gpu auto/on/off` | GPU use (default auto) |
| `--gpu-id 0` | which GPU |
| `--ntomp N` | CPU threads |
| `--mdrun-extra "..."` | anything else for mdrun, e.g. `"-pin on"` |
| `-c FILE` | settings file (default `metad.yaml`) |

`init --gmx NAME` writes the name into the settings file.

## Speed (GPU)
`check` tests which GPU options your GROMACS accepts for your system, from fastest to slowest:
`-nb gpu -pme gpu -bonded gpu -update gpu`, then without `-update gpu`, and so on. The first one that works is
used for every run and saved in `gpu_flags.json`. If no GPU can be used the run goes on the CPU, and `check`
says why.

The biggest gain is `-update gpu`. GROMACS cannot do that with the **Nose-Hoover** thermostat, so the tool
replaces Nose-Hoover by V-rescale (same temperature distribution; it says so). Keep yours with
`run.gpu_thermostat: keep`. Settings stay fixed after the probe: if you change the mdp or GPU settings later,
use a new `workdir` (the tool warns if it sees that).

PLUMED needs the atom positions on the CPU every step, so expect a part of the time to go to copying. Check
`speed:` in the output and the "WARNINGS" part of `result.txt`.

## Collective variables (CVs)
The free energy is shown against one or two CVs. One CV:

    cv:
      type: distance      # distance between the centres of mass of group1 and group2

Two CVs (a 2D map), one after the other in a list:

    cv:
      - name: d
        type: distance
      - name: rg
        type: gyration
        group: PULLED
        min: 0.2          # walls: the system is kept inside this range
        max: 1.2

| type | what it is | needs |
|---|---|---|
| `distance` | 3D distance between centres of mass of `group1` and `group2` | nothing (upper wall is automatic) |
| `x`, `y`, `z` | one part of the vector from group1 to group2 (signed) | `min`, `max` |
| `gyration` | radius of gyration of `group` (use one molecule) | `max` |
| `coordination` | number of contacts between `group1` and `group2` | `r0` (nm), `max` |
| `angle` | angle of 3 atoms (rad) | `atoms: [1, 2, 3]` |
| `torsion` | dihedral of 4 atoms (rad, periodic) | `atoms: [1, 2, 3, 4]` |
| `plumed` | **anything PLUMED can compute** | `name`, `lines`, `min`, `max` |

`group1`/`group2` default to the groups at the top of the file; every CV can name its own. `min`/`max` can be
written as `pi`, `-pi`, `pi/2`. If a CV needs `max` and you have none, run `probe` first: the tool prints the
range seen in the probe and asks for a value.

Your own variable (any PLUMED action; the label must be the `name`):

    cv:
      - name: d
        type: distance
      - name: mycv
        type: plumed
        unit: nm
        lines:
          - "a: CENTER ATOMS=1-20"
          - "b: CENTER ATOMS=300-310"
          - "mycv: DISTANCE ATOMS=a,b"      # replace by what you need; must give ONE number
        min: 0.0
        max: 3.0

Hill width (`sigma`) is chosen from the probe run for every CV. Set `sigma:` inside a CV to choose it yourself;
for `plumed` CVs without unit `nm` check the value. Two CVs need much more sampling than one: expect 5-10 times
longer runs, and look at `fes2d_time.png` (the maps must stop changing).

## What `run` does
1. Probe: a short normal MD. Half of each CV's natural fluctuation becomes its hill width.
2. Metadynamics: `first_ns` long.
3. Analysis. If not converged, it adds `extend_ns` and repeats, up to `max_ns`.

## Results (`metad_run/03_analysis`)
Every plot has its data file with the same name (columns are described in the first lines of each `.dat`).

One CV:

| files | content |
|---|---|
| `pmf.dat`, `pmf.png` | free-energy curve, error, sum-of-hills check, volume-corrected curve |
| `pmf_time.dat`, `.png` | curve after 20, 40, 60, 80, 100 % of the run (should overlap) |
| `cv_time.dat`, `.png` | the CV and the bias against time |
| `hill_height.dat`, `.png` | height of every hill against time |
| `metad_report.png` | the four plots on one page |

Two CVs:

| files | content |
|---|---|
| `fes2d.dat`, `fes2d.png` | the map (`fes2d.dat` works with gnuplot `splot`) |
| `fes2d_time.dat`, `.png` | the map after 20 ... 100 % of the run |
| `fes_NAME.dat`, `.png` | the map summed onto one CV (one per CV) |
| `cv_time.dat`, `cv_time_NAME.png`, `cv_plane.png` | path of the system |
| `hill_height.dat`, `.png`, `metad_report.png` | as above |

Always: `result.txt` (summary of the whole simulation: system, CVs, settings, speed, result, convergence,
warnings) and `result.json` (the same numbers for programs).

"Converged" = enough round trips near<->far, the free energy changed by at most 1 kJ/mol between 60 %, 80 % and
100 % of the run, and two ways of computing it agree. It cannot detect a slow motion that your CVs do not
describe.

## Good to know
- 1 CV: zero is the far end of the range for a distance, the lowest region otherwise (`analysis.zero`: auto/far/min). 2D: the lowest region.
- The volume-corrected column adds 2kT ln(r) (3D distance only).
- `result.txt` warns about jumps of a CV between two frames: a 3D distance should never do that. A possible cause is a
  group that was not made whole across the box edge in that frame (not confirmed in every case). For a distance the hill
  grid is wide enough that one such frame does not stop the run.
- For an interface or membrane use `type: z` with `min` and `max`. The built-in settings then use NVT.
- To compare with usgen: `compare_pmf: us_run/03_analysis/pmf.csv` (1 CV)
- Changing CV, sigma, height, biasfactor, mdp or GPU after the probe? Use a new `workdir`.
- Groups may contain many molecules and cross the box edges (e.g. a micelle). The probe step checks the distance independently.
- `plumed_extra:` (list of PLUMED lines) is added to every run, for restraints such as the funnel wall (see below).

## Funnel metadynamics (`funnelgen.py`): a ligand in a pocket

When a ligand leaves a protein pocket it wanders all over the solvent, and the simulation wastes time there.
A funnel keeps it in a cone around the way out, so metadynamics only explores that path. The tool finds the funnel
from your structure, writes the PLUMED lines and a ready `metad_funnel.yaml`, and later turns the free-energy curve
into a standard binding free energy.

    python3 funnelgen.py setup --gro eq.gro --ndx index.ndx --receptor Protein --ligand LIG --base metad.yaml
    python3 metadgen.py run -c funnel/metad_funnel.yaml --gmx gmx_2025
    python3 funnelgen.py correct --pmf funnel/metad_funnel/03_analysis/pmf.dat --funnel funnel/funnel.json

What `setup` does: (1) pocket atoms = protein heavy atoms within 0.5 nm of the ligand; (2) it sends 800 rays out of the
ligand and takes the way out that crosses the least protein (widest channel when several are free);
(3) gate atoms = protein atoms around the place where that path leaves the protein. The axis runs from the centre of
the pocket atoms to the centre of the gate atoms; both are made of atoms, so the funnel moves and turns with the
protein. (4) It writes the CV `fz` (position along the axis, nm), `rho` (distance from the axis) and a wall that
keeps the ligand inside: a cylinder of radius `rcyl` up to `zcc`, then a cone of half-angle `angle`. Metadynamics runs on
`fz` (add `--cv2 rho` to also use `rho`, a 2D map). It tests the PLUMED lines on your structure with `plumed driver`.

Look at `funnel/funnel_shape.pdb` together with your structure (VMD or PyMOL): the ligand must sit at the narrow end,
and the cone must open into the solvent. Set things yourself when the automatic choice is wrong:
`--pocket-group NAME`, `--gate-group NAME` (index groups), `--rcyl`, `--angle`, `--zmin/--zcc/--zmax`, `--kappa`.

`correct` gives the standard binding free energy (1 mol/L):

    dG0 = - kT ln( C0 * A_cyl * integral_bound exp( -(W(z) - W_ref) / kT ) dz )

W(z) is the curve from metadgen, A_cyl the cross-section of the cylinder (including the soft wall), and W_ref the
curve in the unbound part after it is corrected for the growing cross-section of the cone (it must be flat there).
It also prints dG0 from the sum-of-hills estimator and from 40/60/80 % of the run, a scan of the end of the bound
region, and checks that the bound ligand stays inside the cylinder (`FUNNEL_COLVAR`). Files: `funnel_dg.txt`,
`funnel_dg_scan.dat`, `funnel_pmf_corrected.dat`, `funnel_pmf.png`.

Limits: the funnel gives the binding free energy of the pose(s) inside the cylinder; other poses outside it are not
counted. The box must be big enough for a 2 nm long cone without touching the periodic image. Water in the pocket and
slow protein motions are not CVs here: check the round trips and the convergence in `result.txt`.
For a micelle and a surfactant, the distance from the micelle (the metadgen default) is the natural CV; a funnel
there is untested.

## Choosing CVs automatically (`cvpick.py`)

    python3 cvpick.py -c metad.yaml --explore-ns 5          # makes a short run itself
    python3 cvpick.py -c metad.yaml --colvar my.COLVAR      # or uses data you already have
    python3 cvpick.py -c metad.yaml --traj md.xtc           # or a trajectory (needs `plumed driver`)
    python3 metadgen.py run -c <workdir>/cvpick/metad_auto.yaml      # or add --run to cvpick

It tests many candidates (your `cv:` list, the standard ones: distance, x/y/z of the vector, radius of gyration of
group2, coordination numbers, and any in `--candidates FILE`, written like the `cv:` list). Your first CV (or `--primary`)
is the main CV. For every other candidate it holds the main CV fixed and asks:

1. Is it only a copy of the main CV? (most of its variation is explained by the main CV: no new information)
2. At fixed main CV, does it have a free-energy barrier of its own (histogram of the candidate in each slice of the main
   CV, default at least 2.5 kT) and is it slow to cross it (relaxation time of the leftover, default at least 20 ps)?
   Then it is a hidden barrier and becomes the second CV. A variable that is only slow, such as the orientation
   of a molecule, has no barrier and is not chosen.

With unbiased data (`--colvar`/`--traj`) it also does TICA (the slowest combinations of the candidates). The result:
`cvpick.txt` (table and decision in words), `cv_ranking.dat`, `cv_ranking.png`, `cv_plane.png`,
`cv_candidates_time.dat` and `metad_auto.yaml` (min/max of CVs that need them are taken from the data).

The exploring run (`--explore-ns`, default 5) is normal MD with a bias on the main CV only. The bias does not change how
the other candidates behave at fixed main CV, so the table is valid; the 'own time' column is not (it is distorted).
If nothing hidden is found, run longer before trusting "one CV is enough": a barrier that is never crossed in the
data cannot be seen. This is a screening tool, not a proof that the CVs are complete; the real check is still the
round trips and the PMF convergence in metadgen.

## Examples
`examples/micelle_1d.yaml` and `examples/micelle_2d.yaml` (distance + radius of gyration) show complete settings files.

## Tests
    pytest tests/      # about 12 minutes; includes systems whose exact 1D curve, 2D map and funnel binding free energy are known
