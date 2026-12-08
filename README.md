# Precision-aware quantum optimisation for EV fleet dispatch and charging

Reproduction code for the local-pool precision sweep, the 100-variable fleet comparison, the coherent Ising machine (CIM) and CPU analyses, and all five manuscript figures.

| Path | Manuscript result |
| --- | --- |
| `local_pool/` | GCN initialisation, charging-feasible candidates, exact QUBO/Ising checks, and 432 local precision configurations |
| `fleet_pool/` | ALNS and uniform LNS, frozen 100-column pools, exact minima and certificates, uploaded matrices, annealing and MILP |
| `fleet_pool/prototype/` | Archived CIM spins and paired refinements, CPU samples, flip sweep, and full dispatch-constraint audit |
| `figures/` | Workflow, feasibility, precision, constraints, and energy figures |

## Install

Use a clean Python 3.12–3.14 environment. The main checks reported here were run on Windows with Python 3.14.6, NumPy 2.4.6, and SciPy 1.17.1. The figure scripts also use Times New Roman. For the workflow graphic, set `TIMES_FONT_DIR` to the directory containing `times.ttf` and `timesbd.ttf` if the fonts are outside the Windows Fonts directory.

```sh
python -m venv .venv
# Activate the environment for your platform.
python -m pip install -r requirements.txt
```

The frozen-input rounding sweep, archived CIM audit, and figure scripts run from the included inputs. For route reconstruction or candidate regeneration, download the **100-customer instance definitions ZIP** from [SINTEF's Solomon benchmark](https://www.sintef.no/projectweb/top/vrptw/100-customers/). Install the six required instances and verify their SHA-256 hashes with:

```sh
python fetch_solomon.py
# If the official download is already on disk:
python fetch_solomon.py --archive /path/to/solomon-100.zip
```

## Local pools and precision

Run these commands from the repository root. The second command independently checks the binary energies and rounded ground states of all 432 configurations.

```sh
python local_pool/precision/precision.py
python local_pool/precision/verify_precision.py
```

To repeat the physical route checks and rebuild all 18 pools, install `requirements-training.txt`. The three development instances reuse their frozen GCN assignments for the precision sweep. The other three have one GCN fit per instance before candidate generation. To retrain a development instance as well, run `python local_pool/main.py all --case C101 --out rerun-local` in a clean output directory.

```sh
python -m pip install -r requirements-training.txt
python local_pool/exact/exact_reference.py
python local_pool/precision/prepare_precision.py
python local_pool/precision/precision.py
python local_pool/precision/verify_precision.py
```

## 100-variable experiments

Run from `fleet_pool/` after installing the benchmark inputs. The four matrices in `UPLOAD/` are the actual host inputs. `matrix_manifest.csv` includes their SHA-256 checksums and software witness counts. It records host-side preparation metadata. The settings used on the device are recorded in `prototype/archive/tasks_summary.csv`.

```sh
python make_pool.py
python experiment.py
python sample.py
python score.py results/software_raw.csv results/software_score
python verify.py
```

Expected results: 597 and 318 feasible selections for R101 and RC101. The exact minima are 618.3299155463 and 529.8293642345 driving minutes. The four regenerated upload CSVs match the archived checksums. The 8-bit checks establish an infeasible witness below every feasible state. The 14-bit certificates exclude all infeasible states from the ground-state sets.

## Prototype analysis

Run from the repository root. The audit reads the archived 398 CIM vectors and the 2,000 CPU terminal states per matrix, preserving multiplicities. The optional CPU rerun regenerates the states and records machine-dependent timings. The reconstructed flip sweep reconciles every refined vector with the archive.

```sh
python fleet_pool/prototype/flip_sweep.py
python fleet_pool/prototype/audit.py
# Optional regeneration of the 2,000-state CPU baseline per matrix:
python fleet_pool/prototype/cpu_baseline.py
python fleet_pool/prototype/audit.py
```

The prototype archive supplies 40 repeat groups, original spin outputs, QUBO inputs, and paired flip-sweep results. The recorded hardware protocol symmetrised each upper-triangular QUBO as `(Q + Q.T) / 2` before `kaiwu.core.qubo_matrix_to_ising_matrix`. It then used a CIM optimiser with 2,000 internal runs per call and the SDK's 8- or 14-bit precision reducer. The 8-bit setting used `target_bits=1000`. Ten solver calls were made per matrix. Running the physical experiment again requires the Kaiwu SDK, device access and the original submission settings. The original device-side launcher and final evolution-time logs were unavailable in the archive.

## Figures

Run from the repository root. All five draw commands use the frozen data shipped with this repository. Optional commands above also regenerate the numerical results. The local-feasibility source generator replays the 18 pools, and the combined precision source generator uses the detailed outputs produced by `precision.py`.

```sh
python -m figures.workflow.draw_workflow
python -m figures.local_pool.draw_figure2
python -m figures.precision.plot_precision_combined
python -m figures.prototype.draw_figure5 fleet_pool/prototype/archive --project fleet_pool
python -m figures.prototype.draw_figure6_ridge fleet_pool/prototype/archive --project fleet_pool

python -m figures.local_pool.recover_combinations local_pool/precision figures/local_pool/data/candidate-pool-optima.csv
python -m figures.precision.rebuild_source local_pool/precision
```

## Provenance

The repository includes the frozen experiment inputs, derived results used by the plots, hardware vectors with platform identifiers omitted, and archived CPU results. Solomon's original instance files are retrieved from SINTEF. Times New Roman is a system dependency. The vendored plotting helper is covered by [its MIT notice](LICENSES/nature-style-MIT.txt). A project-wide licence has yet to be assigned.
