# Viscous shock tube, Re = 200

Paper: Table 6 (shock-tube rows), Figs. 10–12 and 18a (Sect. 4.3).

## Inputs (5)

Daru–Tenaud shock tube, Re = 200, Pr = 0.73, t = 1, flux for shocks, two Gauss points, coarsest level 100 × 50,
adaptation every 10 steps.
* `uniform_800`, `mr_800_eps1e-4`, `mr_800_eps3e-4`: 800 × 400 finest grid; `mr_800_eps1e-4` also writes
  snapshots at t = 0.25, 0.5 and 0.75 (`out/mr_800_eps1e-4_t0.5.bin`, Fig. 10a, b).
* `mr_1600_eps1e-3`, `mr_1600_eps1e-4`: 1600 × 800 finest grid (Fig. 10e, f; Table 6).
The same 800 × 400 MR inputs, timed on the indicator-comparison node, are in `../08_indicator_comparison`.
Ea: Eq. (15) against `uniform_800`; Et: against the OpenCFD-SC solution on 3201 × 1601 nodes averaged onto
1600 × 800 cells by tensor Simpson (`data/README.md`, folder `re200_n3201`).

## Run

```bash
./run.sh inputs/NAME.in      # one run
./run.sh                     # all 5 inputs, one after another
```

800 × 400 runs: 32 OpenMP threads; 1600 × 800 runs: 32 MPI processes. On the paper's 32-core Hygon C86 7285
nodes: `uniform_800` 6.5 h, `mr_800_*` 1.1–1.4 h, `mr_1600_*` 4.8–7.4 h; about 21 h for the folder. `run.sh` records the launcher of every input; see the package README for the build and the
launcher options.

## Post-processing

Post-processing (Python ≥ 3.8, NumPy, Matplotlib), after all runs of the folder:

```bash
python3 post.py                                   # reads out/
python3 post.py --runs ARCHIVE/runs --refs ARCHIVE/references   # archived outputs of the paper (data/README.md)
```

`post.py --refs DIR` (DIR holding `re200_n3201/`, default `../../data`) writes `out/shock_tube_metrics.csv`:
adaptation and total errors, bottom-wall density against the reference and against Zhou, Xu & Liu (Fig. 12,
`data/zhou_xu_liu_2018_wall_density_Re200.csv`), vortex and triple-point positions, level shares.
Table 6: `python3 ../../post/paper_tables.py --only 6`.
