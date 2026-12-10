# Double Mach reflection

Paper: Table 4 (double-Mach rows), Table 5, Figs. 8 and 9 (Sect. 4.2).

## Inputs (12)

Flux for shocks, two Gauss points per face, t = 0.2, coarsest level 120 × 30, adaptation every step.
* Table 4 (32 OpenMP threads): `uniform_960`, `mr_960_eps1e-4`, `uniform_1920`, `mr_1920_eps1e-4` (CFL 0.5, no
  flux limiter; Fig. 8) and `limited_mr_1920_eps1e-4` (both limiters, CFL 0.25).
* Table 5 (32 MPI processes, leaves redistributed every 10 adaptations): `limited_mr_1920_eps{1e-4,3e-4,1e-3}_lb10`
  (Harten MR) and `limited_lohner_1920_r{0.8,0.6,0.4}_lb10` (Löhner indicator on density and pressure, larger of
  the two, two-cell buffer), all with both limiters and CFL 0.25; Fig. 9 shows r = 0.6 and ε = 10⁻³.
* `limited_uniform_1920`: uniform 1920 × 480 run with both limiters and CFL 0.25, the reference of Table 5 and of
  the last double-Mach row of Table 4.
Differences are relative density L1 differences, Eq. (15), from the uniform run with the same settings on the
same grid; Table 5 also gives the part outside the window 2 ≤ x ≤ 2.9, y ≤ 0.6.

## Run

```bash
./run.sh inputs/NAME.in      # one run
./run.sh                     # all 12 inputs, one after another
```

Runs without `_lb10`: 32 OpenMP threads; `*_lb10` and `limited_uniform_1920`: 32 MPI processes on one node.
Paper hardware: `uniform_1920` 2.2 h, `mr_1920_eps1e-4` 28 min, `limited_mr_1920_eps1e-4` 64 min, the `_lb10`
runs 20–52 min (32-core Hygon C86 7185 node), `limited_uniform_1920` 3.1 h; about 10 h for the folder. `run.sh` records the launcher of every input; see the package README for the build and the
launcher options.

## Post-processing

Post-processing (Python ≥ 3.8, NumPy, Matplotlib), after all runs of the folder:

```bash
python3 post.py                                   # reads out/
python3 post.py --runs ARCHIVE/runs --refs ARCHIVE/references   # archived outputs of the paper (data/README.md)
```

`post.py` writes `out/summary.csv` and `out/density_errors.json` (difference of every run from its reference,
whole domain, window and outside). Tables 4 and 5: `python3 ../../post/paper_tables.py --only 4,5`.
