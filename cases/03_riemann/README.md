# Two-dimensional Riemann problem (Lax–Liu configuration 3)

Paper: Table 4 (Riemann rows), Figs. 6b, c, e, f and 7 (Sect. 4.1).
Table 4 entries: leaves, updates relative to `uniform_800`, wall-clock time, speedup over `uniform_800` and the
density L1 difference from `uniform_1600` (each leaf extended to its 1600² cells, absolute value).

## Inputs (10)

Flux for shocks, CFL 0.5, t = 0.8, five levels from 50² to 800², adaptation every 30 steps unless stated.
* `mr_800_eps{1e-4,3e-5,1e-5}`: the adaptive runs of Table 4 and Fig. 6; `limited_mr_800_eps1e-4`: both
  limiters with CFL 0.25.
* `uniform_400`, `uniform_800`, `uniform_1600`: uniform runs; `uniform_1600` is the reference.
* `mr_800_eps1e-4_every1`, `mr_800_eps1e-4_every1_gauss2`, `uniform_800_gauss2`: adaptation every step and two
  Gauss points per face (Fig. 7).
Not included: the ε = 10⁻³ run of Fig. 6a, d and the CFL-sensitivity runs quoted in Sect. 4.1.

## Run

```bash
./run.sh inputs/NAME.in      # one run
./run.sh                     # all 10 inputs, one after another
```

32 OpenMP threads per run (`uniform_1600`: 64 threads). On the paper's 32-core Hygon C86 7285 nodes:
adaptive runs 23–37 min (`limited_mr_800_eps1e-4` 57 min), `uniform_800` 72 min, `uniform_1600` 9.4 h;
about 16 h for the folder. `run.sh` records the launcher of every input; see the package README for the build and the
launcher options.

## Post-processing

Post-processing (Python ≥ 3.8, NumPy, Matplotlib), after all runs of the folder:

```bash
python3 post.py                                   # reads out/
python3 post.py --runs ARCHIVE/runs --refs ARCHIVE/references   # archived outputs of the paper (data/README.md)
```

`post.py` writes `out/summary.csv` and `out/density_errors.json` (leafwise and 1600²-grid differences of every
run from `uniform_1600`). Table 4: `python3 ../../post/paper_tables.py --only 4`.
