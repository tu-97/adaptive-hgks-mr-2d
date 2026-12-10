# Conservation and the coarse–fine correction

Paper: Table 3 and Fig. 5 (Sect. 3.3).

## Inputs (22)

`coarse_fine_correction` selects the variant of Table 3: 0 = full correction (A), 1 = flux values of both stages
only (B), 2 = first stage only (C), 3 = none (D), 4 = full correction without the stage-2 flux value F(W*) (the
variant that leaves the results unchanged, Sect. 2.6).
* `transport_correction{0-3}_N`: smooth transport on the static two-level grid, N = 20–160.
* `shock_tube_correction{0-4}_400`, `shock_tube_uniform_400`: adaptive viscous shock tube at Re = 200 on the
  400 × 200 finest grid, ε = 10⁻⁴, t = 1, and its uniform reference for the adaptation error of Table 3.

## Run

```bash
./run.sh inputs/NAME.in      # one run
./run.sh                     # all 22 inputs, one after another
```

32 OpenMP threads per run; minutes per run on the paper's 32-core nodes. `run.sh` records the launcher of every input; see the package README for the build and the
launcher options.

## Post-processing

Post-processing (Python ≥ 3.8, NumPy, Matplotlib), after all runs of the folder:

```bash
python3 post.py                                   # reads out/
python3 post.py --runs ARCHIVE/runs --refs ARCHIVE/references   # archived outputs of the paper (data/README.md)
```

`post.py` writes `out/summary.csv` (final residuals of the four conserved variables, errors) and plots the
residual histories of the shock-tube runs (`out/results.png`, Fig. 5).
