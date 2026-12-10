# Smooth transport and isentropic vortex: order of accuracy

Paper: Table 2, Fig. 4a and the smooth-transport and vortex results of Sect. 3.2.

## Inputs (81)

* `smooth_gauss{2,3}_cfl{0.5,0.25}_{uniform,twolevel}_N`: transport of ρ = 1 + 0.2 sin(π(x + y)) in the
  periodic square [0, 2]² to t = 2 on uniform grids and on the static two-level grid (left half one level
  coarser), N = 20–640 finest cells per direction, two or three Gauss points per face, CFL 0.5 or 0.25.
* `transport_uniform_N`, `transport_series{1,2,3}_N`: the same flow on dynamically adapted three-level grids,
  N = 40–320, adaptation every 10 steps, ε = 10⁻⁶ (series 1), 10⁻³(40/N)⁵ (series 2) and 10⁻⁷(40/N)⁵ (series 3).
* `vortex_{smooth,prod,prod-cc}_*`: isentropic vortex of strength 5 in [0, 20]² to t = 10, uniform and three-level
  adaptive grids, N = 80–640, ε = 10⁻³(80/N)⁵; `smooth` = smooth-flow flux, `prod` = flux for shocks,
  `prod-cc` = flux for shocks with fifth-order reconstruction of g0.

## Run

```bash
./run.sh inputs/NAME.in      # one run
./run.sh                     # all 81 inputs, one after another
```

32 OpenMP threads per run. Most runs take seconds to minutes; the N = 640 runs take up to several hours
on the paper's 32-core nodes. `run.sh` records the launcher of every input; see the package README for the build and the
launcher options.

## Post-processing

Post-processing (Python ≥ 3.8, NumPy, Matplotlib), after all runs of the folder:

```bash
python3 post.py                                   # reads out/
python3 post.py --runs ARCHIVE/runs --refs ARCHIVE/references   # archived outputs of the paper (data/README.md)
```

`post.py` writes `out/summary.csv` (errors from the run records), `out/orders.json` (observed orders between
successive N of each series, the entries of Table 2) and `out/results.png`.
