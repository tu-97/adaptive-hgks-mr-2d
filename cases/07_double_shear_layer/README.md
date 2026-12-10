# Double shear layer

Paper: Table 6 (shear-layer rows), Figs. 14 and 18b (Sect. 4.4).

## Inputs (8)

Thin double shear layer of Minion and Brown, μ = 10⁻⁴, Pr = 0.73, t = 0.6, five levels 32²–512²,
adaptation every 10 steps, smooth-flow flux with fifth-order reconstruction of g0, two Gauss points, CFL 0.5.
* `uniform_256`, `uniform_512`, `uniform_1024`; `uniform_512` is the reference of the adaptation error and
  `uniform_1024` that of the total error (x velocity U).
* `mr_512_eps{1e-3,3e-4,1e-4,3e-5,1e-5}`; Table 6 lists ε = 10⁻³, 10⁻⁴ and 10⁻⁵.
The same MR inputs, timed on the indicator-comparison node, are in `../08_indicator_comparison`.

## Run

```bash
./run.sh inputs/NAME.in      # one run
./run.sh                     # all 8 inputs, one after another
```

32 MPI processes per run, leaves redistributed every 10 adaptations. On the paper's 32-core Hygon C86 7285
nodes: `uniform_256` 6 min, `uniform_512` 50 min, `uniform_1024` 6.6 h, MR runs 6–20 min; about 9 h in total. `run.sh` records the launcher of every input; see the package README for the build and the
launcher options.

## Post-processing

Post-processing (Python ≥ 3.8, NumPy, Matplotlib), after all runs of the folder:

```bash
python3 post.py                                   # reads out/
python3 post.py --runs ARCHIVE/runs --refs ARCHIVE/references   # archived outputs of the paper (data/README.md)
```

`post.py` writes `out/shear_layer_metrics.csv` (U errors against 512² and 1024², vorticity peak, level shares).
Table 6: `python3 ../../post/paper_tables.py --only 6`.
