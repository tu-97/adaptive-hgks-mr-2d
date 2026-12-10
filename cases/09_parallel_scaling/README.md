# Strong scaling

Paper: Fig. 19 and the efficiencies of Sect. 4.7.

## Inputs (10)

Adaptive double shear layer (512² finest grid, ε = 10⁻⁴) for 3000 steps on 1–128 MPI processes:
`mpiP_load_balance10` (leaves redistributed every 10 adaptations, P = 1, 2, ..., 128) and `mpiP_load_balance0`
(no redistribution, P = 32 and 128).

## Run

```bash
./run.sh inputs/NAME.in      # one run
./run.sh                     # all 10 inputs, one after another
```

One MPI process per core; 64 and 128 processes on two and four 32-core nodes. The run times are the
data of Fig. 19. `run.sh` records the launcher of every input; see the package README for the build and the
launcher options.

## Post-processing

Post-processing (Python ≥ 3.8, NumPy, Matplotlib), after all runs of the folder:

```bash
python3 post.py                                   # reads out/
python3 post.py --runs ARCHIVE/runs --refs ARCHIVE/references   # archived outputs of the paper (data/README.md)
```

`post.py` writes `out/summary.csv` and prints speedup and parallel efficiency T1/(P TP) of every run
(`out/results.png`).
