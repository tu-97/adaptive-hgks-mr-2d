# Viscous shock tube, Re = 1000

Paper: Fig. 13, the Re = 1000 rows of Table 7 and the Re = 1000 study of Sect. 4.3.

## Inputs (21)

Shock tube as in case 05 with μ = 10⁻³; Löhner indicator on density with a two-cell buffer.
* `uniform_800_omp32`, `mr_800_eps1e-4_omp32` (32 OpenMP threads): the speedup of 3.77 quoted in Sect. 4.3;
  `uniform_800_omp32` is also the reference of the adaptation error on 800 × 400.
* `mr_800_eps{1e-3,3e-4,1e-4,3e-5}_mpi32`, `lohner_800_r{0.27,0.17,0.11,0.066,0.026,0.016,0.01}_mpi32`: the
  comparison on 800 × 400 (Fig. 13, Table 7), 32 MPI processes on one node with load balancing.
* `mr_1600_eps{1e-3,3e-4,1e-4,3e-5,1e-5}_mpi32`, `lohner_1600_r{0.066,0.026}_mpi32`: the comparison on 1600 × 800.
* `uniform_1600_mpi64`: reference of the adaptation error on 1600 × 800 (64 MPI processes).
`mr_800_eps1e-4_omp32` and `mr_800_eps1e-4_mpi32` are the same input with two launchers; their leaf files are
identical. Total errors use the OpenCFD-SC solution on 6401 × 3201 nodes, averaged onto 6400 × 3200 cells by the
four-point node rule (`data/README.md`, folder `re1000_n6401`).

## Run

```bash
./run.sh inputs/NAME.in      # one run
./run.sh                     # all 21 inputs, one after another
```

Paper hardware: 800 × 400 runs 14–30 min on 32 MPI processes (Hygon C86 7185 node), `uniform_800_omp32`
1.4 h on 32 OpenMP threads (Hygon C86 7285 node); 1600 × 800 runs 1.5–3.7 h; `uniform_1600_mpi64` 22.7 h on
64 processes (two nodes); about 48 h for the folder. `run.sh` records the launcher of every input; see the package README for the build and the
launcher options.

## Post-processing

Post-processing (Python ≥ 3.8, NumPy, Matplotlib), after all runs of the folder:

```bash
python3 post.py                                   # reads out/
python3 post.py --runs ARCHIVE/runs --refs ARCHIVE/references   # archived outputs of the paper (data/README.md)
```

`post.py --refs DIR` (DIR holding `re1000_n6401/`) writes `out/shock_tube_metrics.csv` and prints the
equal-error readings of the `_mpi32` runs (Table 7) for the mean leaves and the core-hours; the 6401-node
reference needs about 2 GB of memory. Sect. 4.3 and Table 7: `python3 ../../post/paper_tables.py --only 7,4.3`.
