# Data

## In this folder

| File | Content |
|---|---|
| `zhou_xu_liu_2018_wall_density_Re200.csv` | bottom-wall density at t = 1, Re = 200, from Table I of Zhou, Xu & Liu, Phys. Fluids 30, 016102 (2018) (Fig. 12) |
| `zenodo_manifest.tsv` | the files of the data archive: size, content, paper items, hardware |

## Data archive (Zenodo, DOI to be added on publication)

The archive holds the OpenCFD-SC reference solutions of the viscous shock tube and the outputs of the runs from
which the numbers of the paper were computed (2.85 GB in 16 files). Extract every tar file into one
folder ARCHIVE:

```bash
mkdir ARCHIVE && for f in *.tar; do tar xf "$f" -C ARCHIVE; done
python3 post/paper_tables.py --runs ARCHIVE/runs --refs ARCHIVE/references     # from the package root
```

The archive covers cases 01–09. Case 10 keeps the outputs of its paper runs in
`cases/10_one_dimensional/data/archived/`; the runs of case 12 are not part of the archive.

`ARCHIVE/runs/<case>/` has the layout of `cases/<case>/out/`: for every input file of the case folder, the leaf
file `<input>.bin`, the velocities `<input>.uv`, the run record `<input>.json`, the log and the error stream.
The case reports read it with `python3 post.py --runs ARCHIVE/runs --refs ARCHIVE/references`.
`ARCHIVE/references/<name>/` holds one OpenCFD-SC solution: the final solution file `OCFD2d-<step>.dat`, the
grid `OCFD2d-grid.dat` and the input deck `opencfd-sc2d.in`.

| File | Size | Paper items | Content |
|---|---|---|---|
| `runs_01_vortex_accuracy.tar` | 211.0 MB | Table 2; Fig. 4a; Sect. 3.2 | 81 runs of cases/01_vortex_accuracy |
| `runs_02_conservation.tar` | 15.3 MB | Table 3; Fig. 5 | 22 runs of cases/02_conservation |
| `runs_03_riemann.tar` | 268.6 MB | Table 4 (Riemann rows); Figs. 6, 7 | 10 runs of cases/03_riemann (reference uniform_1600) |
| `runs_04_double_mach.tar` | 134.3 MB | Table 4 (double-Mach rows); Table 5; Figs. 8, 9 | 12 runs of cases/04_double_mach |
| `runs_05_shock_tube_re200.tar` | 36.1 MB | Table 6 (shock-tube rows); Figs. 10–12, 18a | 5 runs of cases/05_shock_tube_re200 and the t = 0.25, 0.5, 0.75 snapshots of mr_800_eps1e-4 |
| `runs_06_shock_tube_re1000.tar` | 218.0 MB | Table 7 (Re = 1000 rows); Fig. 13; Sect. 4.3 | 21 runs of cases/06_shock_tube_re1000 |
| `runs_07_double_shear_layer.tar` | 70.6 MB | Table 6 (shear-layer rows); Figs. 14, 18b | 8 runs of cases/07_double_shear_layer |
| `runs_08_indicator_comparison.tar` | 255.5 MB | Table 7 (Re = 200 and shear-layer rows); Figs. 15–17; Sect. 4.5 | 60 runs of cases/08_indicator_comparison |
| `runs_09_parallel_scaling.tar` | 22.1 MB | Fig. 19; Sect. 4.7 | 10 runs of cases/09_parallel_scaling |
| `references_re200_n3201.tar` | 246.0 MB | Et of Table 6; Figs. 11, 12, 16, 18a | OpenCFD-SC, Re = 200, 3201 x 1601 nodes, t = 1 |
| `references_re200_n1601.tar` | 61.6 MB | reference convergence, Sect. 4.3 | OpenCFD-SC, Re = 200, 1601 x 801 nodes, t = 1 |
| `references_re200_n801.tar` | 15.4 MB | reference convergence, Sect. 4.3 | OpenCFD-SC, Re = 200, 801 x 401 nodes, t = 1 |
| `references_re1000_n6401.tar` | 983.5 MB | Et at Re = 1000, Sect. 4.3 | OpenCFD-SC, Re = 1000, 6401 x 3201 nodes, t = 1 |
| `references_re1000_n3201.tar` | 246.0 MB | reference convergence, Sect. 4.3 | OpenCFD-SC, Re = 1000, 3201 x 1601 nodes, t = 1 |
| `references_re1000_n1601.tar` | 61.6 MB | reference convergence, Sect. 4.3 | OpenCFD-SC, Re = 1000, 1601 x 801 nodes, t = 1 |
| `zhou_xu_liu_2018_wall_density_Re200.csv` | 685 bytes | Fig. 12; Sect. 4.3 (0.22%) | bottom-wall density of Zhou, Xu & Liu (2018), Table I (also in data/) |

Hardware and launchers (Sect. 2.9): runs of Tables 2–4 and 6 and of Figs. 18 and 19 used 32-core Hygon C86 7285
nodes with the launcher recorded in each `run.sh`; every run of the indicator comparisons (Table 5, the `_lb10` runs
of case 04, the `_mpi32` runs of case 06 and all runs of case 08) used one node with a 32-core Hygon C86 7185
processor and 32 MPI processes, with the leaves redistributed every 10 adaptations. `limited_uniform_1920`, the
reference of Table 5, was computed on the same node type. The run records give the number of MPI processes
(`ranks`); the logs give the number of OpenMP threads. The nine MR runs `re200_mr_800_*` and `shear_mr_512_*` of
case 08 were computed from the inputs of cases 05 and 07 (identical apart from the comment line); their run
records carry the input name of those cases in the field `tag`.

## File formats

* `<run>.bin` (`SAMLEAF1`): 40-byte header (magic, version, number of leaves n, finest level, padding, box
  length, time), then level[n], i[n], j[n] (int32), density[n] and pressure[n] (float64), little-endian, in the
  solver's leaf order. Reader: `post/leaf_io.py`.
* `<run>.uv` (`SAMLEAFV`): 12-byte header (magic, n), then u[n] and v[n] (float64) in the same order.
* `<run>.json`: run record; `runs[0]` has `t_final`, `steps`, `wall_s` (time loop), `mcups` (cell updates per
  second in millions; cumulative leaf updates = mcups × 10⁶ × wall_s), `n_leaves`, `ranks`, the error norms of
  the smooth cases and the conservation residuals `cons_rel_l1` (ρ, ρu, ρv, E).
* `OCFD2d-*.dat`, `OCFD2d-grid.dat`: Fortran sequential records, little-endian; the solution holds a header with
  the step and the time, then ρ, u, v and further variables on the (nx × ny) nodes; the grid holds the node
  coordinates. Reader: `load_ocfd` in `post/ocfd_err.py`. Each reference folder holds only its final solution
  (t = 1).

## Reference solutions

The viscous shock tube references were computed with the finite-difference code OpenCFD-SC (seventh-order WENO
with Steger–Warming splitting for the inviscid terms, eighth-order central differences for the viscous terms),
Pr = 0.73, μ = 1/Re, to t = 1, on 801 × 401, 1601 × 801 and 3201 × 1601 nodes (Re = 200) and on 1601 × 801,
3201 × 1601 and 6401 × 3201 nodes (Re = 1000); the decks are `opencfd-sc2d.in` in each folder. The node values are
converted to cell averages by fourth-order quadrature before the leafwise comparison of Eq. (15): tensor-product
Simpson for 3201 nodes (onto 1600 × 800 cells) and the four-point node rule
(−f₋₁ + 7f₀ + 7f₁ − f₂)/12 for 801, 1601 and 6401 nodes (one cell per node interval).
`python3 post/ocfd_err.py --ruler ARCHIVE/references/re200_n3201 --save-npz DIR` writes the compact
`DIR/ruler_cells.npz` (1600 × 800 cell averages of ρ, u, v and the wall nodes), which the scripts read instead of
the raw files when it is present in a reference folder. `post/reference_convergence.py` computes the observed
orders and error estimates of the references quoted in Sect. 4.3.
