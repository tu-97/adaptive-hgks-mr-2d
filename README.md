# Adaptive high-order gas-kinetic scheme on multiresolution grids (2-D)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25051752.svg)](https://doi.org/10.5281/zenodo.25051752)

Source code, input files and post-processing scripts of the paper "High-Order Gas-Kinetic Scheme on Harten
Multiresolution Adaptive Grids for Compressible Viscous Flows" (Q. Tu, M. Wu, G. Xiang): the coupling of the
two-stage fourth-order gas-kinetic scheme (HGKS) with dynamically adapted Harten multiresolution (MR) grids and
its comparison with the gradient-based Löhner indicator. Figure, table and section numbers refer to the paper.

The solver advances all levels with one global time step. It uses samurai 0.33.0 for the interval-set mesh,
the MR operators, ghost updates and Hilbert-curve load balancing; its gas-kinetic kernel is ported from
gks2d-str (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). Parallel runs use MPI or OpenMP.

* Interlevel prediction (Sect. 2.8): Harten MR runs use the fifth-order prediction of Eq. (11) everywhere. The
  Löhner runs use the conservative limited linear interpolation of Eq. (14), as in AMReX, in the flows with
  shocks (shock tubes, double Mach reflection) and Eq. (11) in the shear layer.
* Löhner indicator (Sect. 2.7): a leaf with χ > r is refined and marks a two-cell buffer. Four siblings merge
  only if each of them and also their parent have χ < r/4; the parent's χ is evaluated on its own level from
  the projected children, and a parent with χ > r keeps its buffer. Each adaptation makes one pass, so a leaf
  changes by at most one level per adaptation; only the initial grid is adapted until it no longer changes.
  An MR adaptation repeats marking and grading until the mesh stops changing.
* The run record `<run>.json` lists counters of the adaptation; `lohner_parent_missing` must be 0.

License: GPL-3.0-or-later ([LICENSE] (LICENSE)). Citation: [CITATION.cff] (CITATION.cff) (Zenodo archive: https://doi.org/10.5281/zenodo.25051752; article DOI to be added on publication).

## Contents

| Path | Content |
|---|---|
| `src/` | solver source; `hgks_2d_samurai.cpp` includes the modules in order |
| `CMakeLists.txt`, `patches/` | build of the solver; samurai commit `7fa7237e` and the patch applied to it |
| `cases/NN_*/` | one folder per test case: `inputs/*.in` (one file per run), `run.sh`, `post.py`, `README.md` |
| `post/` | shared post-processing; `post/paper_tables.py` recomputes Tables 4–7 |
| `data/` | small reference data and the description of the archived outputs and reference solutions |

| Case folder | Paper items |
|---|---|
| `01_vortex_accuracy` | Table 2; Fig. 4a; smooth transport and isentropic vortex of Sect. 3.2 |
| `02_conservation` | Table 3; Fig. 5 (Sect. 3.3) |
| `03_riemann` | Figs. 6b, c, e, f and 7; Table 4 (Riemann rows) |
| `04_double_mach` | Figs. 8 and 9; Table 4 (double Mach rows); Table 5 |
| `05_shock_tube_re200` | Figs. 10–12 and 18a; Table 6 (shock-tube rows) |
| `06_shock_tube_re1000` | Fig. 13; Table 7 (Re = 1000 rows); Re = 1000 study of Sect. 4.3 |
| `07_double_shear_layer` | Figs. 14 and 18b; Table 6 (shear-layer rows) |
| `08_indicator_comparison` | Figs. 15–17; Table 7 (Re = 200 and shear-layer rows); Sect. 4.5 |
| `09_parallel_scaling` | Fig. 19 (Sect. 4.7) |
| `10_one_dimensional` | Fig. 4b, c (one-dimensional solvers, built separately) |
| `11_second_order_vortex` | Fig. 20; Sect. 4.8; Conclusion (5) (second-order GKS vs HGKS) |
| `12_viscous_accuracy` | viscous shear-wave orders of Sect. 3.2 |

## Build

Prerequisites: a C++20 compiler (the paper used GNU 15.3), CMake ≥ 3.25, Git, `patch`, OpenMP and the
dependencies of samurai (xtensor 0.27, xtl, HighFive 3.3 with HDF5, CLI11 < 2.5, fmt, pugixml,
nlohmann-json), visible through `CMAKE_PREFIX_PATH`. One way to obtain them:

```bash
conda create -y -n hgks -c conda-forge --override-channels xtensor xtl highfive "hdf5=*=nompi*" "cli11<2.5" fmt pugixml nlohmann_json cmake
conda activate hgks && export CMAKE_PREFIX_PATH="$CONDA_PREFIX"
```

The install script clones samurai (network access needed), checks out commit `7fa7237e`, applies
`patches/samurai-0.33.0-p5.patch` and installs it; it works in `samurai-install-work/` (about 100 MB, delete it
before running the script again) with `BUILD_JOBS` parallel jobs (default 4). From the package root:

```bash
bash patches/install_samurai.sh "$PWD/deps/samurai" -DWITH_MPI=OFF
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -Dsamurai_DIR="$PWD/deps/samurai/share/samurai" -DCMAKE_PREFIX_PATH="$PWD/deps/samurai;${CMAKE_PREFIX_PATH:-}"
cmake --build build --parallel 4
```

MPI build (used by the runs marked "MPI" in the case folders): with MPI, Boost.MPI and parallel HDF5 available,
repeat the three steps with prefix `deps/samurai-mpi`, `SAMURAI_WORK_DIR="$PWD/samurai-install-mpi"` and build
directory `build_mpi`, passing `-DWITH_MPI=ON -DSAMURAI_WITH_MPI=ON -DWITH_OPENMP=OFF -DSAMURAI_WITH_OPENMP=OFF`
to the install script and `-DSAMURAI_WITH_MPI=ON -DSAMURAI_WITH_OPENMP=OFF` to the solver configuration. Use
separate dependency prefixes for serial and parallel HDF5.

## Run

```bash
cd cases/05_shock_tube_re200
./run.sh inputs/mr_800_eps1e-4.in     # one run; ./run.sh without argument runs every input of the folder
python3 post.py                       # after all runs of the case
```

The solver takes exactly one argument, the input file: `../../build/hgks_2d_samurai inputs/NAME.in`. Inputs are
`key = value` lines with `#` comments; unknown or repeated keys and invalid values are errors, and all resolved
values are printed at start-up. `finest_cells` is the number of finest-level cells in x, `levels` the number of
coarser levels, `criterion` is `uniform`, `mr` or `lohner`, and `max_steps = 0` runs to the final time of the case.
Each `run.sh` holds the launcher of every input as used for the paper (OpenMP threads or MPI processes, see the
case README); `HGKS_THREADS` changes the OpenMP thread count and `HGKS_MPIRUN` the MPI launcher. Outputs are
`out/<input>.bin` (leaves: level, indices, density, pressure), `.uv` (velocities), `.json` (run record), `.log`
and `.err`; the launcher refuses to overwrite them.

Results do not depend on the number of OpenMP threads (bitwise identical leaf files), and MPI and OpenMP runs of
the same input write identical leaf files; the error norms in the run record may differ in the last digits
because of the summation order. On another machine or compiler, expect agreement to round-off: a build with
GNU 13.3 on an 8-core PC reproduced 21 runs of cases 01–08 with identical leaf sets and field differences of
1e-14 to 2e-12.

Quick test (about one minute):

<!-- gate-quick-start -->
```bash
cd cases/01_vortex_accuracy
cp inputs/transport_uniform_40.in inputs/quick.in
sed -i 's/^max_steps = .*/max_steps = 2/' inputs/quick.in
./run.sh inputs/quick.in
```

The post-processing refuses runs that stopped before the final time, so remove `inputs/quick.in` and its
outputs afterwards.

## Reproduce the tables of the paper

`post/paper_tables.py` recomputes every entry of Tables 2–7 and the numbers quoted from them in Sects. 3.2–4.7
and in the Conclusions, prints each with the precision of the paper next to the printed value, and lists the
items that differ. It reads the outputs of the case folders, or the archived outputs of the paper (see
[data/README.md](data/README.md)):

```bash
python3 post/paper_tables.py --runs ARCHIVE/runs --refs ARCHIVE/references --csv tables.csv
python3 post/paper_tables.py --only 4,5          # sections: 2, 3, 4, 5, 6, 7, 4.3, 4.5, 4.7, ref
```

Requirements: Python ≥ 3.8 with NumPy (Matplotlib for the case plots); about 3 GB of memory for the Re = 1000
reference. On the archived outputs every item agrees with the value printed in the paper.

Which runs enter each number is fixed by the inputs: the double-Mach difference of a run with limiters is taken
from the uniform run with the same limiters and CFL number (`limited_uniform_1920`), every other double-Mach
difference from the uniform run on the same grid, and the Riemann differences from the uniform 1600² run.
Equal-error readings (Table 7) interpolate the Löhner leaf count in log–log coordinates along the Pareto front
of the Löhner runs, without extrapolation (`post/equal_error.py`). Total errors use the OpenCFD-SC references:
3201 × 1601 nodes averaged onto 1600 × 800 cells by tensor Simpson (Re = 200) and 6401 × 3201 nodes averaged onto
6400 × 3200 cells by the four-point node rule (Re = 1000).

## Timings

Wall-clock times are those of the time loop in the run record (`wall_s`), including adaptation, interlevel
transfer and ghost filling; core-hours are the number of cores in use (MPI processes times OpenMP threads)
times this wall-clock time. The paper's timings come from two node types, each with one 32-core processor:

* Hygon C86 7285 nodes: Tables 4 and 6, Fig. 18, Fig. 19, the speedup of the Re = 1000 shock tube in Sect. 4.3,
  with the launcher of each input in `run.sh` (32 OpenMP threads, or 32 MPI processes for the shear layer and
  the 1600 × 800 shock tube; 64 and 128 processes on two and four nodes);
* one node with a Hygon C86 7185 processor: every run of the indicator comparisons (Table 5, the core-hour and
  wall-clock ratios of Sects. 4.3 and 4.5), with 32 MPI processes and the leaves redistributed every 10
  adaptations, so that every Löhner run and the MR runs it is compared with were timed on the same hardware.
  The MR runs of these comparisons are separate inputs (`cases/08_indicator_comparison/inputs/*_mr_*`,
  `cases/06_shock_tube_re1000/inputs/*_mpi32.in`, `cases/04_double_mach/inputs/*_lb10.in`).

Re-running on other hardware changes the timings; leaf counts and errors do not depend on it.

## Data

Reference solutions and the archived outputs from which the paper's numbers were computed are described in
[data/README.md](data/README.md) together with their sizes and checksums.
