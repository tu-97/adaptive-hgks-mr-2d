# Second-order GKS against HGKS on adaptive grids (Fig. 20)

Fig. 20, the numbers of Sect. 4.8 and Conclusion (5): the second-order gas-kinetic
scheme of gks2d-str and HGKS in the same solver, on the same uniform and adaptive
grids, one core.

Test (`case = vortex_liu`, Liu, Xing & Li, Adv. Aerodyn. 8:26 (2026), Sect. 3.1):
isentropic vortex in the periodic square [0, 10]^2, free stream (rho, u, v, p) =
(1, 1, 1, 1), strength 5, centre (5, 5), computed to t = 2 with CFL 0.5 and the
Euler flux (tau = 0). The density errors are taken against the exact cell averages
(5x5 Gauss points) over all leaves.

Both schemes use the same mesh, Harten MR or Löhner adaptation, prediction (Eq. 11),
coarse/fine flux correction and gas-kinetic flux:

* `order = 5`: HGKS, WENO5 with linear weights, two Gauss points per face, two-stage
  fourth-order time step (S2O4);
* `order = 2`: the second-order setting of gks2d-str (its `boundary_layer.cpp`):
  van Leer reconstruction normal and tangential to the face, one Gauss point,
  third-order equilibrium state, smooth gas-kinetic flux, one-stage second-order
  time step (S1O2);
* `order = 2` with `slope_limiter = none`: central slopes instead of the van Leer
  slopes, the second-order counterpart of the linear WENO weights HGKS uses in this
  smooth flow (not an option of gks2d-str).

## Inputs

150 inputs, one per run: `<scheme>_u_N<finest>` (uniform grid), `<scheme>_mr_N<finest>_l<levels>_e<tolerance>_a<adapt_every>`
(Harten MR) and `<scheme>_lo_N<finest>_l<levels>_r<threshold>_a<adapt_every>` (Löhner):

| scheme | uniform grids | Harten MR | Löhner |
|---|---|---|---|
| `o5` HGKS | 7 (N = 16–256) | 41 | 4 |
| `o2` second order, van Leer | 5 (N = 32–512) | 21 | 21 |
| `o2c` second order, no limiter | 5 (N = 32–512) | 25 | 21 |

The adaptive runs (133) have finest levels of 32^2–256^2 (HGKS) and 64^2–512^2
cells (second order) above a coarsest level of 12^2–24^2 cells; they vary the MR
tolerance or the Löhner threshold (buffer of 2 cells) and adapt every step or every
10 steps. Keys of this case:

| key | values |
|---|---|
| `case` | `vortex_liu` (box, final time and CFL fixed as above) |
| `finest_cells`, `levels` | finest cells per direction, levels below it (0 for uniform grids) |
| `order` | `5` (HGKS, default) or `2` (second-order GKS) |
| `slope_limiter` | `vanleer` (default) or `none`; `order = 2` only |
| `criterion` | `uniform`, `mr` (with `tolerance`) or `lohner` (with `lohner_threshold`, `buffer_cells`) |
| `adapt_every` | adaptation every this many steps (default 1) |
| `max_steps` | 0 = run to t = 2 |

## Run and postprocess

Build the solver first (package README). Then, from this directory:

```bash
./run.sh                          # all 150 inputs, one core each, one after another (about 1.5 h)
./run.sh inputs/o2c_u_N64.in      # one input
python3 post.py                   # tables, the numbers of the paper, out/fig20.png
python3 post.py archived          # the same from the records of the paper runs (data/), into out_archived/
```

`run.sh` keeps one thread: Fig. 20a and most numbers below compare wall-clock times
of different runs, so the runs must have the node to themselves. `post.py` needs the
records of all 150 runs. It reads the error, the wall-clock time of the time loop
(`wall_s`) and the mean number of leaves per step (`leaves_time_avg` =
`cell_updates` / `steps`). For each scheme the uniform curve joins the uniform grids
and the adaptive curve keeps the adaptive runs for which no other adaptive run of that
scheme has both a smaller error and a smaller cost; costs at a given error are
interpolated linearly in log-log along a curve. Outputs in `out/`: `fig20.png` (panel
a: error against wall-clock time, b: against leaves), `fig20_data.csv` (the plotted
points), `fig20_runs.csv` (one row per run), `fig20_numbers_l1.json` and
`fig20_numbers_linf.json` (costs at matched density L1 and L∞ errors) and
`fig20_numbers.json`. It prints every number below next to the value printed in the
paper and exits with status 1 if one differs in the printed digits.

| printed in the paper | what `post.py` computes |
|---|---|
| 5.8, 19, 97 (Sect. 4.8, Conclusion 5) | wall-clock time, adaptive second order without limiter / adaptive HGKS, at L1 = 1e-4, 3e-5, 1e-5 |
| 6.6 | the same for the mean number of leaves at 1e-4 |
| 24 | wall-clock time, adaptive second order with the van Leer limiter / adaptive HGKS at 1e-4 |
| 1.4–1.9, 1.4–2.4 | leaves, uniform / adaptive, HGKS and second order without limiter, over the targets 1e-3 ... 1e-5 both curves reach |
| 1.2–1.7, 0.9–1.6 | the same for the wall-clock time |
| 2.7 | wall-clock time, uniform / adaptive, second order without limiter, at L∞ = 2e-3 |
| 2.4e-4, 9.2e-5 | L1 of the second order on the uniform 128^2 grid, with and without limiter |
| 1.5, 1.9 | largest ratio of our second-order (no limiter) error to that of Liu et al., Table 1 (hard-coded), and that ratio to the power 1.5 |
| 14.8, 3.2 | microseconds per leaf update on uniform grids of N >= 128, HGKS and second order without limiter |
| 133, 2e-4, N ranges | number of adaptive runs, largest L1 of an adaptive HGKS run, grid ranges of the setup paragraph |

Errors, step counts, leaf counts and `cell_updates` are machine independent with the
paper's compiler (GNU 15.3); the wall-clock times, and with them the time ratios, are
not. The paper used one core of a Hygon C86 7185 node; `data/fig20_paper_runs.csv`
holds the records of those runs (summarized as in `fig20_runs.csv`), and
`python3 post.py archived` reproduces the printed numbers from it. A rerun of all 150
inputs with this solver reproduced every error, step count and leaf count of that file
exactly. Its wall-clock times differ: on the same node type HGKS runs about 7% faster
and the second-order scheme without limiter about 9% slower than in the paper runs, so
the time ratios printed by `post.py` (5.8, 19, 97, 24) come out about 15% larger.

## Check against gks2d-str (uniform grids)

The second-order scheme is a transcription of the reference code gks2d-str by X. Ji
(commit 0636dd0da6ebdb28fd24a84f7c731f8fea6fc70b of
https://github.com/rainbow-wy/GKS_limiter, GPL-3.0). `third_party/gks2d-str/` holds
the unmodified subset of that code needed here (licence
included; see `../../THIRD_PARTY_NOTICES.md`), and `src/vortex_compare.cpp`
(our only added file, its own `main()`) runs the same vortex with the code's
second-order setting and with HGKS on uniform grids (`src/runs.txt`, 15 runs,
archived in `data/gks2d_str_reference.txt`).

```bash
bash VERIFY.sh        # build gks2d-str, its 15 runs on one core (~25 min; QUICK=1: N <= 64), compare with the archive
```

`VERIFY.sh` compares steps and errors as printed (7 digits) with the archived lines
and, if `out/` holds the solver's uniform runs, compares those with the new gks2d-str
log. `post.py` makes the same comparison against the archived lines: the uniform runs
of the solver with the van Leer limiter (N = 32–512) and of HGKS (N = 16–256) equal
gks2d-str in steps and in L1, L2 and L∞ in all printed digits. The second-order run
without limiter has no gks2d-str counterpart.
