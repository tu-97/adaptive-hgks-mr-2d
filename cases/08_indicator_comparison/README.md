# Comparison with the Löhner indicator

Paper: Table 7 (Re = 200 and shear-layer rows), Figs. 15–17 and Sect. 4.5.

## Inputs (60)

Every run of this folder uses 32 MPI processes on one node with the leaves redistributed every 10 adaptations,
so that the Löhner runs and the MR runs they are compared with are timed on the same hardware (Hygon C86 7185).
* Shock tube, Re = 200, 800 × 400 (physics of case 05): `re200_lohner_800_r*` (density), `re200_lohner_multivariable_800_r*`
  (ρ, U, V, p averaged with weights 0.25), `re200_lohner_no_buffer_800_r*`, r = 0.01–0.27; MR runs
  `re200_mr_800_eps{1e-3,3e-4,1e-4,3e-5}` (same inputs as in case 05).
* Double shear layer, 512² (physics of case 07): `shear_lohner_512_r*` (U), `shear_lohner_multivariable_512_r*`,
  `shear_lohner_no_buffer_512_r*`, r = 0.004–0.7; MR runs `shear_mr_512_eps{1e-3,...,1e-5}` (same inputs as in
  case 07).
The Löhner coarsening threshold is r/4. Adaptation errors use the uniform runs `uniform_800` of case 05 and
`uniform_512` of case 07; Fig. 16 (r = 0.17 against ε = 10⁻⁴) also uses the Re = 200 reference, Fig. 17 (r = 0.2
against ε = 10⁻⁴) `uniform_1024` of case 07. Equal-error readings: Pareto front of the Löhner runs, log–log
interpolation, no extrapolation (`../../post/equal_error.py`).

## Run

```bash
./run.sh inputs/NAME.in      # one run
./run.sh                     # all 60 inputs, one after another
```

Paper hardware (32 processes, Hygon C86 7185 node): shock-tube runs 0.8–2.6 h, shear-layer runs 1–53 min;
about 50 h for the folder. `run.sh` records the launcher of every input; see the package README for the build and the
launcher options.

## Post-processing

Post-processing (Python ≥ 3.8, NumPy, Matplotlib), after all runs of the folder:

```bash
python3 post.py                                   # reads out/
python3 post.py --runs ARCHIVE/runs --refs ARCHIVE/references   # archived outputs of the paper (data/README.md)
```

`post.py --refs DIR` (needs the outputs of `uniform_800` in case 05 and of `uniform_512` and `uniform_1024` in case
07, and `re200_n3201/` in DIR) writes `out/shock_tube_metrics.csv` and `out/shear_layer_metrics.csv` and prints the
readings of Table 7 for the mean leaves and the core-hours. Table 7 and Sect. 4.5:
`python3 ../../post/paper_tables.py --only 7,4.5`.
