# Viscous Accuracy

Order of accuracy of the viscous terms, uniform grids against a static two-level grid (paper Sect. 3.2).

A diagonal shear wave, u = -v = (U0/sqrt 2) sin(2 pi (x + y)), decays in the periodic unit square under
viscosity alone: its convective terms vanish. mu = 0.002, Pr = 0.73, t = 2, the production viscous flux
(that of the double shear layer). Two regimes, selected by the input key `regime`:

| regime | rho0 | p0 | U0 | CFL | collision time mu/p against the time step |
|---|---|---|---|---|---|
| layer | 1 | 100 | 0.1 | 0.5 | 0.01-0.3 of the step, as in the double shear layer |
| tube | 2 | 0.1 | 0.02 | 0.365 | 0.4-180 steps; viscous time-step limit from N = 40, as in the shock tube |

Inputs: `<regime>_uniform_N` (N = 20 ... 640) and `<regime>_twolevel_N` (N = 40 ... 640, the left half
one level coarser). Uniform 640 is the reference of its regime. 32 OpenMP threads per run; the 640 runs
take several hours (layer about 7 h uniform, 5 h two-level; tube about 2 h).

```bash
./run.sh inputs/layer_uniform_80.in
python3 post.py            # needs all 22 runs; --regime layer or tube for one regime
```

`post.py` restricts the reference conservatively to each leaf, reports L1 and Linf errors of rho, u, v, p
with orders between successive N, writes `out/summary_<regime>.csv` and `out/convergence_<regime>.png`,
and also prints the error against the incompressible decay exp(-8 pi^2 (mu/rho0) t) for reference.
It also writes `out/successive_<regime>.csv`: the L1 difference between each run and the next finer run of
its series, restricted to the coarser leaves, with its order. These differences need no reference solution.
