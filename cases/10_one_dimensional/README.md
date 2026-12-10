# One-dimensional level-jump tests

Fig. 4b, c: density L1 error against finest-level cells N for the smooth wave
rho = 1 + 0.2 sin(pi x), u = 1, p = 1 on [0, 2], t = 2, periodic. Static two-level
grid: level L for x < 1, level L+1 for x >= 1, never adapted.
(b) one-dimensional gas-kinetic scheme (CFL 0.5, default of the solver);
(c) WENO5-ZI + HLLC + SSP-RK3 (CFL 0.05). Three-point (`r1`) and five-point
(`r2`) interlevel prediction; uniform levels 4-8, two-level L = 4-7 (N = 2^(L+1)).

Sources are in `src/` (`hgks_1d_samurai.cpp` with `gks_kernels.hpp`,
`hgks_recon.hpp`; `reactive_euler_1d.cpp`, the WENO5-ZI solver, used here only
with `--case accuracy_sine --arm weno`). Same samurai commit as the package
(7fa7237e) plus the radius-2 patch and `patches/samurai-pe8.patch` (the WENO
solver instantiates an 8-cell polynomial-extrapolation boundary).

```bash
SAMURAI_PREFIX=$PWD/deps/samurai
./install_samurai_1d.sh $SAMURAI_PREFIX -DWITH_MPI=OFF   # once; or reuse a patched prefix
SAMURAI_PREFIX=$SAMURAI_PREFIX ./build.sh               # -> build/
./run.sh                                                # 36 serial runs -> out/
python3 post.py                                         # table, out/fig4bc.png
```

`post.py archived` redraws the panels from the outputs of the paper runs in
`data/archived/` (36 small JSON files) and checks all 52 plotted values against
`data/plotted_L1.json`, the values plotted in Fig. 4b, c. `VERIFY.sh` rebuilds, reruns and compares with the archive. Timings are in
the JSON files; the figure uses only the errors.
