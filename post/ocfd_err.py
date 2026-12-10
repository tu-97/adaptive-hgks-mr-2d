#!/usr/bin/env python3
# Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang; SPDX-License-Identifier: GPL-3.0-or-later
# Usage: python ocfd_err.py --ruler REFERENCE_DIR --save-npz OUTPUT_DIR
"""Total error of viscous-shock-tube leaf dumps against the OpenCFD-SC reference.
Use reference data with the same Reynolds and Prandtl numbers as the solver run.

The ruler is a finite-difference NODE solution, x_i = i h, i = 0..N.  It is turned
into cell averages over our cells [x_k, x_k+1] x [y_l, y_l+1] with the tensor
fourth-order rule (-f_{k-1} + 7 f_k + 7 f_{k+1} - f_{k+2})/12, one-sided
(9 f0 + 19 f1 - 5 f2 + f3)/24 in the first and last cell of each direction
(both walls carry boundary layers, so no second-order fallback).
Measure = LEAFWISE L1 (each leaf against the ruler averaged over that leaf,
area-weighted), density, plus u and v.  Our u, v are primitive
values of the cell-averaged state, so their difference from a cell average of u
is O(h^2); density is the primary quantity.
Wall line (--wall): bottom-wall density.  Ours: finest-level expansion, wall point
value from the first four cell averages (25 a1 - 23 a2 + 13 a3 - 3 a4)/12 (4th order);
ruler: wall node row, taken at our cell centres (a node when the ruler has an even
number of node spacings per arm cell, else the 4-point midpoint rule).  Reported:
mean and max relative difference over the whole wall.
Ruler  (3201 x 1601 nodes, WENO7 + CD8):
3 x 3 nodes per 1600 x 800 cell -> tensor Simpson (1,4,1)/6 (exact to cubics, 4th
order); "--quad auto" uses Simpson whenever the node spacing count is even and
>= 3200, else the 4-point node rule above (old 1601 x 801 ruler, unchanged).
A DIR holding ruler_cells.npz (written by --save-npz) is read instead of the .dat:
rho/u/v cells [i, j], wall = bottom-wall node row, t.
usage: ocfd_err.py --ruler DIR_WITH_dat_and_grid ARM.bin ...   (DIR/OCFD2d-*.dat, last one used)
       --ocfd-arm DIR   also score another OpenCFD node run (e.g. its own 800 x 400) cell-averaged
       --save-npz DIR   write DIR/ruler_cells.npz (compact ruler for the figure scripts)
"""
import argparse
import glob
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vshock_err as V  # noqa: E402

GAMMA = 1.4


def recs(path):
    with open(path, "rb") as f:
        while True:
            h = f.read(4)
            if not h:
                return
            n = int(np.frombuffer(h, "<i4")[0])
            b = f.read(n)
            f.read(4)
            yield b


def load_ocfd(d):
    fn = sorted(f for f in glob.glob(os.path.join(d, "OCFD2d-*.dat")) if not f.endswith("grid.dat"))[-1]
    R = list(recs(fn))
    t = float(np.frombuffer(R[0][4:12], "<f8")[0])
    G = list(recs(os.path.join(d, "OCFD2d-grid.dat")))
    xx = np.frombuffer(G[0], "<f8")
    nx = int(np.argmax(np.diff(xx) < 0)) + 1
    ny = len(R[1]) // 8 // nx
    F = lambda b: np.frombuffer(b, "<f8").reshape((ny, nx)).T  # -> [i, j]
    rho, u, v = F(R[1]), F(R[2]), F(R[3])
    return {"rho": rho, "u": u, "v": v}, t, os.path.basename(fn)


def cell_avg_1d(f, axis):
    f = np.moveaxis(f, axis, 0)
    n = f.shape[0] - 1
    out = np.empty((n,) + f.shape[1:])
    out[1:n - 1] = (-f[0:n - 2] + 7 * f[1:n - 1] + 7 * f[2:n] - f[3:n + 1]) / 12.0
    out[0] = (9 * f[0] + 19 * f[1] - 5 * f[2] + f[3]) / 24.0
    out[n - 1] = (9 * f[n] + 19 * f[n - 1] - 5 * f[n - 2] + f[n - 3]) / 24.0
    return np.moveaxis(out, 0, axis)


def to_cells(nodes):
    return {k: cell_avg_1d(cell_avg_1d(a, 0), 1) for k, a in nodes.items()}


def simpson_1d(f, axis):
    f = np.moveaxis(f, axis, 0)
    return np.moveaxis((f[0:-2:2] + 4 * f[1:-1:2] + f[2::2]) / 6.0, 0, axis)


def simpson_cells(nodes):
    return {k: simpson_1d(simpson_1d(a, 0), 1) for k, a in nodes.items()}


def load_ruler(d, quad="auto"):
    """-> (cells dict [i, j], bottom-wall node row, t, name)."""
    z = os.path.join(d, "ruler_cells.npz")
    if os.path.exists(z):
        Z = np.load(z)
        return {k: Z[k] for k in ("rho", "u", "v")}, Z["wall"], float(Z["t"]), "ruler_cells.npz"
    nodes, t, fn = load_ocfd(d)
    N = nodes["rho"].shape[0] - 1
    if quad == "simpson" or (quad == "auto" and N % 2 == 0 and N >= 3200):
        g = simpson_cells(nodes)
    else:
        g = to_cells(nodes)
    return g, nodes["rho"][:, 0].copy(), t, fn


def leaf_l1(d, gref):
    acc = {k: 0.0 for k in gref}
    for lv in np.unique(d["lev"]):
        nl = V.nx_of(d, lv)
        m = d["lev"] == lv
        ii = d["i"][m].astype(np.int64)
        jj = d["j"][m].astype(np.int64)
        w = 1.0 / (nl * (nl // 2))
        for k in acc:
            acc[k] += w * np.abs(d[k][m] - V.avg(gref[k], nl)[ii, jj]).sum()
    return acc


def wall_ours(d, recon=False):
    """recon=False: piecewise-constant finest-level expansion;
    recon=True: Harten reconstruction onto the finest level (mr_recon; used for Fig. 12),
    so that coarse wall leaves are extrapolated from a consistent fine-level profile."""
    if recon:
        import mr_recon as MR
        g = MR.reconstruct(d, "rho", 1.0, 0.5, False)
    else:
        g = V.expand(d, "rho")
    a = g[:, :4]
    return (25 * a[:, 0] - 23 * a[:, 1] + 13 * a[:, 2] - 3 * a[:, 3]) / 12.0


def wall_ruler_at(wall_nodes, n):
    N = len(wall_nodes) - 1
    if N % n == 0 and (N // n) % 2 == 0:
        f = N // n
        return wall_nodes[f // 2::f][:n]
    if N == n:
        w = wall_nodes
        out = np.empty(n)
        out[1:n - 1] = (-w[0:n - 2] + 9 * w[1:n - 1] + 9 * w[2:n] - w[3:n + 1]) / 16.0
        out[0] = (5 * w[0] + 15 * w[1] - 5 * w[2] + w[3]) / 16.0
        out[n - 1] = (5 * w[n] + 15 * w[n - 1] - 5 * w[n - 2] + w[n - 3]) / 16.0
        return out
    raise ValueError("unsupported wall resolution %d vs %d" % (n, N))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ruler", required=True)
    p.add_argument("--ocfd-arm", action="append", default=[])
    p.add_argument("--wall", action="store_true")
    p.add_argument("--wall-recon", action="store_true", help="wall values from the MR-reconstructed finest level")
    p.add_argument("--quad", choices=["auto", "nodes4", "simpson"], default="auto")
    p.add_argument("--save-npz")
    p.add_argument("arms", nargs="*")
    a = p.parse_args()
    V.LY = 0.5
    g, wall, t, fn = load_ruler(a.ruler, a.quad)
    if a.save_npz:
        os.makedirs(a.save_npz, exist_ok=True)
        np.savez(os.path.join(a.save_npz, "ruler_cells.npz"), rho=g["rho"], u=g["u"], v=g["v"], wall=wall, t=t)
    mean_rho = np.abs(g["rho"]).mean()
    print("ruler %s/%s t=%.6g cells %d x %d  mean rho %.4g" % (a.ruler, fn, t, g["rho"].shape[0], g["rho"].shape[1], mean_rho))
    print("%-24s %11s %9s %11s %11s" % ("arm", "L1(rho)", "rel", "L1(u)", "L1(v)"))
    for path in a.arms:
        d = V.load(path)
        if abs(d["t"] - t) > 1e-9:
            print("WARNING t mismatch %s %.12g vs %.12g" % (path, d["t"], t))
        e = leaf_l1(d, g)
        extra = ""
        if a.wall:
            wo = wall_ours(d, a.wall_recon)
            wr = wall_ruler_at(wall, len(wo))
            rel = np.abs(wo - wr) / wr
            extra = "   wall rel mean %.3f%% max %.2f%% (x=%.3f)" % (100 * rel.mean(), 100 * rel.max(), (rel.argmax() + 0.5) / len(wo))
        print("%-24s %11.4e %9.3e %11.4e %11.4e%s" % (os.path.basename(path)[:24], e["rho"], e["rho"] / mean_rho, e["u"], e["v"], extra))
    for od in a.ocfd_arm:
        n2, t2, _ = load_ocfd(od)
        c2 = to_cells(n2)
        nl = c2["rho"].shape[0]
        e = {k: np.abs(c2[k] - V.avg(g[k], nl)).mean() for k in g}
        extra = ""
        if a.wall:
            w2 = n2["rho"][:, 0]
            wr = wall[::(len(wall) - 1) // (len(w2) - 1)]
            rel = np.abs(w2 - wr) / wr
            extra = "   wall rel mean %.3f%% max %.2f%% (nodes, x=%.4f)" % (100 * rel.mean(), 100 * rel.max(), rel.argmax() / (len(w2) - 1))
        print("%-24s %11.4e %9.3e %11.4e %11.4e%s" % ("OpenCFD " + os.path.basename(od.rstrip("/"))[:16], e["rho"], e["rho"] / mean_rho, e["u"], e["v"], extra))




if __name__ == "__main__":
    main()
