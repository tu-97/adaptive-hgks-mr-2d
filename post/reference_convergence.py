#!/usr/bin/env python3
# Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang; SPDX-License-Identifier: GPL-3.0-or-later
# Usage: python reference_convergence.py re200 R801_DIR R1601_DIR R3201_DIR ZXL.csv
#        python reference_convergence.py re1000 R1601_DIR R3201_DIR R6401_DIR
"""Viscous shock tube (Pr = 0.73): self-error of the OpenCFD-SC references (WENO7 + CD8), Sect. 4.3.

Re = 1000 (re1000 mode): 1601 and 6401 nodes -> cells by the four-point node rule, 3201 nodes -> 1600 x 800 cells by
tensor Simpson; relative density L1 differences from the 6401 solution on 800 x 400 cells; the three-level fit
|q_a - q_b| = K |h_a^p - h_b^p| gives the observed order p and the error K h^p of each solution (the paper quotes
p = 1.5 and 2.4e-3 for the 6401-node reference).

Re = 200 (re200 mode, 801, 1601 and 3201 nodes; the paper quotes order 3.5, Richardson error 7e-5 and 0.22 % mean
wall deviation from Zhou, Xu & Liu):

  cells     801 / 1601 nodes -> 800x400 / 1600x800 cell averages by the tensor 4-point node rule, 3201 -> 1600x800
            by tensor Simpson (ocfd_err.load_ruler, as for every GKS comparison); coarser grids by 2x2 averaging.
  (a) interior  relative density L1 = mean|rho_a - rho_b| / mean|rho_b| on the coarser of the two cell grids;
            order p = log2(d(801,1601) / d(1601,3201)); Richardson estimate of the 3201 error d(1601,3201)/(2^p-1).
  (b) wall, nodes     wall-node rows compared at the coarser run's nodes (all nodes are shared).
  (c) wall, GKS way   wall value of a run = (25 a1 - 23 a2 + 13 a3 - 3 a4)/12 from its first four cell averages
            (ocfd_err.wall_ours), compared with the 3201 wall nodes at the cell centres (ocfd_err.wall_ruler_at);
            the 3201 run treated the same way gives the floor of this measure (extrapolation + quadrature).
  (d) Zhou-Xu-Liu 2018 Table I: wall nodes linearly interpolated to the 20 abscissae.
  (e) features (vst_features) on the cell grids at 1600 and 800.
"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ocfd_err as O  # noqa: E402
import mr_recon as mr  # noqa: E402
import vst_features as F  # noqa: E402


def l1rel(a, b):
    n = min(a.shape[0], b.shape[0])
    a = mr.coarsen(a, n) if a.shape[0] != n else a
    b = mr.coarsen(b, n) if b.shape[0] != n else b
    return np.abs(a - b).mean() / np.abs(b).mean()


def rel_stats(a, b, x):
    r = np.abs(a - b) / np.abs(b)
    return "mean %.3f%% max %.2f%% (x=%.4f)" % (100 * r.mean(), 100 * r.max(), x[r.argmax()])


def extrap(c):
    a = c[:, :4]
    return (25 * a[:, 0] - 23 * a[:, 1] + 13 * a[:, 2] - 3 * a[:, 3]) / 12.0


def re200_summary(D, zxl):
    """Re = 200, D = (801, 1601, 3201)-node folders: observed order p = log2(d(801,1601)/d(1601,3201)),
    Richardson error of the 3201 solution d(1601,3201)/(2^p - 1), mean relative difference of its wall density
    from the 20 values of Zhou, Xu & Liu (linear interpolation of the wall nodes)."""
    C = {}
    for tag, d in zip((800, 1600, 3200), D):
        nodes, t, fn = O.load_ocfd(d)
        C[tag] = (O.simpson_cells(nodes) if tag == 3200 else O.to_cells(nodes))["rho"]
        if tag == 3200:
            w = nodes["rho"][:, 0].copy()
        del nodes
    d1, d2 = l1rel(C[800], C[1600]), l1rel(C[1600], C[3200])
    p = float(np.log2(d1 / d2))
    Z = np.loadtxt(zxl, delimiter=",", comments="#")
    r = np.abs(np.interp(Z[:, 0], np.linspace(0, 1, len(w)), w) - Z[:, 1]) / Z[:, 1]
    return dict(d801_1601=d1, d1601_3201=d2, order=p, error3201=d2 / (2 ** p - 1), wall_zxl_mean=float(r.mean()))


def re1000_summary(D, rho6401=None):
    """Re = 1000, D = (1601, 3201, 6401)-node folders: relative density L1 differences from the 6401 solution on
    800 x 400 cells and the three-level fit |q_a - q_b| = K |h_a^p - h_b^p| (order p, error K h^p of each).
    rho6401: optional density cells of the 6401 solution (four-point rule), to avoid reading it twice."""
    C = {}
    for n, d in zip((1601, 3201, 6401), D):
        if n == 6401 and rho6401 is not None:
            C[n] = rho6401
            continue
        nodes, t, fn = O.load_ocfd(d)
        C[n] = (O.simpson_cells(nodes) if n == 3201 else O.to_cells(nodes))["rho"]
        del nodes
    c8 = {n: mr.coarsen(a, 800) for n, a in C.items()}
    l1 = lambda a, b: np.abs(a - b).mean() / np.abs(b).mean()  # noqa: E731
    d1, d2 = l1(c8[1601], c8[6401]), l1(c8[3201], c8[6401])
    f = lambda p: (1600.0 ** -p - 6400.0 ** -p) / (3200.0 ** -p - 6400.0 ** -p) - d1 / d2  # noqa: E731
    lo, hi = 0.05, 8.0
    for _ in range(200):   # bisection; the ratio grows from 2 (p -> 0) without bound as p grows
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if f(mid) > 0 else (mid, hi)
    p = 0.5 * (lo + hi)
    K = d2 / (3200.0 ** -p - 6400.0 ** -p)
    return dict(d1601_6401=d1, d3201_6401=d2, d1601_3201=l1(c8[1601], c8[3201]), order=p,
                error1601=K * 1600.0 ** -p, error3201=K * 3200.0 ** -p, error6401=K * 6400.0 ** -p)


def re1000(D):
    s = re1000_summary(D)
    print("relative density L1 on 800 x 400 cells: 1601 vs 6401 %.4e, 3201 vs 6401 %.4e, 1601 vs 3201 %.4e" % (
        s["d1601_6401"], s["d3201_6401"], s["d1601_3201"]))
    print("three-level fit: observed order p = %.2f; estimated error of 1601 %.2e, 3201 %.2e, 6401 %.2e" % (
        s["order"], s["error1601"], s["error3201"], s["error6401"]))


def main():
    if sys.argv[1] == "re1000":
        return re1000(sys.argv[2:5])
    D = sys.argv[2:5]
    Z = np.loadtxt(sys.argv[5], delimiter=",", comments="#")
    N, C, W = {}, {}, {}
    for tag, d in zip((800, 1600, 3200), D):
        nodes, t, fn = O.load_ocfd(d)
        N[tag] = nodes
        W[tag] = nodes["rho"][:, 0].copy()
        C[tag] = O.simpson_cells(nodes) if tag == 3200 else O.to_cells(nodes)
        print("%d: %s t=%.10f nodes %s cells %s" % (tag, fn, t, nodes["rho"].shape, C[tag]["rho"].shape))
    q4 = mr.coarsen(O.to_cells(N[3200])["rho"], 1600)
    print("quadrature check 3201: Simpson vs 4-point rule averaged 2x2, relative L1 %.2e" % l1rel(q4, C[3200]["rho"]))
    print("\n(a) interior relative density L1")
    d1 = l1rel(C[800]["rho"], C[1600]["rho"])
    d2 = l1rel(C[1600]["rho"], C[3200]["rho"])
    d3 = l1rel(C[800]["rho"], C[3200]["rho"])
    p = np.log2(d1 / d2)
    print("  801 vs 1601 (800x400)  %.4e" % d1)
    print("  1601 vs 3201 (1600x800) %.4e" % d2)
    print("  801 vs 3201 (800x400)  %.4e" % d3)
    print("  p = log2(d(801,1601)/d(1601,3201)) = %.3f; Richardson 3201 error = %.3e; with 3201 as exact p' = log2(d(801,3201)/d(1601,3201)) = %.3f" % (
        p, d2 / (2 ** p - 1), np.log2(d3 / d2)))
    for k in ("u", "v"):
        print("  %s: L1 801-1601 %.3e, 1601-3201 %.3e" % (k, np.abs(mr.coarsen(C[1600][k], 800) - C[800][k]).mean(), np.abs(C[1600][k] - C[3200][k]).mean()))
    print("\n(b) wall nodes (whole bottom wall)")
    x8, x16 = np.linspace(0, 1, 801), np.linspace(0, 1, 1601)
    print("  801 vs 3201:  " + rel_stats(W[800], W[3200][::4], x8))
    print("  1601 vs 3201: " + rel_stats(W[1600], W[3200][::2], x16))
    print("  801 vs 1601:  " + rel_stats(W[800], W[1600][::2], x8))
    print("\n(c) wall, GKS way (4th-order extrapolation of cell averages, 3201 wall nodes at the cell centres)")
    for tag, n in ((800, 800), (1600, 1600), (3200, 1600), (3200, 800), (1600, 800)):
        c = C[tag]["rho"] if C[tag]["rho"].shape[0] == n else mr.coarsen(C[tag]["rho"], n)
        w = extrap(c)
        wr = O.wall_ruler_at(W[3200], n)
        print("  %4d-node run on %4d cells vs 3201 nodes: %s" % (tag + 1, n, rel_stats(w, wr, (np.arange(n) + .5) / n)))
    print("\n(d) Zhou-Xu-Liu 2018 Table I (20 points)")
    for tag in (800, 1600, 3200):
        w = W[tag]
        r = np.abs(np.interp(Z[:, 0], np.linspace(0, 1, len(w)), w) - Z[:, 1]) / Z[:, 1]
        print("  %d nodes: mean %.2f%% max %.2f%% at x=%.4f; values %s" % (
            tag + 1, 100 * r.mean(), 100 * r.max(), Z[r.argmax(), 0], " ".join("%.1f" % v for v in np.interp(Z[:, 0], np.linspace(0, 1, len(w)), w))))
    print("\n(e) features")
    for tag in (3200, 1600, 800):
        for n in (1600, 800):
            if n > C[tag]["rho"].shape[0]:
                continue
            c = {k: (mr.coarsen(a, n) if a.shape[0] != n else a) for k, a in C[tag].items()}
            vt = F.vortex_top(c["rho"], c["u"], c["v"])
            tp = F.triple(c["u"], c["v"])
            print("  %4d nodes on %4d cells: core (%.4f, %.4f) rho %.2f; height valley %.4f (half-width 0.06: %.4f, 0.10: %.4f), Q %.4f; triple (%.4f, %.4f)" % (
                tag + 1, n, vt["xc"], vt["yc"], vt["rho_c"], F.valley_top(c["rho"]), F.valley_top(c["rho"], 0.06), F.valley_top(c["rho"], 0.10), vt["top"], tp["x"], tp["y"]))




if __name__ == "__main__":
    main()
