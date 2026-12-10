#!/usr/bin/env python3
# Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang; SPDX-License-Identifier: GPL-3.0-or-later
# Usage: imported by shock_tube_metrics.py and reference_convergence.py.
"""Viscous shock tube (Re 200, t = 1): flow features on a uniform cell-centred grid [i (x), j (y)], h = 1/nx.

  core(rho)          primary-vortex core = density minimum in the window x 0.72-0.90, y 0.03-0.14 (the lowest
                     density of the domain region x > 0.55 on the 3201-node reference lies there, rho 19.6 at
                     (0.805, 0.081)).
  valley_top(rho)    primary-vortex height (main measure) = highest point of the density valley above the core:
                     rows are scanned upwards from the core; in each row the minimum of rho over x_core +- 0.08 is
                     taken; the height is the top of the last row in which this minimum lies inside the interval
                     (a valley), i.e. before it moves to an end.  The locus d rho/dx = 0 passes through the top of
                     every closed isoline round the core, so this approximates the top of the outermost closed
                     isoline, which Zhou-Xu-Liu 2018 (Fig. 5) read off a contour plot (about 0.166).
  vortex_top(...)    alternative height = largest y of the connected region Q > 0 (Hunt et al. 1988,
                     Q = (|Omega|^2 - |S|^2)/2, velocity gradients by central differences) that contains the core,
                     searched inside x 0.55-1, y 0-0.30.  Zhou-Xu-Liu 2018 read the height (about 0.166) from a
                     density contour plot; this is a threshold-free substitute, stated as such.
  triple(u, v)       triple point of the lambda shock: rows are scanned downwards from y = 0.30; the main shock
                     is the maximum of the compression -div(u) in x 0.45-0.75; the first row in which the
                     compression has two local maxima (each >= 20 % of the row maximum, at least 0.0025 apart)
                     within +-0.03 of the shock of the row above marks the split; triple point = mean x of the
                     two maxima, y = that row + h/2.
"""
import numpy as np


def _ix(n, h, a, b):
    return slice(max(0, int(np.floor(a / h))), min(n, int(np.ceil(b / h))))


def core(rho):
    nx = rho.shape[0]
    h = 1.0 / nx
    sx, sy = _ix(nx, h, 0.72, 0.90), _ix(rho.shape[1], h, 0.03, 0.14)
    w = rho[sx, sy]
    k = np.unravel_index(np.argmin(w), w.shape)
    return sx.start + k[0], sy.start + k[1], float(w[k])


def grads(u, v, h):
    ux, uy = np.gradient(u, h, axis=0), np.gradient(u, h, axis=1)
    vx, vy = np.gradient(v, h, axis=0), np.gradient(v, h, axis=1)
    return ux, uy, vx, vy


def qcrit(u, v, h):
    ux, uy, vx, vy = grads(u, v, h)
    om = vx - uy
    s2 = ux ** 2 + vy ** 2 + 0.5 * (uy + vx) ** 2
    return 0.5 * (0.5 * om ** 2 - s2), om


def component(mask, seed):
    cur = np.zeros_like(mask)
    if not mask[seed]:
        return cur
    cur[seed] = True
    while True:
        g = cur.copy()
        g[1:, :] |= cur[:-1, :]
        g[:-1, :] |= cur[1:, :]
        g[:, 1:] |= cur[:, :-1]
        g[:, :-1] |= cur[:, 1:]
        g &= mask
        if (g == cur).all():
            return cur
        cur = g


def vortex_top(rho, u, v):
    nx = rho.shape[0]
    h = 1.0 / nx
    ic, jc, rc = core(rho)
    Q, om = qcrit(u, v, h)
    sx, sy = _ix(nx, h, 0.55, 1.0), _ix(rho.shape[1], h, 0.0, 0.30)
    m = Q[sx, sy] > 0
    comp = component(m, (ic - sx.start, jc - sy.start))
    if not comp.any():
        return dict(xc=(ic + .5) * h, yc=(jc + .5) * h, rho_c=rc, top=np.nan, x_top=np.nan, om_c=float(om[ic, jc]))
    jj = np.where(comp.any(axis=0))[0]
    jt = jj.max()
    it = np.where(comp[:, jt])[0].mean()
    touches = bool(comp[:, -1].any() or comp[0, :].any() or comp[-1, :].any())
    return dict(xc=(ic + .5) * h, yc=(jc + .5) * h, rho_c=rc, om_c=float(om[ic, jc]),
                top=(sy.start + jt + 1.0) * h, x_top=(sx.start + it + .5) * h,
                x_lo=(sx.start + np.where(comp.any(axis=1))[0].min()) * h,
                x_hi=(sx.start + np.where(comp.any(axis=1))[0].max() + 1.0) * h, touches_window=touches)


def triple(u, v):
    nx = u.shape[0]
    h = 1.0 / nx
    c = -(np.gradient(u, h, axis=0) + np.gradient(v, h, axis=1))
    W = max(2, int(np.ceil(0.0025 / h)))
    s = _ix(nx, h, 0.45, 0.75)
    j0 = int(0.30 / h)
    xs = None
    for j in range(j0, int(0.05 / h), -1):
        row = c[s, j]
        if xs is None:
            xs = (s.start + int(np.argmax(row)) + .5) * h
            continue
        lo, hi = int((xs - 0.03) / h) - s.start, int((xs + 0.03) / h) - s.start
        seg = row[max(lo, 0):hi]
        off = s.start + max(lo, 0)
        thr = 0.2 * seg.max()
        pk = [k for k in range(len(seg)) if seg[k] >= thr and seg[k] == seg[max(0, k - W):k + W + 1].max()]
        pk2 = []
        for k in pk:
            if not pk2 or k - pk2[-1] >= W:
                pk2.append(k)
        if len(pk2) >= 2:
            a = sorted(pk2, key=lambda k: -seg[k])[:2]
            return dict(x=(off + np.mean(a) + .5) * h, y=(j + 1.0) * h, legs=((off + min(a) + .5) * h, (off + max(a) + .5) * h))
        xs = (off + int(np.argmax(seg)) + .5) * h
    return dict(x=np.nan, y=np.nan, legs=(np.nan, np.nan))


def valley_top(rho, half=0.08):
    nx = rho.shape[0]
    h = 1.0 / nx
    ic, jc, _ = core(rho)
    lo, hi = max(0, ic - int(round(half / h))), min(nx, ic + int(round(half / h)) + 1)
    for j in range(jc + 1, rho.shape[1]):
        k = lo + int(np.argmin(rho[lo:hi, j]))
        if k == lo or k == hi - 1:
            return j * h
    return np.nan
