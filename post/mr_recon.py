#!/usr/bin/env python3
# Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang; SPDX-License-Identifier: GPL-3.0-or-later
# Usage: import mr_recon; d = mr_recon.load("run.bin", uv=True)
"""Harten reconstruction of a leaf dump onto its finest uniform level.

The leaf-by-leaf measure compares cell averages after
projection onto each adaptive mesh, so runs on different meshes are not compared
at one observation scale.  This module rebuilds the finest-level cell averages
from the leaves with the solver's own interlevel operators:
  * projection (mean of the four children) fills every ancestor of a leaf,
  * the five-point prediction, Eq. (11) of the paper, in its
    tensor-product form, fills every finest-level cell inside a coarser leaf,
level by level from the coarsest one.  Both operators conserve the cell-average
integral, and the result equals the leaves wherever the leaf is on the finest
level.  Boundary stencils: periodic ('wrap') or even mirror ('symmetric', the
wall/symmetry ghost rule of density).
Leaf dumps: SAMLEAF1 (+ .uv), read with leaf_io.read_dump.
"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leaf_io import read_dump, uv_path  # noqa: E402

C0 = np.array([-3.0, 22.0, 128.0, -22.0, 3.0]) / 128.0   # left child, offsets -2..2
C1 = C0[::-1].copy()                                       # right child


def load(path, uv=False):
    d = read_dump(path)
    if uv and os.path.exists(uv_path(path)):
        raw = open(uv_path(path), "rb").read()
        n = d["n"]
        d["u"] = np.frombuffer(raw, dtype="<f8", count=n, offset=12)
        d["v"] = np.frombuffer(raw, dtype="<f8", count=n, offset=12 + 8 * n)
    return d


def predict_axis(a, axis, mode):
    """Children averages along one axis: shape n -> 2n on that axis."""
    pad = [(0, 0)] * a.ndim
    pad[axis] = (2, 2)
    p = np.pad(a, pad, mode=mode)
    n = a.shape[axis]
    sl = lambda k: np.take(p, np.arange(k, k + n), axis=axis)  # noqa: E731
    s = [sl(k) for k in range(5)]
    left = sum(C0[k] * s[k] for k in range(5))
    right = sum(C1[k] * s[k] for k in range(5))
    shp = list(a.shape)
    shp[axis] = 2 * n
    out = np.empty(shp)
    idx_l = [slice(None)] * a.ndim
    idx_r = [slice(None)] * a.ndim
    idx_l[axis] = slice(0, None, 2)
    idx_r[axis] = slice(1, None, 2)
    out[tuple(idx_l)] = left
    out[tuple(idx_r)] = right
    return out


def predict(a, mode):
    return predict_axis(predict_axis(a, 0, mode), 1, mode)


def reconstruct(d, key, lx, ly, periodic, values=None):
    """Finest-level array [i, j] of field `key` (or of `values` given per leaf)."""
    val = d[key] if values is None else values
    lev = d["lev"].astype(int)
    lmin, lmax = lev.min(), lev.max()
    nx = lambda lv: int(round(lx * 2.0 ** lv / d["lbox"]))  # noqa: E731
    ny = lambda lv: int(round(ly * 2.0 ** lv / d["lbox"]))  # noqa: E731
    A = {lv: np.full((nx(lv), ny(lv)), np.nan) for lv in range(lmin, lmax + 1)}
    for lv in range(lmin, lmax + 1):
        m = lev == lv
        A[lv][d["i"][m].astype(np.int64), d["j"][m].astype(np.int64)] = val[m]
    for lv in range(lmax, lmin, -1):  # projection up
        c = A[lv]
        par = 0.25 * (c[0::2, 0::2] + c[1::2, 0::2] + c[0::2, 1::2] + c[1::2, 1::2])
        A[lv - 1] = np.where(np.isnan(A[lv - 1]), par, A[lv - 1])
    if np.isnan(A[lmin]).any():
        raise ValueError("coarsest level incomplete: %d holes" % np.isnan(A[lmin]).sum())
    mode = "wrap" if periodic else "symmetric"
    for lv in range(lmin, lmax):  # prediction down
        A[lv + 1] = np.where(np.isnan(A[lv + 1]), predict(A[lv], mode), A[lv + 1])
    return A[lmax]


def piecewise(d, key, lx, ly, values=None):
    """Piecewise-constant expansion onto the finest level (for comparison)."""
    val = d[key] if values is None else values
    lev = d["lev"].astype(int)
    lmax = lev.max()
    nf = int(round(lx * 2.0 ** lmax / d["lbox"]))
    g = np.full((nf, int(round(nf * ly / lx))), np.nan)
    for lv in np.unique(lev):
        f = 2 ** (lmax - lv)
        m = lev == lv
        ii, jj = d["i"][m].astype(np.int64), d["j"][m].astype(np.int64)
        for a in range(f):
            for b in range(f):
                g[ii * f + a, jj * f + b] = val[m]
    return g


def coarsen(g, n):
    f = g.shape[0] // n
    return g.reshape(n, f, g.shape[1] // f, f).mean(axis=(1, 3))
