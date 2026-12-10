#!/usr/bin/env python3
# Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang; SPDX-License-Identifier: GPL-3.0-or-later
# Usage: python vshock_err.py --ref UNIFORM.bin --res 800,400 ARM.bin
"""Viscous shock tube (Daru-Tenaud, domain 1 x 0.5): L1 error of leaf dumps
against a reference dump on a common uniform grid.

Both fields are expanded piecewise-constant onto their own finest uniform grid,
then cell-averaged down to each comparison resolution N x N/2 (N must divide both
finest widths).  Reported per arm and per resolution:
  L1(rho), L1(u), L1(v)   mean |arm - ref| over the grid (area-weighted)
  rel(rho)                L1(rho) / mean |ref rho|
  L1 fine/coarse          L1(rho) split by whether the arm's leaf at that spot is
                          on its finest level (only at the arm's finest width)
  N = "leaf"              LEAFWISE measure: every arm leaf against the reference
                          averaged over that leaf's own footprint (area-weighted).
  !! At N finer than an arm's coarse leaves the piecewise-constant expansion counts
  !! the reference's sub-cell variation as error (a level-6 leaf on a smooth field
  !! scores ~|grad u| h/4); use "leaf" or N no finer than the coarsest leaf.
Dump readers: SAMLEAF1 layout = leaf_io.read_dump; .uv = "SAMLEAFV" + int32 n +
u[n] + v[n] in the same record order (--dump-uv).
Also used for the double shear layer with --ly 1 (domain 1 x 1).
usage: vshock_err.py --ref REF.bin [--res 800,400] [--ly 0.5] ARM.bin ...
"""
import argparse
import os
import struct
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leaf_io import read_dump, uv_path  # noqa: E402

LX, LY = 1.0, 0.5


def read_uv(path, n):
    with open(path, "rb") as fh:
        raw = fh.read()
    if raw[:8] != b"SAMLEAFV":
        raise ValueError("%s: not a SAMLEAFV file" % path)
    (m,) = struct.unpack_from("<i", raw, 8)
    if m != n:
        raise ValueError("%s: %d records, dump has %d" % (path, m, n))
    u = np.frombuffer(raw, dtype="<f8", count=n, offset=12)
    v = np.frombuffer(raw, dtype="<f8", count=n, offset=12 + 8 * n)
    return u, v


def load(path):
    d = read_dump(path)
    d["u"], d["v"] = read_uv(uv_path(path), d["n"])
    return d


def nx_of(d, lv):
    return int(round(LX * (2.0 ** int(lv)) / d["lbox"]))


def expand(d, key):
    nf = nx_of(d, d["lev"].max())
    g = np.full((nf, int(round(nf * LY / LX))), np.nan)
    for lv in np.unique(d["lev"]):
        f = nf // nx_of(d, lv)
        m = d["lev"] == lv
        ii = d["i"][m].astype(np.int64)
        jj = d["j"][m].astype(np.int64)
        val = d[key][m].astype(float) if key != "fine" else np.full(m.sum(), float(lv == d["lev"].max()))
        for a in range(f):
            for b in range(f):
                g[ii * f + a, jj * f + b] = val
    if np.isnan(g).any():
        raise ValueError("leaves do not tile the domain (%d holes)" % np.isnan(g).sum())
    return g


def avg(g, n):
    f = g.shape[0] // n
    if f * n != g.shape[0]:
        raise ValueError("%d does not divide %d" % (n, g.shape[0]))
    return g.reshape(n, f, g.shape[1] // f, f).mean(axis=(1, 3))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref", required=True)
    p.add_argument("--res", default="800,400")
    p.add_argument("--ly", type=float, default=0.5)
    p.add_argument("arms", nargs="+")
    a = p.parse_args()
    global LY
    LY = a.ly
    ref = load(a.ref)
    gref = {k: expand(ref, k) for k in ("rho", "u", "v")}
    res = [int(s) for s in a.res.split(",")]
    print("ref %s  t=%.6g  finest %d x %d" % (os.path.basename(a.ref), ref["t"],
          gref["rho"].shape[0], gref["rho"].shape[1]))
    print("%-22s %5s %11s %11s %11s %9s %11s %11s" % (
        "arm", "N", "L1(rho)", "L1(u)", "L1(v)", "rel(rho)", "L1fine", "L1coarse"))
    for path in a.arms:
        d = load(path)
        if abs(d["t"] - ref["t"]) > 1e-12:
            print("WARNING %s t=%.12g ref t=%.12g" % (path, d["t"], ref["t"]))
        g = {k: expand(d, k) for k in ("rho", "u", "v", "fine")}
        nfa = g["rho"].shape[0]
        for n in res:
            e = {k: np.abs(avg(g[k], n) - avg(gref[k], n)) for k in ("rho", "u", "v")}
            rel = e["rho"].mean() / np.abs(avg(gref["rho"], n)).mean()
            sf = sc = float("nan")
            if n == nfa:
                fm = g["fine"] > 0.5
                tot = e["rho"].size
                sf = e["rho"][fm].sum() / tot
                sc = e["rho"][~fm].sum() / tot
            print("%-22s %5d %11.4e %11.4e %11.4e %9.3e %11.4e %11.4e" % (
                os.path.basename(path)[:22], n, e["rho"].mean(), e["u"].mean(),
                e["v"].mean(), rel, sf, sc))
        # leafwise: reference restricted to each leaf
        nfr = gref["rho"].shape[0]
        acc = {k: 0.0 for k in ("rho", "u", "v")}
        accf = accc = 0.0
        lmax = d["lev"].max()
        for lv in np.unique(d["lev"]):
            nl = nx_of(d, lv)
            m = d["lev"] == lv
            ii = d["i"][m].astype(np.int64)
            jj = d["j"][m].astype(np.int64)
            w = 1.0 / (nl * int(round(nl * LY / LX)))
            for k in acc:
                r = avg(gref[k], nl)[ii, jj]
                dk = np.abs(d[k][m] - r)
                acc[k] += w * dk.sum()
                if k == "rho":
                    if lv == lmax:
                        accf += w * dk.sum()
                    else:
                        accc += w * dk.sum()
        rel = acc["rho"] / np.abs(gref["rho"]).mean()
        print("%-22s %5s %11.4e %11.4e %11.4e %9.3e %11.4e %11.4e" % (
            os.path.basename(path)[:22], "leaf", acc["rho"], acc["u"], acc["v"], rel, accf, accc))




if __name__ == "__main__":
    main()
