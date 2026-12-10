#!/usr/bin/env python3
# Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang; SPDX-License-Identifier: GPL-3.0-or-later
"""Density differences from a uniform same-scheme reference (not total errors).
Usage: python inviscid_errors.py --case riemann|dmr --ref UNIFORM.bin ARM.bin ...
Prints leafwise L1 and the finest-reference-grid piecewise-constant L1 separately.
For DMR, also separates the window 2<=x<=2.9, 0<=y<=0.6 by overlap area.
"""
import argparse
import json
import numpy as np
from leaf_io import read_dump


def errors(ref, arm, lx, ly, dmr=False):
    if len(np.unique(ref['lev'])) != 1:
        raise ValueError('Reference must be uniform')
    if not np.isclose(ref['t'], arm['t'], rtol=1e-12, atol=1e-14):
        raise ValueError('Reference and arm times differ')
    hr = ref['lbox'] / 2.0 ** int(ref['lev'][0])
    nx, ny = round(lx / hr), round(ly / hr)
    grid = np.full((nx, ny), np.nan)
    grid[ref['i'], ref['j']] = ref['rho']
    if not np.isfinite(grid).all():
        raise ValueError('Reference does not tile the domain')
    norm = np.abs(grid).mean()
    total = common = outside = window = 0.0
    for level in np.unique(arm['lev']):
        h = arm['lbox'] / 2.0 ** int(level)
        n, m = round(lx / h), round(ly / h)
        f = round(h / hr)
        if f < 1 or n * f != nx or m * f != ny or not np.isclose(f*hr,h):
            raise ValueError('Reference must resolve each leaf with an integer cell ratio')
        select = arm['lev'] == level
        i, j, rho = arm['i'][select], arm['j'][select], arm['rho'][select]
        coarse = grid.reshape(n, f, m, f).mean(axis=(1, 3))
        contribution = np.abs(rho - coarse[i, j]) / (n * m)
        total += contribution.sum()
        for a in range(f):
            for b in range(f):
                common += np.abs(rho - grid[i*f+a, j*f+b]).sum() / (nx * ny)
        if dmr:
            ox = np.maximum(0.0, np.minimum((i+1)*h, 2.9) - np.maximum(i*h, 2.0))
            oy = np.maximum(0.0, np.minimum((j+1)*h, 0.6) - np.maximum(j*h, 0.0))
            fraction = ox * oy / (h*h)
            window += (contribution * fraction).sum()
            outside += (contribution * (1.0-fraction)).sum()
    result = dict(leaf_L1=float(total), leaf_relative_L1=float(total/norm),
                  common_grid_L1=float(common), common_grid_relative_L1=float(common/norm))
    if dmr:
        result.update(window_contribution_relative=float(window/norm),
                      outside_contribution_relative=float(outside/norm))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', required=True, choices=['riemann', 'dmr'])
    p.add_argument('--ref', required=True)
    p.add_argument('arms', nargs='+')
    a = p.parse_args()
    ref = read_dump(a.ref)
    for path in a.arms:
        print(json.dumps(dict(file=path, **errors(ref, read_dump(path), 4.0 if a.case=='dmr' else 1.0, 1.0, a.case=='dmr'))))




if __name__ == "__main__":
    main()
