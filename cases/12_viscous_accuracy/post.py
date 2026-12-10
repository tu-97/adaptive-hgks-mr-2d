#!/usr/bin/env python3
# Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang; SPDX-License-Identifier: GPL-3.0-or-later
"""Shear-wave convergence (both regimes): errors of every run against the conservatively restricted uniform 640 run
of the same regime, orders between successive N, and the incompressible decay for reference. Also the differences
between successive grids of each series, |q_N - R(q_2N)|, which need no reference solution.
Usage: python3 post.py [--out out] [--regime layer tube]"""
import argparse
import csv
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'post'))
from leaf_io import read_dump

GAMMA, MU, FINAL, REF_N = 1.4, 0.002, 2.0, 640
REGIMES = {'layer': (0.1, 1.0), 'tube': (0.02, 2.0)}   # regime: (U0, rho0), as in the solver
REGIME, U0, NU = 'layer', 0.1, MU
SERIES = {'uniform': (20, 40, 80, 160, 320, 640),
          'twolevel': (40, 80, 160, 320, 640)}
FIELDS = ('rho', 'u', 'v', 'p')


def conserved(primitive):
    rho, u, v, p = primitive.T
    return np.column_stack((rho, rho*u, rho*v,
                            p/(GAMMA-1) + 0.5*rho*(u*u+v*v)))


def primitives(q):
    rho, mx, my, energy = q.T
    return np.column_stack((rho, mx/rho, my/rho,
                            (GAMMA-1)*(energy-0.5*(mx*mx+my*my)/rho)))


def read_run(out, series, n):
    stem = out / f'{REGIME}_{series}_{n}'
    path = stem.with_suffix('.bin')
    with path.open('rb') as fh:
        header = fh.read(40)
    if len(header) != 40 or header[:8] != b'SAMLEAF1':
        raise ValueError(f'{path}: invalid leaf header')
    version, count, _, _ = struct.unpack_from('<iiii', header, 8)
    if version != 1 or count <= 0 or path.stat().st_size != 40+28*count:
        raise ValueError(f'{path}: invalid version, count or file length')
    d = read_dump(path)
    raw = stem.with_suffix('.uv').read_bytes()
    if (len(raw) != 12+16*count or raw[:8] != b'SAMLEAFV'
            or struct.unpack_from('<i', raw, 8)[0] != count):
        raise ValueError(f'{stem}.uv: invalid companion header/count/length')
    # The companion stores all u values, then all v values, in leaf order.
    uv = np.frombuffer(raw, dtype='<f8', count=2*count, offset=12).reshape(2, count)
    p = np.column_stack((d['rho'], uv[0], uv[1], d['prs']))
    if not np.isfinite(p).all() or np.any(p[:, (0, 3)] <= 0):
        raise ValueError(f'{stem}: non-finite or non-positive state')
    meta = json.loads(stem.with_suffix('.json').read_text())
    two = series == 'twolevel'
    if (meta.get('case') != 'shear_wave' or meta.get('regime') != REGIME or meta.get('blowup')
            or meta.get('mu') != MU or meta.get('prandtl') != 0.73
            or meta.get('g0_center') != '5th' or meta.get('adapt') != 0
            or meta.get('two_level') != int(two) or meta.get('nlev') != int(two)
            or len(meta.get('runs', [])) != 1):
        raise ValueError(f'{stem}: metadata does not match the prescribed case')
    r = meta['runs'][0]
    if (r['ncells'] != n or r['n_leaves'] != count or r['steps'] <= 0
            or not math.isclose(r['h_fine'], 1/n, rel_tol=1e-12)
            or not math.isclose(r['t_final'], FINAL, rel_tol=0, abs_tol=1e-12)
            or not math.isclose(d['t'], FINAL, rel_tol=0, abs_tol=1e-12)):
        raise ValueError(f'{stem}: incomplete run or inconsistent grid/time metadata')

    # Lbox in SAMLEAF1 is the mesh scaling factor, not the physical box length.
    if (not math.isfinite(d['lbox']) or d['lbox'] <= 0
            or np.any(d['lev'] < 0) or np.any(d['lev'] > 30)):
        raise ValueError(f'{stem}: invalid mesh scale/levels')
    h = d['lbox'] * np.exp2(-d['lev'].astype(float))
    coords = np.column_stack((d['i']*h, d['j']*h, h)) * REF_N
    rounded = np.rint(coords)
    if not np.allclose(coords, rounded, rtol=0, atol=1e-9):
        raise ValueError(f'{stem}: leaves do not align with the reference grid')
    ix, iy, width = rounded.astype(np.int64).T
    if (np.any(width <= 0) or np.any(ix < 0) or np.any(iy < 0)
            or np.any(ix+width > REF_N) or np.any(iy+width > REF_N)
            or np.any(ix % width) or np.any(iy % width)):
        raise ValueError(f'{stem}: invalid leaf extents')
    fine_width = REF_N // n
    expected = np.where(ix < REF_N//2, 2*fine_width, fine_width) if two else fine_width
    if np.any(width != expected):
        raise ValueError(f'{stem}: expected coarse left half and fine right half' if two
                         else f'{stem}: expected a uniform grid')
    if two and np.any((ix < REF_N//2) & (ix+width > REF_N//2)):
        raise ValueError(f'{stem}: leaf crosses x=0.5')
    # Validate a complete, non-overlapping tiling independently of leaf order.
    cover = np.zeros((REF_N+1, REF_N+1), dtype=np.int32)
    for x, y, sign in ((ix, iy, 1), (ix+width, iy, -1),
                       (ix, iy+width, -1), (ix+width, iy+width, 1)):
        np.add.at(cover, (y, x), sign)
    cover = cover.cumsum(axis=0).cumsum(axis=1)
    if not np.all(cover[:-1, :-1] == 1):
        raise ValueError(f'{stem}: overlapping or missing leaves')
    return dict(name=stem.name, series=series, n=n, p=p, h=h, ix=ix, iy=iy,
                width=width, steps=r['steps'], wall_s=r['wall_s'])


def restrict(grid, run):
    """Average each reference block onto a leaf; grid is indexed [y, x, field]."""
    values = np.empty_like(run['p'])
    for width in np.unique(run['width']):
        m = REF_N // width
        blocks = grid.reshape(m, width, m, width, 4).mean(axis=(1, 3))
        take = run['width'] == width
        values[take] = blocks[run['iy'][take]//width, run['ix'][take]//width]
    return values


def norms(error, area):
    error = np.abs(error)
    return float(np.sum(error*area)/np.sum(area)), float(np.max(error))


def order(previous, current, ratio):
    if previous <= 0 or current <= 0:
        return ''
    return math.log(previous/current)/math.log(ratio)


def fine_conserved(run):
    """Conserved variables of a run on the REF_N x REF_N grid, constant over each leaf; indexed [y, x, field]."""
    grid = np.full((REF_N, REF_N, 4), np.nan)
    q = conserved(run['p'])
    for width in np.unique(run['width']):
        m = REF_N // width
        coarse = np.full((m, m, 4), np.nan)
        take = run['width'] == width
        coarse[run['iy'][take]//width, run['ix'][take]//width] = q[take]
        up = np.repeat(np.repeat(coarse, width, axis=0), width, axis=1)
        fill = ~np.isnan(up[..., 0])
        grid[fill] = up[fill]
    return grid


def successive(runs, out):
    """L1 differences between each run and the next finer run of its series, restricted to the coarser leaves."""
    by = {(r['series'], r['n']): r for r in runs}
    rows = []
    for series, ns in SERIES.items():
        prev = None
        for n in ns:
            if (series, 2*n) not in by:
                continue
            run = by[series, n]
            area = run['h']**2
            target = primitives(restrict(fine_conserved(by[series, 2*n]), run))
            row = dict(series=series, N=n, N_fine=2*n)
            for k, field in enumerate(FIELDS):
                diff = norms(run['p'][:, k]-target[:, k], area)[0]
                row[f'{field}_l1_diff'] = diff
                row[f'{field}_order'] = '' if prev is None else order(prev[f'{field}_l1_diff'], diff, 2)
            rows.append(row)
            prev = row
    with (out/f'successive_{REGIME}.csv').open('w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['series']:8s} |q_{row['N']} - R(q_{row['N_fine']})|: " + '; '.join(
            f"{f}={row[f + '_l1_diff']:.3e}" + ('' if row[f + '_order'] == '' else f" ({row[f + '_order']:.2f})")
            for f in FIELDS))


def report(out):
    runs = [read_run(out, series, n) for series, ns in SERIES.items() for n in ns]
    reference = next(r for r in runs if r['series'] == 'uniform' and r['n'] == REF_N)
    grid_p = np.empty((REF_N, REF_N, 4))
    grid_p[reference['iy'], reference['ix']] = reference['p']
    grid_q = conserved(grid_p.reshape(-1, 4)).reshape(grid_p.shape)
    rows = []
    previous = {}
    for run in runs:
        is_ref = run is reference
        area = run['h']**2
        row = dict(name=run['name'], series=run['series'], N=run['n'],
                   reference=int(is_ref), leaves=len(area), steps=run['steps'],
                   t=FINAL, wall_s=run['wall_s'])
        if not is_ref:
            target = primitives(restrict(grid_q, run))
            raw_target = restrict(grid_p, run)
        for k, field in enumerate(FIELDS):
            errors = ('', '') if is_ref else norms(run['p'][:, k]-target[:, k], area)
            raw_errors = ('', '') if is_ref else norms(run['p'][:, k]-raw_target[:, k], area)
            for norm, err, raw_err in zip(('l1', 'linf'), errors, raw_errors):
                key = f'{field}_{norm}'
                row[key] = err
                row[key+'_order'] = ''
                if run['series'] in previous and not is_ref:
                    old = previous[run['series']]
                    row[key+'_order'] = order(old[key], err, run['n']/old['N'])
                # Diagnostic only: averaging stored primitives is not conservative restriction.
                row['primitive_average_'+key] = raw_err
        xc = (run['ix']+0.5*run['width'])/REF_N
        yc = (run['iy']+0.5*run['width'])/REF_N
        exact_u = (U0/math.sqrt(2) * np.exp(-8*math.pi**2*NU*FINAL)
                   * np.sin(2*math.pi*(xc+yc)) * np.sinc(run['h'])**2)
        row['u_incompressible_l1'], row['u_incompressible_linf'] = norms(
            run['p'][:, 1]-exact_u, area)
        rows.append(row)
        if not is_ref:
            previous[run['series']] = row

    with (out/f'summary_{REGIME}.csv').open('w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row['name'], '(reference)' if row['reference'] else '')
        if not row['reference']:
            for field in FIELDS:
                parts = []
                for norm in ('l1', 'linf'):
                    key = f'{field}_{norm}'
                    rate = row[key+'_order']
                    parts.append(f'{norm}={row[key]:.6e}, order='+
                                 ('--' if rate == '' else f'{rate:.3f}'))
                print(f'  {field}: '+ '; '.join(parts))
        print(f"  u vs incompressible: L1={row['u_incompressible_l1']:.6e}, "
              f"Linf={row['u_incompressible_linf']:.6e}")
    plot(rows, out)
    successive(runs, out)
    return rows


def plot(rows, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(15, 7), sharex=True)
    for j, field in enumerate(FIELDS):
        for i, norm in enumerate(('l1', 'linf')):
            ax = axes[i, j]
            key = f'{field}_{norm}'
            for series, marker in (('uniform', 'o'), ('twolevel', 's')):
                selected = [r for r in rows if r['series'] == series and not r['reference']]
                ns = np.array([r['N'] for r in selected])
                es = np.array([r[key] for r in selected])
                positive = es > 0
                ax.loglog(ns[positive], es[positive], marker+'-', label=series)
            anchors = [r for r in rows if r['series'] == 'uniform'
                       and not r['reference'] and r[key] > 0]
            if anchors:
                anchor = anchors[len(anchors)//2]
                x = np.array([20., 640.])
                for rate, style in ((4, '--'), (5, ':')):
                    ax.loglog(x, anchor[key]*(x/anchor['N'])**(-rate),
                              style, color='0.5', label=f'slope -{rate}')
            ax.set_title(f'{field}: {norm.upper()}')
            ax.set_ylabel('absolute error')
            ax.grid(True, which='both', alpha=0.25)
            if i == 1:
                ax.set_xlabel('N (finest cells per direction)')
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f'Shear wave, regime {REGIME}, t=2: uniform 640 reference, conserved-cell restriction')
    fig.tight_layout()
    fig.savefig(out/f'convergence_{REGIME}.png', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE/'out', help='directory of completed outputs')
    parser.add_argument('--regime', nargs='+', default=list(REGIMES), choices=list(REGIMES))
    args = parser.parse_args()
    global REGIME, U0, NU
    try:
        for REGIME in args.regime:
            U0, rho0 = REGIMES[REGIME]
            NU = MU/rho0
            print(f'== regime {REGIME}')
            report(args.out)
    except (OSError, ValueError, KeyError, struct.error) as exc:
        parser.exit(1, f'post.py: {exc}\n')


if __name__ == '__main__':
    main()
