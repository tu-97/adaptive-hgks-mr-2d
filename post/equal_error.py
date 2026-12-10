#!/usr/bin/env python3
# Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang; SPDX-License-Identifier: GPL-3.0-or-later
"""Equal-error readings of Sect. 4.5 and Table 7.

For one flow and one Löhner configuration, the Löhner runs are first reduced to their Pareto front in
(cost, error): a run is dropped when another run with a smaller or equal cost reaches a smaller error.
Along the front the error decreases as the cost increases, so at most one pair of neighbouring front points
brackets a given error e. The Löhner cost N_L(e) is interpolated linearly in log-log coordinates between
them; errors outside the range of the front are not extrapolated (a dash in Table 7). For the MR run with
tolerance eps_i, adaptation error e_i and cost N_MR,i the reading is R_i = N_L(e_i) / N_MR,i. Table 7
lists the individual equal-error readings across tolerances for each configuration.

The cost is the mean number of leaves per step (cumulative cell updates divided by the number of steps)
or the core-hours. The front is built for the cost that is being read.

Library use: pareto(), at_error(), readings(), geomean().
Command line: python3 equal_error.py METRICS.csv [--error COLUMN] [--cost COLUMN]
reads a metrics CSV written by case_post.py (columns name, criterion, variant, param, finest_cells and the
error/cost columns) and prints the readings of every Löhner variant against the MR runs on the same grid.
"""
import argparse
import csv
import math


def pareto(points):
    """points: (error, cost) pairs. Returns the Pareto front sorted by increasing cost."""
    front = []
    for e, c in sorted(points, key=lambda p: (p[1], p[0])):
        if not front or e < front[-1][0]:
            front.append((e, c))
    return front


def at_error(points, e):
    """Löhner cost at error e by log-log interpolation along the Pareto front; None outside its range."""
    front = pareto(points)
    for (e1, c1), (e2, c2) in zip(front, front[1:]):
        if e2 <= e <= e1:
            t = (math.log(e) - math.log(e1)) / (math.log(e2) - math.log(e1))
            return math.exp(math.log(c1) + t * (math.log(c2) - math.log(c1)))
    if len(front) == 1 and front[0][0] == e:
        return front[0][1]
    return None


def readings(mr, lohner, error='adapt_err', cost='mean_leaves'):
    """mr, lohner: lists of dicts with numeric error/cost entries and 'param'.
    Returns [(mr_param, R or None)] in the order of decreasing MR tolerance."""
    points = [(r[error], r[cost]) for r in lohner if r[error] > 0 and r[cost] > 0]
    out = []
    for m in sorted(mr, key=lambda r: -float(r['param'])):
        c = at_error(points, m[error])
        out.append((m['param'], None if c is None else c / m[cost]))
    return out


def geomean(values):
    v = [x for x in values if x is not None]
    return math.exp(sum(map(math.log, v)) / len(v)) if v else None


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('metrics')
    p.add_argument('--error', default='adapt_err')
    p.add_argument('--cost', default='mean_leaves')
    a = p.parse_args()
    rows = [r for r in csv.DictReader(l for l in open(a.metrics) if not l.startswith('#'))]
    for r in rows:
        for k in (a.error, a.cost):
            r[k] = float(r[k]) if r.get(k) not in (None, '') else float('nan')
    for grid in sorted({r['finest_cells'] for r in rows}, key=int):
        mr = [r for r in rows if r['criterion'] == 'mr' and r['finest_cells'] == grid]
        for variant in sorted({r['variant'] for r in rows if r['criterion'] == 'lohner' and r['finest_cells'] == grid}):
            lo = [r for r in rows if r['criterion'] == 'lohner' and r['variant'] == variant and r['finest_cells'] == grid]
            if not mr or not lo:
                continue
            front = pareto([(r[a.error], r[a.cost]) for r in lo])
            print('finest %s, Löhner %s: %d runs, Pareto front %s' % (
                grid, variant, len(lo), ' '.join('(%.4g, %.4g)' % pt for pt in front)))
            res = readings(mr, lo, a.error, a.cost)
            for eps, ratio in res:
                print('  MR eps %-6s  %s' % (eps, '—' if ratio is None else '%.3f' % ratio))
            gm = geomean([x for _, x in res])
            print('  geometric mean %s' % ('—' if gm is None else '%.3f' % gm))


if __name__ == '__main__':
    main()
