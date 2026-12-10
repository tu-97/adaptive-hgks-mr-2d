#!/usr/bin/env python3
# Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang; SPDX-License-Identifier: GPL-3.0-or-later
"""Recompute Tables 2-7 of the paper and the numbers quoted from them in Sects. 3.2-4.7 and the Conclusions.

usage: python3 post/paper_tables.py [--runs DIR] [--refs DIR] [--only 2,3,4,5,6,7,4.3,4.5,4.7,ref] [--csv FILE]

  --runs DIR  folder with one subfolder per case (03_riemann, 04_double_mach, ...) holding the run outputs
              <input stem>.bin/.uv/.json/.log; default: cases/<case>/out of this package. The archived outputs
              of the paper (see data/README.md) use this layout.
  --refs DIR  folder with the OpenCFD-SC reference solutions re200_n3201/ and re1000_n6401/ (raw node files
              OCFD2d-*.dat + OCFD2d-grid.dat; re200_n3201 may instead hold ruler_cells.npz); the section ref also
              needs re200_n801/, re200_n1601/, re1000_n1601/, re1000_n3201/; default: data/.
  --only      comma-separated subset: 2-7 (tables), 4.3 (Re = 1000 study), 4.5 (indicator comparison),
              4.7 (strong scaling), ref (self-convergence of the OpenCFD-SC references, reference_convergence.py)
  --csv       write every item as section, item, value printed here, value printed in the paper, agreement

Every item is printed with the precision of the paper and compared with the printed value. Which runs enter
each number is fixed by the input files of cases/*/inputs:
  Table 2   01_vortex_accuracy, L1 errors of the run records
  Table 3   02_conservation; shock-tube Ea with M = domain area against shock_tube_uniform_400
  Table 4   03_riemann (L1 difference over the cells of uniform_1600, each leaf extended piecewise
            constant) and 04_double_mach (Eq. (15), relative), 32 OpenMP threads each;
            the double-Mach run with limiters is compared with limited_uniform_1920 (same limiters and CFL).
  Table 5   04_double_mach/*_lb10 (32 MPI processes, leaves redistributed every 10 adaptations) against
            limited_uniform_1920; window 2 <= x <= 2.9, y <= 0.6.
  Table 6   05_shock_tube_re200 (Ea against uniform_800, Et against the OpenCFD-SC 3201-node solution,
            tensor Simpson onto 1600 x 800 cells) and 07_double_shear_layer (Ea against uniform_512,
            Et against uniform_1024, x velocity U).
  Table 7   Pareto-front readings (equal_error.py) of the adaptation error against the mean leaves per step:
            08_indicator_comparison for Re = 200 and the shear layer (Löhner and MR runs on the same node,
            32 MPI processes), 06_shock_tube_re1000 *_mpi32 runs for Re = 1000 on 800 x 400 and 1600 x 800
            (Ea against uniform_800_omp32 and uniform_1600_mpi64).
  Sect. 4.3 Re = 1000 total errors against the OpenCFD-SC 6401-node solution, four-point node rule onto
            6400 x 3200 cells; the speedup of mr_800_eps1e-4_omp32 over uniform_800_omp32.
Speedups in Tables 4 and 6 are ratios of wall-clock times (Table 4) or core-hours (Table 6) of runs on the same
hardware; they are recomputed from the archived records, not from new runs.
"""
import argparse
import csv
import math
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import equal_error as EQ  # noqa: E402
import inviscid_errors as IE  # noqa: E402
import leaf_errors as LE  # noqa: E402
from leaf_io import read_dump  # noqa: E402
from run_records import record  # noqa: E402

PKG = Path(__file__).resolve().parents[1]
TOLS = ['1e-3', '3e-4', '1e-4', '3e-5', '1e-5']
DASH = '—'


# ---------------------------------------------------------------- formatting like the printed paper values
def _decimals(s):
    m = re.search(r'\.(\d+)', s)
    return len(m.group(1)) if m else 0


def like(value, paper):
    """Format value with the precision of the printed paper string."""
    if value is None:
        return DASH
    if paper in (DASH, ''):
        return '%.4g' % value
    if paper == '0':
        return '0' if value == 0 else '%.2e' % value
    if 'e' in paper:
        return '%.*e' % (_decimals(paper.split('e')[0]), value)
    if paper.endswith('%'):
        return '%.*f %%' % (_decimals(paper), value)
    if ',' in paper or (paper.isdigit() and len(paper) > 3):
        return '{:,}'.format(int(round(value)))
    return '%.*f' % (_decimals(paper), value)


def like_range(lo, hi, paper):
    """paper: 'a–b' (en dash), optionally with a common suffix such as ' %' or 'e-03'."""
    a, b = paper.split('–')
    return like(lo, a if not b.endswith('%') else a + ' %').replace(' %', '') + '–' + like(hi, b)


ITEMS = []


def item(section, name, computed, paper, ok=None):
    """ok=None: agreement means the same printed string; otherwise the caller decides (approximate wording)."""
    ok = computed == paper if ok is None else ok
    ITEMS.append((section, name, computed, paper, 'yes' if ok else 'NO'))
    print('  %-58s %-16s paper %-16s %s' % (name, computed, paper, '' if ok else '<-- differs'))


# ---------------------------------------------------------------- data access
class Data:
    def __init__(self, runs, refs):
        self.runs, self.refs = runs, refs
        self._rec, self._dump, self._cache = {}, {}, {}

    def out(self, case):
        return (Path(self.runs) / case) if self.runs else PKG / 'cases' / case / 'out'

    def rec(self, case, stem):
        k = (case, stem)
        if k not in self._rec:
            self._rec[k] = record(self.out(case), stem)
        return self._rec[k]

    def rec_json(self, case, stem):
        from run_records import load_json
        return load_json(self.out(case) / (stem + '.json'))['runs'][0]

    def dump(self, case, stem):
        k = (case, stem)
        if k not in self._dump:
            self._dump[k] = LE.load(self.out(case) / (stem + '.bin'))
        return self._dump[k]

    def cached(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]


def inputs(case):
    """{stem: {key: value}} of the package inputs of a case."""
    res = {}
    for p in sorted((PKG / 'cases' / case / 'inputs').glob('*.in')):
        if p.stem == 'quick':
            continue
        v = {}
        for line in p.read_text().splitlines():
            line = line.split('#', 1)[0].strip()
            if line:
                k, x = line.split('=', 1)
                v[k.strip()] = x.strip()
        res[p.stem] = v
    return res


def variant(v):
    if v['criterion'] != 'lohner':
        return ''
    if v.get('buffer_cells', '2') == '0':
        return 'no buffer'
    return 'averaged' if v.get('lohner_variables') == 'ruvp' else 'single'


def tol_key(x):
    return '%g' % float(x) if 'e' not in x else x.replace('e-0', 'e-')



# ---------------------------------------------------------------- Tables 2 and 3, Sect. 4.7
def table2(D):
    print('\nTable 2  observed density L1 orders on successive grid pairs (N/2, N)')
    C = '01_vortex_accuracy'
    paper = [('Smooth, uniform, 2 points, CFL 0.5', 'smooth_gauss2_cfl0.5_uniform_%d', '4.94 4.85 4.61 4.29 4.10'),
             ('Smooth, two-level, 2 points, CFL 0.5', 'smooth_gauss2_cfl0.5_twolevel_%d', '4.97 4.98 4.95 4.83 4.56'),
             ('Smooth, uniform, 3 points, CFL 0.5', 'smooth_gauss3_cfl0.5_uniform_%d', '4.98 4.97 4.90 4.70 4.30'),
             ('Smooth, uniform, 3 points, CFL 0.25', 'smooth_gauss3_cfl0.25_uniform_%d', '4.99 5.00 5.00 5.00 4.64'),
             ('Smooth, two-level, 3 points, CFL 0.25', 'smooth_gauss3_cfl0.25_twolevel_%d', '4.96 4.99 5.00 5.00 5.00'),
             ('Smooth, adaptive, 2 points, CFL 0.5', 'transport_series2_%d', '— 4.96 5.05 1.41 —'),
             ('Vortex, uniform, smooth-flow flux', 'vortex_smooth_uniform_%d', '— — 4.59 4.92 4.99'),
             ('Vortex, adaptive, smooth-flow flux', 'vortex_smooth_mr_%d_eps*', '— — 4.59 4.83 4.91'),
             ('Vortex, uniform, flux for shocks', 'vortex_prod_uniform_%d', '— — 3.27 3.12 3.04')]
    stems = set(inputs(C))
    def stem(pattern, n):
        if '*' not in pattern:
            s = pattern % n
            return s if s in stems else None
        pre = pattern.split('*')[0] % n
        hit = [s for s in stems if s.startswith(pre)]
        return hit[0] if hit else None
    for label, pattern, cells in paper:
        for (n0, n1), p in zip(((20, 40), (40, 80), (80, 160), (160, 320), (320, 640)), cells.split()):
            a, b = stem(pattern, n0), stem(pattern, n1)
            if p == DASH:
                continue
            e0, e1 = D.rec_json(C, a)['l1'], D.rec_json(C, b)['l1']
            item('Table 2', '%s, %d-%d' % (label, n0, n1), like(math.log(e0 / e1) / math.log(n1 / n0), p), p)


def table3(D):
    print('\nTable 3  ablation of the coarse-fine correction')
    C = '02_conservation'
    u400 = LE.uniform_density(D.out(C) / 'shock_tube_uniform_400.bin')
    paper = [('full (A)', 0, '2.718e-08', '4.949', '6.2e-14', '7.4e-14', '6.84e-03'),
             ('flux only (B)', 1, '2.738e-08', '4.947', '6.4e-07', '2.8e-05', '7.99e-03'),
             ('first stage only (C)', 2, '2.731e-08', '4.948', '4.3e-07', '1.5e-05', '7.35e-03'),
             ('none (D)', 3, '2.623e-08', '4.997', '1.8e-06', '3.9e-05', '9.14e-03')]
    ea, res = {}, {}
    for label, k, p_l1, p_o, p_sr, p_tr, p_ea in paper:
        j = {n: D.rec_json(C, 'transport_correction%d_%d' % (k, n)) for n in (20, 40, 80, 160)}
        item('Table 3', label + ': smooth L1 (N = 160)', like(j[160]['l1'], p_l1), p_l1)
        item('Table 3', label + ': smooth order (80, 160)', like(math.log(j[80]['l1'] / j[160]['l1']) / math.log(2), p_o), p_o)
        item('Table 3', label + ': smooth residual', like(max(max(abs(x) for x in r['cons_rel_l1']) for r in j.values()), p_sr), p_sr)
        st = 'shock_tube_correction%d_400' % k
        res[k] = D.rec_json(C, st)['cons_rel_l1']
        item('Table 3', label + ': shock-tube residual', like(max(abs(x) for x in res[k]), p_tr), p_tr)
        ea[k] = LE.adaptation_error(D.dump(C, st), u400, relative=False)
        item('Table 3', label + ': shock-tube Ea', like(ea[k], p_ea), p_ea)
    item('Sect. 3.3', 'Ea increase of C, B, D over A', ', '.join('%.0f %%' % (100 * (ea[k] / ea[0] - 1)) for k in (2, 1, 3)), '7 %, 17 %, 34 %')
    item('Sect. 3.3', 'energy residual of B and D', like(abs(res[1][3]), '2.8e-05') + ', ' + like(abs(res[3][3]), '5.5e-06'), '2.8e-05, 5.5e-06')
    j4 = D.rec_json(C, 'shock_tube_correction4_400')['cons_rel_l1']
    item('Sect. 3.3', 'omitting only the F(W*) correction: same residuals as A', 'same' if j4 == res[0] else 'different', 'same')


def sect47(D):
    print('\nSect. 4.7  strong scaling of the adaptive shear layer')
    C = '09_parallel_scaling'
    w = {s: D.rec(C, s)['wall_s'] for s in inputs(C)}
    t1 = w['mpi1_load_balance10']
    item('Sect. 4.7', 'parallel efficiency on 32 processes', like(100 * t1 / (32 * w['mpi32_load_balance10']), '66.9 %'), '66.9 %')
    item('Sect. 4.7', 'parallel efficiency on 64 processes', like(100 * t1 / (64 * w['mpi64_load_balance10']), '45.8 %'), '45.8 %')
    item('Sect. 4.7', '128 processes: no further speedup over 64', 'yes' if w['mpi128_load_balance10'] >= w['mpi64_load_balance10'] else 'no', 'yes')
    item('Sect. 4.7', '32 processes without load balancing: runtime factor', like(w['mpi32_load_balance0'] / w['mpi32_load_balance10'], '3.2'), '3.2')


# ---------------------------------------------------------------- Table 4
def table4(D):
    print('\nTable 4  inviscid cases, 32 OpenMP threads')
    R, M = '03_riemann', '04_double_mach'
    rref = read_dump(D.out(R) / 'uniform_1600.bin')
    paper = [  # label, case, stem, uniform run (updates, speedup), difference reference, leaves, updates, wall, speedup, diff
        ('Riemann, 800^2, uniform', R, 'uniform_800', 'uniform_800', 'uniform_1600', '640,000', '100 %', '4,313', '1', '1.90e-02'),
        ('Riemann, 800^2, eps = 1e-4', R, 'mr_800_eps1e-4', 'uniform_800', 'uniform_1600', '321,949', '26.6 %', '1,386', '3.11', '1.73e-02'),
        ('Riemann, 800^2, eps = 3e-5', R, 'mr_800_eps3e-5', 'uniform_800', 'uniform_1600', '396,277', '33.0 %', '1,632', '2.64', '1.68e-02'),
        ('Riemann, 800^2, eps = 1e-5', R, 'mr_800_eps1e-5', 'uniform_800', 'uniform_1600', '433,120', '38.6 %', '1,821', '2.37', '1.77e-02'),
        ('Riemann, 800^2, eps = 1e-4, limiters, CFL 0.25', R, 'limited_mr_800_eps1e-4', 'uniform_800', 'uniform_1600', '321,568', DASH, '3,399', '1.27', '1.67e-02'),
        ('Double Mach, 960 x 240, uniform', M, 'uniform_960', 'uniform_960', 'uniform_960', '230,400', '100 %', '1,008', '1', '0'),
        ('Double Mach, 960 x 240, eps = 1e-4', M, 'mr_960_eps1e-4', 'uniform_960', 'uniform_960', '66,468', '19.3 %', '310', '3.26', '1.1e-03'),
        ('Double Mach, 1920 x 480, uniform', M, 'uniform_1920', 'uniform_1920', 'uniform_1920', '921,600', '100 %', '7,785', '1', '0'),
        ('Double Mach, 1920 x 480, eps = 1e-4', M, 'mr_1920_eps1e-4', 'uniform_1920', 'uniform_1920', '169,278', '11.5 %', '1,660', '4.69', '3.2e-03'),
        ('Double Mach, 1920 x 480, eps = 1e-4, limiters, CFL 0.25', M, 'limited_mr_1920_eps1e-4', 'uniform_1920', 'limited_uniform_1920', '172,164', DASH, '3,840', '2.03', '1.9e-03'),
    ]
    refs = {}
    for label, case, stem, uni, dref, p_lv, p_up, p_w, p_s, p_d in paper:
        r, u = D.rec(case, stem), D.rec(case, uni)
        if case == R:   # L1 over the 1600^2 reference cells, each leaf extended piecewise constant (absolute)
            diff = IE.errors(rref, read_dump(r['path']), 1.0, 1.0, False)['common_grid_L1']
        else:           # Eq. (15), relative, against the uniform run on the same grid with the same settings
            if dref not in refs:
                refs[dref] = read_dump(D.out(case) / (dref + '.bin'))
            diff = IE.errors(refs[dref], read_dump(r['path']), 4.0, 1.0, True)['leaf_relative_L1']
        print(' ', label)
        item('Table 4', label + ': leaves', like(r['leaves'], p_lv), p_lv)
        item('Table 4', label + ': updates', DASH if p_up == DASH else like(100 * r['updates'] / u['updates'], p_up), p_up)
        item('Table 4', label + ': wall-clock (s)', like(r['wall_s'], p_w), p_w)
        item('Table 4', label + ': speedup', '1' if stem == uni else like(u['wall_s'] / r['wall_s'], p_s), p_s)
        item('Table 4', label + ': difference', like(diff, p_d), p_d)
        if r['cores'] != 32 and case == M:
            print('    note: %s used %d cores' % (stem, r['cores']))
    # quoted in Sect. 4.2
    e960 = IE.errors(refs['uniform_1920'], read_dump(D.out(M) / 'uniform_960.bin'), 4.0, 1.0, True)
    e1920 = IE.errors(refs['uniform_1920'], read_dump(D.out(M) / 'mr_1920_eps1e-4.bin'), 4.0, 1.0, True)
    item('Sect. 4.2', 'uniform 960 x 240 against uniform 1920 x 480', like(e960['leaf_relative_L1'], '3.8e-03'), '3.8e-03')
    item('Sect. 4.2', 'share of the eps = 1e-4 difference inside the window',
         like(100 * e1920['window_contribution_relative'] / e1920['leaf_relative_L1'], '92 %'), '92 %')


# ---------------------------------------------------------------- Table 5
def table5(D):
    print('\nTable 5  refinement indicators, double Mach reflection, 32 MPI processes, load balancing')
    M = '04_double_mach'
    ref = read_dump(D.out(M) / 'limited_uniform_1920.bin')
    paper = [('Harten MR, eps = 1e-4', 'limited_mr_1920_eps1e-4_lb10', '172,164', '3,131', '1.93e-03', '2.02e-04'),
             ('Harten MR, eps = 3e-4', 'limited_mr_1920_eps3e-4_lb10', '116,223', '2,240', '1.84e-03', '1.93e-04'),
             ('Harten MR, eps = 1e-3', 'limited_mr_1920_eps1e-3_lb10', '81,837', '1,746', '1.73e-03', '1.97e-04'),
             ('Löhner, r = 0.8', 'limited_lohner_1920_r0.8_lb10', '47,688', '1,189', '3.98e-03', '1.01e-03'),
             ('Löhner, r = 0.6', 'limited_lohner_1920_r0.6_lb10', '68,493', '1,364', '1.87e-03', '2.11e-04'),
             ('Löhner, r = 0.4', 'limited_lohner_1920_r0.4_lb10', '81,684', '1,614', '1.87e-03', '1.97e-04')]
    res = {}
    for label, stem, p_lv, p_w, p_d, p_o in paper:
        r = D.rec(M, stem)
        e = IE.errors(ref, read_dump(r['path']), 4.0, 1.0, True)
        res[stem] = (r, e)
        print(' ', label, '(%d MPI processes)' % r['ranks'])
        item('Table 5', label + ': leaves', like(r['leaves'], p_lv), p_lv)
        item('Table 5', label + ': wall-clock (s)', like(r['wall_s'], p_w), p_w)
        item('Table 5', label + ': difference', like(e['leaf_relative_L1'], p_d), p_d)
        item('Table 5', label + ': difference outside window', like(e['outside_contribution_relative'], p_o), p_o)
    share = [100 * e['window_contribution_relative'] / e['leaf_relative_L1'] for s, (r, e) in res.items() if 'r0.8' not in s]
    item('Sect. 4.2', 'window share of the difference (all but r = 0.8), about', like(sum(share) / len(share), '89 %'), '89 %')
    d = [e['leaf_relative_L1'] for s, (r, e) in res.items() if 'r0.8' not in s]
    item('Sect. 4.2', 'differences of all runs but r = 0.8', like(min(d), '1.73e-03') + '–' + like(max(d), '1.93e-03'),
         '1.73e-03–1.93e-03')
    lo, mr = res['limited_lohner_1920_r0.6_lb10'], res['limited_mr_1920_eps1e-3_lb10']
    item('Sect. 4.2', 'r = 0.6 vs eps = 1e-3: fewer leaves per step', like(100 * (1 - lo[0]['mean_leaves'] / mr[0]['mean_leaves']), '14 %'), '14 %')
    item('Sect. 4.2', 'r = 0.6 vs eps = 1e-3: less wall-clock time', like(100 * (1 - lo[0]['wall_s'] / mr[0]['wall_s']), '22 %'), '22 %')
    x = 100 * (lo[1]['leaf_relative_L1'] / mr[1]['leaf_relative_L1'] - 1)
    xr = 100 * (float(like(lo[1]['leaf_relative_L1'], '1.87e-03')) / float(like(mr[1]['leaf_relative_L1'], '1.73e-03')) - 1)
    item('Sect. 4.2', 'r = 0.6 vs eps = 1e-3: larger difference (from 1.87, 1.73)', '%.1f %% (%.1f %%)' % (xr, x), '8 %',
         round(xr) == 8)
    item('Sect. 4.2', 'wall-clock per leaf update, r = 0.6 (us)', like(1e6 * lo[0]['wall_s'] / lo[0]['updates'], '3.7'), '3.7')
    item('Sect. 4.2', 'wall-clock per leaf update, eps = 1e-3 (us)', like(1e6 * mr[0]['wall_s'] / mr[0]['updates'], '4.1'), '4.1')
    item('Sect. 4.2', 'r = 0.8: difference outside the window', like(res['limited_lohner_1920_r0.8_lb10'][1]['outside_contribution_relative'], '1.0e-03'), '1.0e-03')


# ---------------------------------------------------------------- Table 6
def re200_reference(D):
    return D.cached('re200', lambda: LE.opencfd_reference(str(Path(D.refs) / 're200_n3201'))[0])


def table6(D):
    print('\nTable 6  viscous cases')
    S, H = '05_shock_tube_re200', '07_double_shear_layer'
    ref = re200_reference(D)
    u800 = LE.uniform_density(D.out(S) / 'uniform_800.bin')
    st = [('Shock tube, 800 x 400, uniform', 'uniform_800', '320,000', '100 %', '208.0', '1', '0', '1.4174e-03'),
          ('Shock tube, 800 x 400, eps = 1e-4', 'mr_800_eps1e-4', '70,760', '17.8 %', '45.4', '4.58', '1.6e-04', '1.4185e-03'),
          ('Shock tube, 800 x 400, eps = 3e-4', 'mr_800_eps3e-4', '53,162', '13.6 %', '36.7', '5.66', '3.6e-04', '1.4190e-03'),
          ('Shock tube, 1600 x 800, eps = 1e-3', 'mr_1600_eps1e-3', '70,538', DASH, '153.7', DASH, DASH, '8.15e-04'),
          ('Shock tube, 1600 x 800, eps = 1e-4', 'mr_1600_eps1e-4', '124,418', DASH, '237.8', DASH, DASH, '5.68e-04')]
    uni = D.rec(S, 'uniform_800')
    et = {}
    for label, stem, p_lv, p_up, p_ch, p_s, p_a, p_t in st:
        r, d = D.rec(S, stem), D.dump(S, stem)
        print(' ', label, '(%d cores: %d MPI x %d threads)' % (r['cores'], r['ranks'], r['threads']))
        ea = None if p_a == DASH else LE.adaptation_error(d, u800)
        et[stem] = LE.total_error(d, ref)
        item('Table 6', label + ': final leaves', like(r['leaves'], p_lv), p_lv)
        item('Table 6', label + ': updates', DASH if p_up == DASH else like(100 * r['updates'] / uni['updates'], p_up), p_up)
        item('Table 6', label + ': core-h', like(r['core_h'], p_ch), p_ch)
        item('Table 6', label + ': speedup', DASH if p_s == DASH else ('1' if stem == 'uniform_800' else like(uni['core_h'] / r['core_h'], p_s)), p_s)
        item('Table 6', label + ': Ea', DASH if ea is None else like(ea, p_a), p_a)
        item('Table 6', label + ': Et', like(et[stem], p_t), p_t)
    item('Sect. 4.3', 'Et reduction by the 1600 x 800 runs, eps = 1e-3 and 1e-4',
         like(et['uniform_800'] / et['mr_1600_eps1e-3'], '1.7') + ', ' + like(et['uniform_800'] / et['mr_1600_eps1e-4'], '2.5'), '1.7, 2.5')
    item('Sect. 4.3', 'Et of the 800 x 400 runs (all)', ', '.join(like(et[s], '1.42e-03') for s in ('uniform_800', 'mr_800_eps1e-4', 'mr_800_eps3e-4')),
         '1.42e-03, 1.42e-03, 1.42e-03')
    uu = {n: D.cached('shear_u%d' % n, lambda n=n: LE.shear_uniform_u(D.out(H) / ('uniform_%d.bin' % n))) for n in (512, 1024)}
    sh = [('Shear layer, 512^2, uniform', 'uniform_512', '262,144', '100 %', '26.5', '1', '0', '1.02e-05'),
          ('Shear layer, 256^2, uniform', 'uniform_256', '65,536', DASH, '3.33', '7.97', '2.20e-04', '2.20e-04'),
          ('Shear layer, 512^2, eps = 1e-3', 'mr_512_eps1e-3', '20,176', '7.1 %', '3.17', '8.38', '2.10e-04', '2.11e-04'),
          ('Shear layer, 512^2, eps = 1e-4', 'mr_512_eps1e-4', '44,716', '18.1 %', '6.93', '3.83', '2.94e-05', '3.29e-05'),
          ('Shear layer, 512^2, eps = 1e-5', 'mr_512_eps1e-5', '71,560', '29.9 %', '10.39', '2.55', '1.45e-06', '1.06e-05')]
    uni = D.rec(H, 'uniform_512')
    ea, et = {}, {}
    for label, stem, p_lv, p_up, p_ch, p_s, p_a, p_t in sh:
        r, d = D.rec(H, stem), D.dump(H, stem)
        print(' ', label, '(%d cores: %d MPI x %d threads)' % (r['cores'], r['ranks'], r['threads']))
        ea[stem], et[stem] = LE.shear_error(d, uu[512]), LE.shear_error(d, uu[1024])
        item('Table 6', label + ': final leaves', like(r['leaves'], p_lv), p_lv)
        item('Table 6', label + ': updates', DASH if p_up == DASH else like(100 * r['updates'] / uni['updates'], p_up), p_up)
        item('Table 6', label + ': core-h', like(r['core_h'], p_ch), p_ch)
        item('Table 6', label + ': speedup', '1' if stem == 'uniform_512' else like(uni['core_h'] / r['core_h'], p_s), p_s)
        item('Table 6', label + ': Ea', like(ea[stem], p_a), p_a)
        item('Table 6', label + ': Et', like(et[stem], p_t), p_t)
    item('Sect. 4.4', 'eps = 1e-4: total error / uniform 512^2', like(et['mr_512_eps1e-4'] / et['uniform_512'], '3.2'), '3.2')
    item('Sect. 4.4', 'eps = 1e-5: total error above uniform 512^2', like(100 * (et['mr_512_eps1e-5'] / et['uniform_512'] - 1), '3.9 %'), '3.9 %')
    item('Sect. 4.4', 'Ea(1e-4) / Ea(1e-5), about twentyfold', like(ea['mr_512_eps1e-4'] / ea['mr_512_eps1e-5'], '20'), '20')


# ---------------------------------------------------------------- Table 7 and Sects. 4.3, 4.5
def comparison_rows(D, case, grid, select, error):
    """Metric rows (criterion, variant, param, mean_leaves, core_h, wall_s, adapt_err) of the comparison runs."""
    rows = []
    for stem, v in inputs(case).items():
        if v['finest_cells'] != grid or v['criterion'] == 'uniform' or not select(stem, v):
            continue
        r = D.rec(case, stem)
        rows.append(dict(stem=stem, criterion=v['criterion'], variant=variant(v),
                         param=v.get('tolerance', v.get('lohner_threshold')), mean_leaves=r['mean_leaves'],
                         core_h=r['core_h'], wall_s=r['wall_s'], leaves=r['leaves'], ranks=r['ranks'],
                         adapt_err=error(D.dump(case, stem))))
    return rows


def reading_row(rows, var, cost='mean_leaves'):
    mr = [r for r in rows if r['criterion'] == 'mr']
    lo = [r for r in rows if r['criterion'] == 'lohner' and r['variant'] == var]
    got = dict((tol_key(p), x) for p, x in EQ.readings(mr, lo, 'adapt_err', cost))
    return [got.get(t, '') for t in TOLS]  # '' = no MR run, None = outside the Löhner range


def table7(D):
    print('\nTable 7  Löhner leaves relative to Harten MR at equal adaptation error (Pareto-front readings)')
    C, S, R1, H = '08_indicator_comparison', '05_shock_tube_re200', '06_shock_tube_re1000', '07_double_shear_layer'
    u800 = D.cached('u800', lambda: LE.uniform_density(D.out(S) / 'uniform_800.bin'))
    u800k = D.cached('u800k', lambda: LE.uniform_density(D.out(R1) / 'uniform_800_omp32.bin'))
    u1600k = D.cached('u1600k', lambda: LE.uniform_density(D.out(R1) / 'uniform_1600_mpi64.bin'))
    u512 = D.cached('shear_u512', lambda: LE.shear_uniform_u(D.out(H) / 'uniform_512.bin'))
    sets = {
        're200': comparison_rows(D, C, '800', lambda s, v: v['case'] == 'shock_tube_re200', lambda d: LE.adaptation_error(d, u800)),
        're1000_800': comparison_rows(D, R1, '800', lambda s, v: s.endswith('_mpi32'), lambda d: LE.adaptation_error(d, u800k)),
        're1000_1600': comparison_rows(D, R1, '1600', lambda s, v: s.endswith('_mpi32'), lambda d: LE.adaptation_error(d, u1600k)),
        'shear': comparison_rows(D, C, '512', lambda s, v: v['case'] == 'shear', lambda d: LE.shear_error(d, u512)),
    }
    for k, rows in sets.items():
        print('  %s: %s' % (k, ', '.join('%s %d MPI' % (r['stem'], r['ranks']) for r in rows if r['ranks'] != 32) or
                            'all %d runs on 32 MPI processes' % len(rows)))
    paper = [('Shock tube, Re = 200, 800 x 400, rho', 're200', 'single', ['2.05', '1.60', '1.31', '1.51', '']),
             ('Shock tube, Re = 200, rho, U, V, p averaged', 're200', 'averaged', [DASH, DASH, '1.06', '1.24', '']),
             ('Shock tube, Re = 200, rho, no buffer', 're200', 'no buffer', ['1.91', '1.52', '1.37', '1.55', '']),
             ('Shock tube, Re = 1000, 800 x 400, rho', 're1000_800', 'single', ['1.46', '1.39', '1.28', '1.13', '']),
             ('Shock tube, Re = 1000, 1600 x 800, rho', 're1000_1600', 'single', [DASH, DASH, DASH, '1.04', DASH]),
             ('Shear layer, 512^2, U', 'shear', 'single', ['1.73', '1.50', '1.25', '1.28', DASH]),
             ('Shear layer, rho, U, V, p averaged', 'shear', 'averaged', ['2.58', '1.87', '1.52', '1.44', '2.06']),
             ('Shear layer, U, no buffer', 'shear', 'no buffer', ['2.21', '1.62', '1.37', '1.47', DASH])]
    T = {}
    for label, key, var, cells in paper:
        vals = reading_row(sets[key], var)
        T[(key, var)] = vals
        print(' ', label)
        for t, x, p in zip(TOLS, vals, cells):
            item('Table 7', '%s: eps = %s' % (label, t), '' if x == '' else like(x, p if p not in ('', DASH) else '1.00'), p)
    return sets, T


def sect45(D, sets, T):
    print('\nSect. 4.5 (and Conclusion 4)')
    num = lambda v: [x for x in v if x not in ('', None)]  # noqa: E731
    st, sh = num(T[('re200', 'single')]), num(T[('shear', 'single')])
    st1k = num(T[('re1000_800', 'single')])
    item('Sect. 4.5', 'shock tube, single variable: range', like(min(st), '1.31') + '–' + like(max(st), '2.05'), '1.31–2.05')
    ch = num(reading_row(sets['re200'], 'single', 'core_h'))
    item('Sect. 4.5', 'shock tube, single variable: core-hour range', like(min(ch), '1.22') + '–' + like(max(ch), '1.71'), '1.22–1.71')
    item('Sect. 4.5', 'shear layer, single variable: range', like(min(sh), '1.25') + '–' + like(max(sh), '1.73'), '1.25–1.73')
    chs = num(reading_row(sets['shear'], 'single', 'core_h'))
    item('Sect. 4.5', 'shear layer, single variable: core-hour range', like(min(chs), '1.14') + '–' + like(max(chs), '1.83'), '1.14–1.83')
    for key, p_rng in (('re200', '1.06–1.91'), ('shear', '1.25–2.06')):
        best = []
        for i in range(len(TOLS)):
            v = [T[(key, var)][i] for var in ('single', 'averaged', 'no buffer') if T[(key, var)][i] not in ('', None)]
            if v:
                best.append(min(v))
        a, b = p_rng.split('–')
        item('Sect. 4.5', '%s: best of the three variants, range' % key, like(min(best), a) + '–' + like(max(best), b), p_rng)
    st_all = st + st1k
    item('Conclusions', 'shock tube 800 x 400 (Re = 200, 1000): single-variable range',
         like(min(st_all), '1.13') + '–' + like(max(st_all), '2.05'), '1.13–2.05')
    item('Conclusions', 'shear layer: single-variable range', like(min(sh), '1.25') + '–' + like(max(sh), '1.73'), '1.25–1.73')
    # Figs. 16 and 17: total errors of the two runs with similar final leaf counts
    C, H = '08_indicator_comparison', '07_double_shear_layer'
    ref = re200_reference(D)
    e = [LE.total_error(D.dump(C, s), ref) for s in ('re200_lohner_800_r0.17', 're200_mr_800_eps1e-4')]
    item('Sect. 4.5', 'Fig. 16: Et of Löhner r = 0.17 / MR eps = 1e-4', like(e[0] / e[1], '2.1'), '2.1')
    u1024 = D.cached('shear_u1024', lambda: LE.shear_uniform_u(D.out(H) / 'uniform_1024.bin'))
    e = [LE.shear_error(D.dump(C, s), u1024) for s in ('shear_lohner_512_r0.2', 'shear_mr_512_eps1e-4')]
    item('Sect. 4.5', 'Fig. 17: Et of Löhner r = 0.2 / MR eps = 1e-4', like(e[0] / e[1], '5.3'), '5.3')


def sect43(D, sets, T):
    print('\nSect. 4.3  shock tube at Re = 1000')
    R1 = '06_shock_tube_re1000'
    u, a = D.rec(R1, 'uniform_800_omp32'), D.rec(R1, 'mr_800_eps1e-4_omp32')
    item('Sect. 4.3', 'eps = 1e-4 speedup over uniform (32 OpenMP threads)', like(u['wall_s'] / a['wall_s'], '3.77'), '3.77')
    v = [x for x in T[('re1000_800', 'single')] if x not in ('', None)]
    item('Sect. 4.3', '800 x 400 readings, range', like(min(v), '1.13') + '–' + like(max(v), '1.46'), '1.13–1.46')
    rows8 = {r['stem']: r for r in sets['re1000_800']}
    lo, mr = rows8['lohner_800_r0.11_mpi32'], rows8['mr_800_eps1e-4_mpi32']
    item('Sect. 4.3', 'Fig. 13: final leaves, Löhner r = 0.11', like(lo['leaves'], '107,255'), '107,255')
    item('Sect. 4.3', 'Fig. 13: final leaves, MR eps = 1e-4', like(mr['leaves'], '102,746'), '102,746')
    item('Sect. 4.3', 'Fig. 13: Ea, Löhner r = 0.11', like(lo['adapt_err'], '1.13e-03'), '1.13e-03')
    item('Sect. 4.3', 'Fig. 13: Ea, MR eps = 1e-4', like(mr['adapt_err'], '1.10e-04'), '1.10e-04')
    for s, p in (('lohner_800_r0.11_mpi32', '49 %'), ('mr_800_eps1e-4_mpi32', '43 %')):
        item('Sect. 4.3', 'Fig. 13: coarsest-level area share, %s' % s, like(100 * LE.coarsest_area_share(D.dump(R1, s), 100), p), p)
    q = [r['adapt_err'] / float(r['param']) for r in sets['re1000_800'] if r['criterion'] == 'mr']
    item('Sect. 4.3', 'MR Ea / eps on 800 x 400', like(min(q), '0.9') + '–' + like(max(q), '2.5'), '0.9–2.5')
    rows16 = sets['re1000_1600']
    q = [r['adapt_err'] / float(r['param']) for r in rows16 if r['criterion'] == 'mr']
    item('Sect. 4.3', 'MR Ea / eps on 1600 x 800', like(min(q), '1.6') + '–' + like(max(q), '9.8'), '1.6–9.8')
    r066 = [r for r in rows16 if r['stem'] == 'lohner_1600_r0.066_mpi32'][0]
    item('Sect. 4.3', 'Löhner r = 0.066 on 1600 x 800: mean leaves per step', like(r066['mean_leaves'], '2.0e+05'), '2.0e+05')
    item('Sect. 4.3', 'Löhner r = 0.066 on 1600 x 800: Ea', like(r066['adapt_err'], '3.8e-04'), '3.8e-04')
    v = T[('re1000_1600', 'single')]
    item('Sect. 4.3', '1600 x 800: reading at eps = 3e-5 (leaves)', like(v[3], '1.04') if v[3] else DASH, '1.04')
    w = reading_row(rows16, 'single', 'wall_s')
    item('Sect. 4.3', '1600 x 800: reading at eps = 3e-5 (wall-clock)', like(w[3], '1.02') if w[3] else DASH, '1.02')
    u16 = D.cached('u1600k', None)
    share = []
    for r in rows16:
        if r['criterion'] != 'mr':
            continue
        d = D.dump(R1, r['stem'])
        x, y = LE.leaf_centres(d)
        share.append(100 * LE.adaptation_error(d, u16, (x >= 0.6) & (y <= 0.2)) / r['adapt_err'])
    item('Sect. 4.3', 'MR on 1600 x 800: share of Ea in 0.6 <= x <= 1, y <= 0.2',
         like(min(share), '80 %').replace(' %', '') + '–' + like(max(share), '80 %'), 'about 80 %',
         all(75 <= x <= 85 for x in share))
    # total errors against the 6401-node reference (four-point node rule onto 6400 x 3200 cells)
    ref, t = D.cached('rho6401', lambda: LE.opencfd_reference(str(Path(D.refs) / 're1000_n6401'), 'nodes4'))
    print('  6401-node reference, t = %.12g, cells %s' % (t, ref.shape))
    E = {}
    for stem, v in inputs(R1).items():
        if v['criterion'] == 'uniform' or stem.endswith('_mpi32'):
            E[stem] = LE.total_error(D.dump(R1, stem), ref)
    def rng(grid, adaptive_only):  # noqa: E306
        return [e for s, e in E.items() if inputs(R1)[s]['finest_cells'] == grid and
                (inputs(R1)[s]['criterion'] != 'uniform' or not adaptive_only)]
    item('Sect. 4.3', 'Et of uniform 800 x 400 (6401 reference)', like(E['uniform_800_omp32'], '1.33e-02'), '1.33e-02')
    e8 = rng('800', True)
    item('Sect. 4.3', 'Et of all adaptive 800 x 400 runs', like(min(e8), '1.29e-02') + '–' + like(max(e8), '1.39e-02'), '1.29e-02–1.39e-02')
    e16 = rng('1600', False)
    item('Sect. 4.3', 'Et of uniform and all adaptive 1600 x 800 runs', like(min(e16), '5.3e-03') + '–' + like(max(e16), '5.5e-03'), '5.3e-03–5.5e-03')
    for s in sorted(E):
        print('    Et %-28s %.4e' % (s, E[s]))


def sect46(D, sets):
    print('\nSect. 4.6  adaptation error relative to the tolerance in all viscous MR runs')
    S = '05_shock_tube_re200'
    u800 = D.cached('u800', lambda: LE.uniform_density(D.out(S) / 'uniform_800.bin'))
    q = [r['adapt_err'] / float(r['param']) for k in ('re200', 're1000_800', 'shear') for r in sets[k] if r['criterion'] == 'mr']
    for stem in ('mr_800_eps1e-4', 'mr_800_eps3e-4'):
        q.append(LE.adaptation_error(D.dump(S, stem), u800) / float(stem.split('eps')[1]))
    item('Sect. 4.6', 'Ea / eps on the 800 x 400 and 512^2 grids', like(min(q), '0.15') + '–' + like(max(q), '2.5'), '0.15–2.5')
    q16 = [r['adapt_err'] / float(r['param']) for r in sets['re1000_1600'] if r['criterion'] == 'mr']
    item('Sect. 4.6', 'largest Ea / eps on 1600 x 800, Re = 1000', like(max(q16), '9.8'), '9.8')


def references(D):
    import reference_convergence as RC
    print('\nSect. 4.3  OpenCFD-SC reference solutions')
    r = Path(D.refs)
    z = r / 'zhou_xu_liu_2018_wall_density_Re200.csv'
    s = RC.re200_summary([str(r / d) for d in ('re200_n801', 're200_n1601', 're200_n3201')],
                         str(z if z.exists() else PKG / 'data' / z.name))
    item('Sect. 4.3', 'Re = 200: observed order of 801, 1601, 3201 nodes', like(s['order'], '3.5'), '3.5')
    item('Sect. 4.3', 'Re = 200: Richardson error of the 3201-node reference', like(s['error3201'], '7e-05'), '7e-05')
    item('Sect. 4.3', 'Re = 200: mean wall deviation from Ref. [98] (Zhou, Xu, Liu)', like(100 * s['wall_zxl_mean'], '0.22 %'), '0.22 %')
    rho = D.cached('rho6401', lambda: LE.opencfd_reference(str(r / 're1000_n6401'), 'nodes4'))[0]
    s = RC.re1000_summary([str(r / d) for d in ('re1000_n1601', 're1000_n3201', 're1000_n6401')], rho)
    item('Sect. 4.3', 'Re = 1000: observed order of 1601, 3201, 6401 nodes', like(s['order'], '1.5'), '1.5')
    item('Sect. 4.3', 'Re = 1000: estimated error of the 6401-node reference', like(s['error6401'], '2.4e-03'), '2.4e-03')


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--runs', help='archived outputs, one subfolder per case (default: cases/<case>/out)')
    p.add_argument('--refs', default=str(PKG / 'data'), help='folder holding re200_n3201/ and re1000_n6401/')
    p.add_argument('--only', default='2,3,4,5,6,7,4.3,4.5,4.7,ref')
    p.add_argument('--csv')
    a = p.parse_args()
    want = set(a.only.split(','))
    D = Data(a.runs, a.refs)
    if '2' in want:
        table2(D)
    if '3' in want:
        table3(D)
    if '4' in want:
        table4(D)
    if '5' in want:
        table5(D)
    if '6' in want:
        table6(D)
    if want & {'7', '4.3', '4.5'}:
        sets, T = table7(D)
        if '4.3' in want:
            sect43(D, sets, T)
        if '4.5' in want:
            sect45(D, sets, T)
            sect46(D, sets)
    if '4.7' in want:
        sect47(D)
    if 'ref' in want:
        references(D)
    bad = [x for x in ITEMS if x[4] != 'yes']
    print('\n%d items, %d agree with the printed paper values, %d differ' % (len(ITEMS), len(ITEMS) - len(bad), len(bad)))
    for x in bad:
        print('  differs: %s | %s: %s (paper %s)' % x[:4])
    if a.csv:
        with open(a.csv, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['section', 'item', 'recomputed', 'paper', 'agree'])
            w.writerows(ITEMS)
        print('wrote', a.csv)


if __name__ == '__main__':
    main()
