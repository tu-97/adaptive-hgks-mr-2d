# Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang; SPDX-License-Identifier: GPL-3.0-or-later
"""Case reports, called by cases/*/post.py: per-run summary, per-case metrics and plots.

Every run of a case is one input file in cases/<case>/inputs; the report reads the outputs <stem>.bin/.uv/.json/.log
of every input from cases/<case>/out (or from DIR/<case> with --runs DIR, e.g. the archived outputs) and writes its
CSV files and plots to cases/<case>/out. Rows are named by the input stem, so no two runs can share a name.
The numbers of Tables 4-7 are printed by post/paper_tables.py, which uses the same error functions.

  01, 02, 09   summary.csv; observed orders (01), conservation histories (02), speedup and efficiency (09)
  03, 04       density differences from the uniform run with the same settings on the same grid (04) or from
               the finest uniform run (03): density_errors.json
  05, 06       shock_tube_metrics.csv: adaptation error against the uniform run on the same finest grid, total error
               against the OpenCFD-SC reference (05: 3201 nodes, Simpson; 06: 6401 nodes, four-point rule),
               wall density, flow features, level shares
  07           shear_layer_metrics.csv: U errors against uniform 512^2 and 1024^2, vorticity peak, level shares
  08           both metric files for the indicator comparison and the equal-error readings of Table 7
"""
import argparse
import csv
import importlib
import json
import math
from pathlib import Path
import re
import sys

from run_records import load_json

PKG = Path(__file__).resolve().parents[1]
FINAL = {'accuracy': 2., 'vortex': 10., 'riemann': .8, 'dmr': .2, 'shear': .6,
         'shock_tube_re200': 1., 'shock_tube_re1000': 1.}


def read_input(path):
    values = {}
    for line in path.read_text().splitlines():
        line = line.split('#', 1)[0].strip()
        if line:
            key, value = line.split('=', 1)
            values[key.strip()] = value.strip()
    return values


def invoke(module, arguments):
    previous = sys.argv
    try:
        sys.argv = [module] + [str(a) for a in arguments]
        importlib.import_module(module).main()
    finally:
        sys.argv = previous


def records(folder, out, only=None):
    """One record per input of case folder `folder` (or per input named in `only`), outputs read from `out`."""
    rows = []
    for p in sorted((folder / 'inputs').glob('*.in')):
        if p.stem == 'quick' or (only is not None and p.stem not in only):
            continue
        values = read_input(p)
        for suffix in ('.bin', '.uv', '.json', '.log'):
            if not (out / (p.stem + suffix)).is_file():
                raise FileNotFoundError(f'{out / (p.stem + suffix)}: run ./run.sh (or pass --runs) before post.py')
        j = load_json(out / (p.stem + '.json'))
        r = j['runs'][0]
        if j.get('blowup'):
            raise ValueError(f'{p.stem}: failed run')
        # The scaling study is a fixed number of steps, not a final-time solution.
        if folder.name != '09_parallel_scaling' and not math.isclose(r['t_final'], FINAL[values['case']], abs_tol=1e-12):
            raise ValueError(f'{p.stem}: incomplete time {r["t_final"]}; quick tests are not paper data')
        match = re.search(r'(\d+) thread\(s\)', (out / (p.stem + '.log')).read_text(errors='replace'))
        threads = int(match.group(1)) if match else 1
        cores = int(r.get('ranks') or 1) * threads
        rows.append(dict(name=p.stem, input=values, path=out / (p.stem + '.bin'), j=j, r=r, cores=cores,
                         threads=threads))
    return rows


def family(v):
    if v['criterion'] != 'lohner':
        return v['criterion']
    if v.get('buffer_cells', '2') == '0':
        return 'lohner-nobuffer'
    return 'lohner-averaged' if v.get('lohner_variables') == 'ruvp' else 'lohner'


def summary(rows, destination):
    columns = ['name', 'case', 'criterion', 'finest_cells', 'levels', 'steps', 't_final', 'l1', 'l2', 'linf',
               'mean_leaves', 'leaves', 'updates', 'wall_s', 'ranks', 'threads', 'cores', 'core_h', 'rho_min', 'p_min',
               'cons_rho', 'cons_rhou', 'cons_rhov', 'cons_energy']
    with destination.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for x in rows:
            v, r = x['input'], x['r']
            updates = r['mcups'] * 1e6 * r['wall_s']
            row = dict(name=x['name'], case=v['case'], criterion=v.get('criterion', 'uniform'),
                       finest_cells=v['finest_cells'], levels=v.get('levels', 0), mean_leaves=updates / r['steps'],
                       leaves=r['n_leaves'], updates=updates, ranks=r.get('ranks', 1), threads=x['threads'],
                       cores=x['cores'], core_h=x['cores'] * r['wall_s'] / 3600)
            row.update({k: r.get(k) for k in ('steps', 't_final', 'l1', 'l2', 'linf', 'wall_s', 'rho_min', 'p_min')})
            row.update(dict(zip(columns[-4:], r['cons_rel_l1'])))
            writer.writerow(row)
            print(x['name'], 'N=' + v['finest_cells'], 'L1=%.8g' % (r.get('l1') or 0),
                  'mean leaves=%.8g' % row['mean_leaves'], 'core-hours=%.8g' % row['core_h'],
                  'conservation (L1-normalized)=', r['cons_rel_l1'])


def num(r, key):
    try:
        return float(r.get(key) or 'nan')
    except ValueError:
        return float('nan')


def plot_cost(rows, path, error, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout='constrained')
    for fam in sorted({r.get('family', '') for r in rows}):
        group = [r for r in rows if r.get('family') == fam and num(r, error) > 0 and num(r, 'core_h') > 0]
        if not group:
            continue
        group.sort(key=lambda r: num(r, 'mean_leaves'))
        for ax, key, label in zip(axes, ('mean_leaves', 'core_h'), ('Mean leaves per step', 'Core-hours')):
            ax.loglog([num(r, key) for r in group], [num(r, error) for r in group],
                      'o--' if fam == 'mr' else 's-', label=fam)
            ax.set_xlabel(label)
            ax.set_ylabel(error)
            ax.grid(alpha=.25)
    axes[0].legend(fontsize=8)
    fig.suptitle(title)
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print('Wrote', path)


def metric_table(kind, rows, uniform, folder, ref=None, quad='auto', zxl=None):
    """kind 'shock_tube' or 'shear_layer'; rows: runs to evaluate; uniform: {finest_cells: path}."""
    path = folder / 'out' / (kind + '_metrics.csv')
    arms = [f"{x['name']}={family(x['input'])}:{x['input'].get('tolerance', x['input'].get('lohner_threshold', '0'))}:{x['path']}"
            for x in rows]
    if kind == 'shear_layer':
        invoke('shear_layer_metrics', ['--u512', uniform['512'], '--u1024', uniform['1024'], '--out', path] + arms)
    else:
        args = ['--ruler', ref, '--quad', quad, '--out', path]
        for p in uniform.values():
            args += ['--uniform', p]
        if zxl:
            args += ['--zxl', zxl]
        invoke('shock_tube_metrics', args + arms)
    # cost and run description from the records (cores = MPI processes x OpenMP threads from the log)
    by = {x['name']: x for x in rows}
    with path.open() as f:
        comment = [line for line in f if line.startswith('#')]
    with path.open() as f:
        table = list(csv.DictReader(line for line in f if not line.startswith('#')))
    for row in table:
        x = by.get(row['name'])
        if x:
            v = x['input']
            row.update(criterion=v['criterion'], variant=family(v).replace('lohner-', '').replace('lohner', 'single')
                       if v['criterion'] == 'lohner' else '', finest_cells=v['finest_cells'], cores=x['cores'],
                       core_h=x['cores'] * float(row['wall_s']) / 3600)
            row['adapt_err'] = row.get('eU512_leaf' if kind == 'shear_layer' else 'adapt_leaf', '')
    columns = list(table[0])
    for c in ('criterion', 'variant', 'finest_cells', 'cores', 'core_h', 'adapt_err'):
        if c not in columns:
            columns.append(c)
    with path.open('w', newline='') as f:
        f.writelines(comment)
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(table)
    plot_cost(table, folder / 'out' / (kind + '_error_cost.png'), 'eU1024_leaf' if kind == 'shear_layer' else 'tot_leaf', kind)
    return path


def basic_plot(rows, folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4), layout='constrained')
    if folder.name.startswith('01'):
        groups = {}
        for x in rows:
            v = x['input']
            label = (v['case'], v.get('vortex_scheme', 'smooth'), v['criterion'], v['levels'], v.get('gauss_points', '2'),
                     v.get('cfl', '0.5'), re.sub(r'_\d+$', '', x['name']) if x['name'].startswith('transport_') else 'baseline')
            groups.setdefault(label, []).append(x)
        orders = []
        for label, group in groups.items():
            group.sort(key=lambda x: int(x['input']['finest_cells']))
            for previous, current in zip(group, group[1:]):
                ratio = int(current['input']['finest_cells']) / int(previous['input']['finest_cells'])
                if ratio <= 1:
                    continue
                result = {'input': current['name'], 'previous': previous['name']}
                for key in ('l1', 'l2', 'linf'):
                    a, b = previous['r'][key], current['r'][key]
                    result[key + '_order'] = math.log(a / b) / math.log(ratio) if a > 0 and b > 0 else None
                orders.append(result)
                print('ORDER', json.dumps(result))
            ax.loglog([x['r']['ncells'] for x in group], [x['r']['l1'] for x in group], 'o-', label='/'.join(label))
        (folder / 'out' / 'orders.json').write_text(json.dumps(orders, indent=2) + '\n')
        ax.set_xlabel('Finest cells in x')
        ax.set_ylabel('Density L1 error')
        ax.legend(fontsize=5)
    elif folder.name.startswith('02'):
        for x in rows:
            if x['input']['case'] != 'shock_tube_re200':
                continue
            log = x['path'].with_suffix('.log').read_text()
            hist = [line for line in log.splitlines() if line.startswith('cons_hist')]
            for line in hist:
                print(x['name'], line)
            times, residuals = [], []
            for line in hist:
                times.append(float(re.search(r't=([^ ]+)', line).group(1)))
                residuals.append(max(abs(float(v)) for v in line.split('rel_l1:', 1)[1].split()))
            if times:
                ax.semilogy(times, residuals, label=x['name'])
            else:
                ax.semilogy([x['r']['t_final']], [max(abs(v) for v in x['r']['cons_rel_l1'])], 'o', label=x['name'])
        ax.set_xlabel('Time')
        ax.set_ylabel('Maximum normalized conservation residual')
        ax.legend(fontsize=7)
    elif folder.name.startswith('09'):
        base = next(x for x in rows if x['r']['ranks'] == 1)['r']['wall_s']
        for lb in ('0', '10'):
            group = sorted([x for x in rows if x['input'].get('load_balance_every', '0') == lb], key=lambda x: x['r']['ranks'])
            for x in group:
                speed = base / x['r']['wall_s']
                print(x['name'], 'speedup=', speed, 'efficiency=', speed / x['r']['ranks'])
            ax.plot([x['r']['ranks'] for x in group], [base / x['r']['wall_s'] for x in group], 'o-',
                    label='load balance every ' + lb)
        ax.set_xlabel('MPI processes')
        ax.set_ylabel('Speedup relative to 1 process')
        ax.legend()
    else:
        plt.close(fig)
        return
    ax.grid(alpha=.25)
    fig.savefig(folder / 'out' / 'results.png', dpi=180)
    plt.close(fig)


def inviscid_references(rows, dmr):
    """Uniform reference of every run of case 03 or 04, keyed by run name.
    Riemann: the finest uniform run for all runs. Double Mach: the uniform run on the run's own finest grid with
    the same CFL number and flux-limiter setting (limited runs against limited_uniform_1920)."""
    uniform = [x for x in rows if x['input']['criterion'] == 'uniform']
    if not uniform:
        raise ValueError('no uniform reference run among the inputs')
    if not dmr:
        ref = max(uniform, key=lambda x: int(x['input']['finest_cells']))
        return {x['name']: ref for x in rows}
    key = lambda v: (v['finest_cells'], v.get('cfl', '0.5'), v.get('positivity_flux_limiter', 'no'))  # noqa: E731
    out = {}
    for x in rows:
        found = [y for y in uniform if key(y['input']) == key(x['input'])]
        if len(found) != 1:
            raise ValueError(f"{x['name']}: needs exactly one uniform run with finest_cells, cfl and flux limiter "
                             f"{key(x['input'])}, found {[y['name'] for y in found]}")
        out[x['name']] = found[0]
    return out


def main(folder):
    folder = Path(folder).resolve()
    p = argparse.ArgumentParser(description="Print this case's metrics and draw its plots.")
    p.add_argument('--runs', type=Path, help='read the run outputs from RUNS/<case> (e.g. the archived outputs)')
    p.add_argument('--refs', type=Path, default=PKG / 'data',
                   help='reference folder with re200_n3201/ and re1000_n6401/ (see data/README.md)')
    a = p.parse_args()
    out = lambda name: (a.runs / name) if a.runs else PKG / 'cases' / name / 'out'  # noqa: E731
    (folder / 'out').mkdir(exist_ok=True)
    rows = records(folder, out(folder.name))
    summary(rows, folder / 'out' / 'summary.csv')
    name = folder.name
    if name.startswith(('01', '02', '09')):
        basic_plot(rows, folder)
    elif name.startswith(('03', '04')):
        from inviscid_errors import errors
        from leaf_io import read_dump
        dmr = name.startswith('04')
        refs = inviscid_references(rows, dmr)
        dumps, result = {}, []
        for x in rows:
            ref = refs[x['name']]
            if ref['name'] not in dumps:
                dumps[ref['name']] = read_dump(ref['path'])
            e = errors(dumps[ref['name']], read_dump(x['path']), 4.0 if dmr else 1.0, 1.0, dmr)
            print(x['name'], 'reference', ref['name'], json.dumps(e))
            result.append(dict(name=x['name'], reference=ref['name'], family=x['input']['criterion'],
                               mean_leaves=x['r']['mcups'] * 1e6 * x['r']['wall_s'] / x['r']['steps'],
                               core_h=x['cores'] * x['r']['wall_s'] / 3600, **e))
        (folder / 'out' / 'density_errors.json').write_text(json.dumps(result, indent=2) + '\n')
        plot_cost(result, folder / 'out' / 'density_error_cost.png', 'leaf_relative_L1', name)
    elif name.startswith('07'):
        uni = {x['input']['finest_cells']: x['path'] for x in rows if x['input']['criterion'] == 'uniform'}
        metric_table('shear_layer', rows, uni, folder)
    elif name.startswith(('05', '06')):
        re1000 = name.startswith('06')
        ref = a.refs / ('re1000_n6401' if re1000 else 're200_n3201')
        if not ref.exists():
            raise FileNotFoundError(f'{ref}: download the reference solution described in data/README.md')
        uni = {x['input']['finest_cells']: x['path'] for x in rows if x['input']['criterion'] == 'uniform'}
        zxl = None if re1000 else PKG / 'data' / 'zhou_xu_liu_2018_wall_density_Re200.csv'
        metric_table('shock_tube', rows, uni, folder, ref, 'nodes4' if re1000 else 'auto', zxl)
        if re1000:
            readings(folder / 'out' / 'shock_tube_metrics.csv', lambda r: r['name'].endswith('_mpi32'))
    elif name.startswith('08'):
        ref = a.refs / 're200_n3201'
        if not ref.exists():
            raise FileNotFoundError(f'{ref}: download the reference solution described in data/README.md')
        sh_uni = {x['input']['finest_cells']: x['path'] for x in records(
            PKG / 'cases' / '07_double_shear_layer', out('07_double_shear_layer'), {'uniform_512', 'uniform_1024'})}
        st_uni = [x['path'] for x in records(PKG / 'cases' / '05_shock_tube_re200', out('05_shock_tube_re200'),
                                             {'uniform_800'})]
        p1 = metric_table('shear_layer', [x for x in rows if x['input']['case'] == 'shear'], sh_uni, folder)
        p2 = metric_table('shock_tube', [x for x in rows if x['input']['case'] == 'shock_tube_re200'],
                          {'800': st_uni[0]}, folder, ref, 'auto', PKG / 'data' / 'zhou_xu_liu_2018_wall_density_Re200.csv')
        for path in (p2, p1):
            readings(path, lambda r: True)


def readings(path, select):
    """Table 7 rows (mean leaves) and core-hour readings of one metrics file."""
    import equal_error as EQ
    with open(path) as f:
        rows = [r for r in csv.DictReader(line for line in f if not line.startswith('#')) if r.get('criterion') in ('mr', 'lohner')]
    rows = [r for r in rows if select(r)]
    for r in rows:
        for k in ('adapt_err', 'mean_leaves', 'core_h'):
            r[k] = float(r[k])
    print('\nEqual-error readings (%s), Pareto front of the Löhner runs, no extrapolation' % path.name)
    for grid in sorted({r['finest_cells'] for r in rows}, key=int):
        mr = [r for r in rows if r['criterion'] == 'mr' and r['finest_cells'] == grid]
        for var in ('single', 'averaged', 'nobuffer'):
            lo = [r for r in rows if r['criterion'] == 'lohner' and r['variant'] == var and r['finest_cells'] == grid]
            if not mr or not lo:
                continue
            for cost in ('mean_leaves', 'core_h'):
                res = EQ.readings(mr, lo, 'adapt_err', cost)
                gm = EQ.geomean([x for _, x in res])
                print('  finest %s, Löhner %-8s %-11s %s  geometric mean %s' % (
                    grid, var, cost, '  '.join('eps %s: %s' % (e, '—' if x is None else '%.2f' % x) for e, x in res),
                    '—' if gm is None else '%.2f' % gm))
