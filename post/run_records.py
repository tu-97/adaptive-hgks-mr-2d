# Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang; SPDX-License-Identifier: GPL-3.0-or-later
"""Run records: the JSON summary and log of one solver run, with the cost quantities used in the paper.

  cores        MPI processes times OpenMP threads (threads read from the log line "N thread(s)")
  updates      cumulative leaf updates over all steps = mcups * 1e6 * wall_s
  mean_leaves  updates / steps (mean number of leaves per step)
  core_h       cores * wall_s / 3600
  wall_s       wall-clock time of the time loop (adaptation, interlevel transfer and ghost filling included,
               start-up and output excluded)
Only these JSON fields are read: t_final, steps, wall_s, mcups, n_leaves, n_leaves_finest, ranks.
"""
import json
from pathlib import Path
import re

_NAN = re.compile(r'(?<![\w"])-?nan(?![\w"])')


def load_json(path):
    return json.loads(_NAN.sub('null', Path(path).read_text()))


def record(out_dir, stem):
    """Record of run `stem` in folder `out_dir` (files stem.json, stem.log, stem.bin)."""
    out_dir = Path(out_dir)
    j = load_json(out_dir / (stem + '.json'))
    if j.get('blowup'):
        raise ValueError('%s: the run failed' % stem)
    r = j['runs'][0]
    m = re.search(r'(\d+) thread\(s\)', (out_dir / (stem + '.log')).read_text(errors='replace'))
    threads = int(m.group(1)) if m else 1
    ranks = int(r.get('ranks') or 1)
    updates = r['mcups'] * 1e6 * r['wall_s']
    return dict(stem=stem, path=out_dir / (stem + '.bin'), t_final=r['t_final'], steps=r['steps'],
                wall_s=r['wall_s'], leaves=r['n_leaves'], leaves_finest=r.get('n_leaves_finest'),
                ranks=ranks, threads=threads, cores=ranks * threads, updates=updates,
                mean_leaves=updates / r['steps'], core_h=ranks * threads * r['wall_s'] / 3600.0)
