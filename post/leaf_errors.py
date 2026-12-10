# Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang; SPDX-License-Identifier: GPL-3.0-or-later
"""Leafwise errors of Eq. (15) for the viscous cases, shared by paper_tables.py and the case reports.

E = (1/M) sum_K |K| |q_K - <q>_K|: every leaf K against the uniform or reference cell averages inside it.
The grids are nested, so <q>_K is the arithmetic mean of the uniform or reference cells in K.

  shock tube (domain 1 x 0.5), density, M = sum_K |K| <rho>_K:
    adaptation_error(dump, uniform)   against the uniform run on the same finest grid
    total_error(dump, ref_cells)      against the OpenCFD-SC reference cell averages (opencfd_reference())
  double shear layer (domain 1 x 1), x velocity U = (rho u)/rho of each leaf, M = 1:
    shear_error(dump, uniform_u)      against the uniform 512^2 (adaptation) or 1024^2 (total) velocities
Dumps are read with mr_recon.load(path, uv=True) (leaves, density and velocity).
"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mr_recon as mr  # noqa: E402
import ocfd_err as O  # noqa: E402
import vshock_err as V  # noqa: E402

V.LY = 0.5   # shock tube domain 1 x 0.5 for the vshock_err helpers


def cells_x(d, lv):
    """Cells per unit length on level lv (the domain is 1 long in x for both viscous cases)."""
    return int(round(2.0 ** int(lv) / d['lbox']))


def finest_cells(d):
    return cells_x(d, d['lev'].max())


def load(path):
    return mr.load(str(path), uv=True)


def uniform_density(path):
    """Density of a uniform shock-tube run as an (N, N/2) array."""
    return V.expand(load(path), 'rho')


def _leafwise_density(d, grid, select=None):
    acc = 0.0
    lev = d['lev'].astype(int)
    for lv in np.unique(lev):
        nl = cells_x(d, lv)
        m = lev == lv
        if select is not None:
            m &= select
        if not m.any():
            continue
        ii, jj = d['i'][m].astype(np.int64), d['j'][m].astype(np.int64)
        acc += np.abs(d['rho'][m] - V.avg(grid, nl)[ii, jj]).sum() / (nl * (nl // 2))
    return acc


def adaptation_error(d, uniform, select=None, relative=True):
    """Relative density adaptation error against the uniform run on the same finest grid
    (uniform: (N, N/2) array from uniform_density). select: optional boolean mask over the leaves
    (contribution of those leaves only, same normalisation). relative=False: M = domain area (Table 3)."""
    if finest_cells(d) != uniform.shape[0]:
        raise ValueError('finest grid %d differs from the uniform grid %d' % (finest_cells(d), uniform.shape[0]))
    return _leafwise_density(d, uniform, select) / (np.abs(uniform).mean() if relative else 1.0)


def total_error(d, ref):
    """Relative density total error against reference cell averages ref (any grid nested in all leaves)."""
    return O.leaf_l1(d, {'rho': ref})['rho'] / np.abs(ref).mean()


def opencfd_reference(directory, quad='auto'):
    """Density cell averages of an OpenCFD-SC node solution and its time.
    quad='auto': tensor Simpson for >= 3200 node spacings (3201 nodes -> 1600 x 800 cells);
    quad='nodes4': fourth-order four-point node rule onto one cell per node interval (6401 nodes -> 6400 x 3200).
    A directory holding ruler_cells.npz (written by ocfd_err.py --save-npz) is read instead of the raw files."""
    if quad == 'nodes4' and not os.path.exists(os.path.join(directory, 'ruler_cells.npz')):
        nodes, t, name = O.load_ocfd(directory)
        rho = O.cell_avg_1d(O.cell_avg_1d(nodes['rho'], 0), 1)
        return rho, t
    g, _wall, t, _name = O.load_ruler(directory, quad)
    return g['rho'], t


def shear_uniform_u(path):
    """x velocity of a uniform shear-layer run as an (N, N) array."""
    return mr.piecewise(load(path), 'u', 1.0, 1.0)


def shear_error(d, uniform_u):
    """Leafwise L1 error of U against uniform velocities (M = 1, domain area 1)."""
    acc = 0.0
    lev = d['lev'].astype(int)
    n = uniform_u.shape[0]
    for lv in np.unique(lev):
        nl = int(round(2.0 ** int(lv) / d['lbox']))
        if n % nl:
            raise ValueError('reference %d is not nested in level %d leaves' % (n, nl))
        f = n // nl
        ref = uniform_u.reshape(nl, f, nl, f).mean(axis=(1, 3))
        m = lev == lv
        acc += np.abs(d['u'][m] - ref[d['i'][m].astype(np.int64), d['j'][m].astype(np.int64)]).sum() / (nl * nl)
    return acc


def coarsest_area_share(d, coarsest_cells):
    """Area share of the leaves on the level with coarsest_cells cells per unit length (shock tube)."""
    lev = d['lev'].astype(int)
    m = np.array([cells_x(d, lv) == coarsest_cells for lv in lev])
    return m.sum() / (coarsest_cells * (coarsest_cells // 2))


def leaf_centres(d):
    lev = d['lev'].astype(int)
    h = np.array([1.0 / cells_x(d, lv) for lv in range(lev.max() + 1)])[lev]
    return (d['i'] + 0.5) * h, (d['j'] + 0.5) * h
