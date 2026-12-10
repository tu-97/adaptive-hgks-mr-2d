#!/usr/bin/env python3
# Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang; SPDX-License-Identifier: GPL-3.0-or-later
# Usage: python shear_layer_metrics.py --help
"""Double shear layer (Pr = 0.73): paper-table and indicator-comparison metrics, one CSV row per arm.

Per arm (leaf dump ARM.bin + ARM.bin.uv + ARM.json of the solver):
  cost      steps, t_final, wall_s (JSON time loop, as the paper), Mcups, cell updates = Mcups*1e6*wall,
            mean leaves = updates/steps, final / finest leaves, core-h = ranks*threads*wall/3600
  cons      cons_rel_l1 (rho, rho u, rho v, E), pp theta calls, blow-up flag
  errors    L1 of U (and V) against uniform 512^2 and uniform 1024^2:
              leaf    each leaf against the reference averaged over the leaf (paper measure);
              common  arm reconstructed onto its finest level (mr_recon, projection + five-point prediction)
                      against the reference averaged onto that grid (paper Sect. 3 cross-check).
            A non-integer size ratio (384 vs 512/1024) uses the exact overlap average of the
            piecewise-constant reference (reduces to mr_recon.coarsen for integer ratios).
  vorticity peak of omega = dv/dx - du/dy in y > 0.5 (upper roll-up) and its position, periodic central
            differences on the arm's finest grid after reconstruction (= fig_fields.field_of); reference
            1024^2 evaluated after averaging rho, rho u, rho v onto 512^2.
  mesh      quiet mask = |omega_ref| < QUIET on the 1024->512 reference; area share of each level inside
            the quiet region, share of the finest level lying in it, and the level mix in 1/32-wide strips
            along the periodic seams x=0|1, y=0|1.
usage: shear_layer_metrics.py --u512 U512.bin --u1024 U1024.bin --out OUT.csv NAME=FAMILY:PARAM:PATH ...
"""
import argparse
import json
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mr_recon as mr  # noqa: E402
from run_records import record  # noqa: E402

QUIET, ACTIVE = 1.0, 10.0


def overlap(N, n):
    """W[i, k] = share of coarse cell i (of n) covered by fine cell k (of N); rows sum to 1."""
    a = np.arange(N) / N
    b = np.arange(n) / n
    lo = np.maximum(b[:, None], a[None, :])
    hi = np.minimum(b[:, None] + 1.0 / n, a[None, :] + 1.0 / N)
    return np.clip(hi - lo, 0, None) * n


def avg_onto(g, n):
    if g.shape[0] == n:
        return g
    if g.shape[0] % n == 0:
        return mr.coarsen(g, n)
    W = overlap(g.shape[0], n)
    return W @ g @ W.T


def nlev(d, lv):
    return int(round(2.0 ** lv / d["lbox"]))


def leafwise(d, gref, key):
    acc = 0.0
    lev = d["lev"].astype(int)
    for lv in np.unique(lev):
        nl = nlev(d, lv)
        m = lev == lv
        r = avg_onto(gref, nl)[d["i"][m].astype(np.int64), d["j"][m].astype(np.int64)]
        acc += np.abs(d[key][m] - r).sum() / (nl * nl)
    return acc


def fine_uv(d):
    rho = mr.reconstruct(d, "rho", 1.0, 1.0, True)
    u = mr.reconstruct(d, "u", 1.0, 1.0, True, values=d["rho"] * d["u"]) / rho
    v = mr.reconstruct(d, "v", 1.0, 1.0, True, values=d["rho"] * d["v"]) / rho
    return rho, u, v


def vort(u, v):
    """arrays [i (x), j (y)], periodic."""
    h = 1.0 / u.shape[0]
    return ((np.roll(v, -1, 0) - np.roll(v, 1, 0)) - (np.roll(u, -1, 1) - np.roll(u, 1, 1))) / (2 * h)


def peak_upper(w):
    n = w.shape[1]
    wu = w[:, n // 2:]
    k = np.unravel_index(np.argmax(wu), wu.shape)
    return wu[k], (k[0] + 0.5) / n, (k[1] + n // 2 + 0.5) / n


def level_map(d, nf):
    lv = np.zeros((nf, nf), dtype=int)
    L = int(d["lev"].max())
    for l in np.unique(d["lev"]):
        m = d["lev"] == l
        s = 2 ** (L - int(l))
        ii, jj = d["i"][m].astype(np.int64), d["j"][m].astype(np.int64)
        for x in range(s):
            for y in range(s):
                lv[ii * s + x, jj * s + y] = l
    return lv


def maxpool(a, n):
    f = a.shape[0] // n
    return a.reshape(n, f, n, f).max(axis=(1, 3))






def main():
    p = argparse.ArgumentParser()
    p.add_argument("--u512", required=True)
    p.add_argument("--u1024", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("arms", nargs="+")
    a = p.parse_args()
    R = {}
    for tag, path in (("512", a.u512), ("1024", a.u1024)):
        dr = mr.load(path, uv=True)
        R[tag] = {k: mr.piecewise(dr, k, 1.0, 1.0) for k in ("u", "v", "rho")}
    r10 = R["1024"]
    rho5, mu5, mv5 = (mr.coarsen(r10["rho"], 512), mr.coarsen(r10["rho"] * r10["u"], 512),
                      mr.coarsen(r10["rho"] * r10["v"], 512))
    wref = vort(mu5 / rho5, mv5 / rho5)
    wref10 = vort(r10["u"], r10["v"])
    quiet = np.abs(wref) < QUIET
    active = np.abs(wref) >= ACTIVE
    pk = peak_upper(wref)
    pk10 = peak_upper(wref10)
    print("reference 1024->512: quiet area %.3f active area %.3f  peak omega upper %.2f at (%.4f, %.4f); native 1024: %.2f at (%.4f, %.4f)"
          % (quiet.mean(), active.mean(), pk[0], pk[1], pk[2], pk10[0], pk10[1], pk10[2]))
    seam = np.zeros((512, 512), bool)
    seam[:16, :] = seam[-16:, :] = True
    seam[:, :16] = seam[:, -16:] = True
    cols = None
    rows = []
    for spec in a.arms:
        name, rest = spec.split("=", 1)
        fam, par, path = rest.split(":", 2)
        js = json.loads(open(path[:-4] + ".json").read().replace("-nan", "null").replace("nan", "null"))
        r = js["runs"][0]
        d = mr.load(path, uv=True)
        lev = d["lev"].astype(int)
        nf = nlev(d, lev.max())
        wall, mc, steps = r["wall_s"], r["mcups"], r["steps"]
        upd = mc * 1e6 * wall
        cr = r.get("cons_rel_l1", [np.nan] * 4)
        row = dict(name=name, family=fam, param=par, status="BLOWUP" if js.get("blowup") else "OK",
                   t_final=r["t_final"], steps=steps, wall_s=wall, mcups=mc, updates=upd, mean_leaves=upd / steps,
                   leaves=r["n_leaves"], leaves_finest=r["n_leaves_finest"], core_h=record(os.path.dirname(path), os.path.basename(path)[:-4])["core_h"],
                   lmin=int(lev.min()), lmax=int(lev.max()), nf=nf,
                   cons_rho=cr[0], cons_max=max(cr), rho_min=r.get("rho_min"), theta_calls=r.get("pp_theta_calls"))
        for tag in ("512", "1024"):
            for key in ("u", "v"):
                row["e%s%s_leaf" % (key.upper(), tag)] = leafwise(d, R[tag][key], key)
        rho, u, v = fine_uv(d)
        for tag in ("512", "1024"):
            row["eU%s_common" % tag] = np.abs(u - avg_onto(R[tag]["u"], nf)).mean()
        w = vort(u, v)
        row["omega_peak"], row["omega_x"], row["omega_y"] = peak_upper(w)
        # mesh audit (512-finest arms only)
        if nf == 512 and lev.min() != lev.max():
            lm = level_map(d, 512)
            L0, L1 = int(lev.min()), int(lev.max())
            qa = quiet.sum()
            row["quiet_levels"] = " ".join("L%d:%.3f" % (l, ((lm == l) & quiet).sum() / qa) for l in range(L0, L1 + 1))
            row["active_levels"] = " ".join("L%d:%.3f" % (l, ((lm == l) & active).sum() / active.sum()) for l in range(L0, L1 + 1))
            fin = lm == L1
            row["finest_in_quiet"] = (fin & quiet).sum() / max(fin.sum(), 1)
            row["quiet_ge_L-1"] = ((lm >= L1 - 1) & quiet).sum() / qa
            sq, nq = seam & quiet, (~seam) & quiet
            row["seam_quiet_meanlev"] = lm[sq].mean()
            row["inner_quiet_meanlev"] = lm[nq].mean()
            row["seam_quiet_ge_L-1"] = (lm[sq] >= L1 - 1).mean()
            row["inner_quiet_ge_L-1"] = (lm[nq] >= L1 - 1).mean()
        rows.append(row)
        print(name, " ".join("%s=%s" % (k, ("%.4g" % v) if isinstance(v, float) else v) for k, v in row.items()))
        sys.stdout.flush()
    keys = []
    for rw in rows:
        keys += [k for k in rw if k not in keys]
    with open(a.out, "w") as fh:
        fh.write("# shear_layer_metrics.py; refs %s %s; quiet |omega_ref|<%g, active >=%g (1024->512)\n" % (
            os.path.basename(a.u512), os.path.basename(a.u1024), QUIET, ACTIVE))
        fh.write(",".join(keys) + "\n")
        for rw in rows:
            fh.write(",".join(("%.6g" % rw[k]) if isinstance(rw.get(k), (float, np.floating)) else str(rw.get(k, "")).replace(",", ";")
                              for k in keys) + "\n")
    print("wrote", a.out)




if __name__ == "__main__":
    main()
