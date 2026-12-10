#!/usr/bin/env python3
# Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang; SPDX-License-Identifier: GPL-3.0-or-later
# Usage: python shock_tube_metrics.py --help
"""Viscous shock tube (Pr = 0.73): paper-table, literature and indicator-comparison metrics, one CSV
row per arm (leaf dump ARM.bin + .uv + .json; blown-up arms: ARM.bin.blowup, time from the .err file).

  cost      steps, wall_s (JSON time loop), Mcups, cell updates = Mcups*1e6*wall, mean leaves = updates/steps,
            final / finest leaves, ranks, threads (from the log); core-h = ranks*threads*wall/3600
  errors    total  = relative density L1 against the OpenCFD-SC reference cell averages, leaf by leaf
                     (Eq. (15), leaf_errors.total_error): Re = 200, 3201 x 1601 nodes, tensor Simpson onto
                     1600 x 800 cells; Re = 1000, 6401 x 3201 nodes, four-point node rule onto 6400 x 3200 cells
                     (--quad nodes4); common scale = arm reconstructed onto its finest level (mr_recon) against
                     the reference averaged onto it
            adapt  = leafwise relative density L1 against the uniform run on the same finest grid
                     (leaf_errors.adaptation_error; every --uniform run is matched by its finest grid)
  wall      bottom wall, 4th-order extrapolation of the first four finest-level cell averages after MR
            reconstruction (ocfd_err.wall_ours recon=True); reference wall nodes at the cell centres; mean/max
            relative difference; also against Zhou-Xu-Liu 2018 Table I (our cell-centre values linearly
            interpolated to the 20 abscissae)
  features  vst_features on the reconstructed finest fields: primary-vortex core, height (valley top and Q top),
            triple point; the specified region: density minimum in x 0.35-0.65, y 0-0.25
  mesh      (800-finest adaptive arms) quiet (smooth) = reference (1600->800) with h(|grad rho|/rho+|grad u|+|grad v|)
            < QUIET = 1e-2 (per-cell relative change below 1 %; 82 % of the area; 1e-3 would leave 0.3 %);
            level shares in the quiet region, finest share in it, the same in 12-cell strips along the four sides;
usage: shock_tube_metrics.py --ruler DIR [--quad auto|nodes4] --uniform U.bin [--uniform U2.bin] [--zxl ZXL.csv]
                             --out OUT.csv NAME=FAMILY:PARAM:PATH ...
"""
import argparse
import json
import os
import re
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import leaf_errors as LE  # noqa: E402
import mr_recon as mr  # noqa: E402
import ocfd_err as O  # noqa: E402
import vshock_err as V  # noqa: E402
import vst_features as F  # noqa: E402
from run_records import record  # noqa: E402

QUIET = 1e-2   # : 1e-3 left 0.3 % of the area quiet on the reference (degenerate); fixed on the reference alone
STRIP = 12
EPS = 0.02


def nlev(d, lv):
    return int(round(2.0 ** lv / d["lbox"]))


def level_map(d, nf):
    lv = np.zeros((nf, nf // 2), dtype=int)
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
    return a.reshape(n, f, a.shape[1] // f, f).max(axis=(1, 3))






def grad_ind(rho, u, v, h):
    g = lambda a, ax: np.gradient(a, h, axis=ax)  # noqa: E731
    return h * (np.hypot(g(rho, 0), g(rho, 1)) / rho + np.hypot(g(u, 0), g(u, 1)) + np.hypot(g(v, 0), g(v, 1)))


def fields(d):
    rho = mr.reconstruct(d, "rho", 1.0, 0.5, False)
    u = mr.reconstruct(d, "rho", 1.0, 0.5, False, values=d["rho"] * d["u"]) / rho
    v = mr.reconstruct(d, "rho", 1.0, 0.5, False, values=d["rho"] * d["v"]) / rho
    return rho, u, v


def feats(rho, u, v, row, pre=""):
    vt = F.vortex_top(rho, u, v)
    tp = F.triple(u, v)
    vv = F.valley_top(rho)
    h = 1.0 / rho.shape[0]
    sx, sy = slice(int(0.35 / h), int(0.65 / h)), slice(0, int(0.25 / h))
    w = rho[sx, sy]
    k = np.unravel_index(np.argmin(w), w.shape)
    row.update({pre + "core_x": vt["xc"], pre + "core_y": vt["yc"], pre + "core_rho": vt["rho_c"],
                pre + "vtop_valley": vv, pre + "vtop_Q": vt["top"], pre + "tp_x": tp["x"], pre + "tp_y": tp["y"],
                pre + "prereg_min_x": (sx.start + k[0] + .5) * h, pre + "prereg_min_y": (k[1] + .5) * h,
                pre + "prereg_min_rho": float(w[k])})


def zxl_dev(xw, w, Z):
    if Z is None:
        return np.nan, np.nan, np.nan
    r = np.abs(np.interp(Z[:, 0], xw, w) - Z[:, 1]) / Z[:, 1]
    return r.mean(), r.max(), Z[r.argmax(), 0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ruler", required=True)
    p.add_argument("--quad", choices=["auto", "nodes4"], default="auto",
                   help="node-to-cell rule of the reference (nodes4 for the 6401-node Re = 1000 solution)")
    p.add_argument("--uniform", action="append", required=True, help="uniform run(s) for the adaptation error")
    p.add_argument("--zxl", help="Optional Zhou–Xu–Liu Re=200 wall-density CSV; omit for Re=1000")
    p.add_argument("--out", required=True)
    p.add_argument("arms", nargs="+")
    a = p.parse_args()
    V.LY = 0.5
    if a.quad == "nodes4" and not os.path.exists(os.path.join(a.ruler, "ruler_cells.npz")):
        nodes, t, fn = O.load_ocfd(a.ruler)
        g, wall = O.to_cells(nodes), nodes["rho"][:, 0].copy()
        del nodes
    else:
        g, wall, t, fn = O.load_ruler(a.ruler)
    mref = np.abs(g["rho"]).mean()
    Z = np.loadtxt(a.zxl, delimiter=",", comments="#") if a.zxl else None
    ref = {"name": "reference", "family": "ref", "param": "%dx%d cells" % g["rho"].shape, "status": "OK"}
    feats(g["rho"], g["u"], g["v"], ref)
    ref["zxl_mean"], ref["zxl_max"], ref["zxl_xmax"] = zxl_dev(np.linspace(0, 1, len(wall)), wall, Z)
    c8 = {k: mr.coarsen(x, 800) for k, x in g.items()}
    feats(c8["rho"], c8["u"], c8["v"], ref, "c800_")
    gi = grad_ind(c8["rho"], c8["u"], c8["v"], 1.0 / 800)
    quiet = gi < QUIET
    print("ruler t=%.9f mean rho %.5g; quiet area (h*ind<%g) %.3f (1e-4: %.3f, 1e-2: %.3f)" % (
        t, mref, QUIET, quiet.mean(), (gi < 1e-4).mean(), (gi < 1e-2).mean()))
    strips = {}
    for side in ("bottom", "left", "right", "top"):
        s = np.zeros((800, 400), bool)
        if side == "bottom":
            s[:, :STRIP] = True
        elif side == "top":
            s[:, -STRIP:] = True
        elif side == "left":
            s[:STRIP, :] = True
        else:
            s[-STRIP:, :] = True
        strips[side] = s
        print("  strip %-6s quiet share %.3f" % (side, quiet[s].mean()))
    anyst = np.zeros((800, 400), bool)
    for s in strips.values():
        anyst |= s
    print("reference:", " ".join("%s=%s" % (k, ("%.4f" % v) if isinstance(v, float) else v) for k, v in ref.items()))
    uniform = {}
    for path in a.uniform:
        gu = LE.uniform_density(path)
        uniform[gu.shape[0]] = gu
    rows = [ref]
    for spec in a.arms:
        name, rest = spec.split("=", 1)
        fam, par, path = rest.split(":", 2)
        row = dict(name=name, family=fam, param=par)
        if not os.path.exists(path) and os.path.exists(path + ".blowup"):
            err = open(path[:-4] + ".err", "rb").read().decode("latin1")
            mm = re.search(r"blows up! step=(\d+) stage=(\d) t=([0-9.eE+-]+)", err)
            row.update(status="BLOWUP", steps=int(mm.group(1)), t_final=float(mm.group(3)))
            rows.append(row)
            print(name, "BLOWUP step %s t %s" % (mm.group(1), mm.group(3)))
            continue
        js = json.loads(open(path[:-4] + ".json").read().replace("-nan", "null").replace("nan", "null"))
        r = js["runs"][0]
        d = mr.load(path, uv=True)
        lev = d["lev"].astype(int)
        L0, L1 = int(lev.min()), int(lev.max())
        nf = nlev(d, L1)
        wall_s, mc, steps = r["wall_s"], r["mcups"], r["steps"]
        upd = mc * 1e6 * wall_s
        cr = r.get("cons_rel_l1", [np.nan] * 4)
        row.update(status="OK", t_final=r["t_final"], steps=steps, ranks=r.get("ranks"), wall_s=wall_s, mcups=mc,
                   updates=upd, mean_leaves=upd / steps, leaves=r["n_leaves"], leaves_finest=r["n_leaves_finest"],
                   nf=nf, leaf_frac=r["n_leaves"] / (nf * nf / 2.0), threads=record(os.path.dirname(path), os.path.basename(path)[:-4])["threads"],
                   core_h=record(os.path.dirname(path), os.path.basename(path)[:-4])["core_h"], cons_max=max(cr), theta_calls=r.get("pp_theta_calls"),
                   lp_share=(r.get("lohner_jump_blocked", np.nan) / r["lohner_above_lmin"]) if r.get("lohner_above_lmin") else np.nan)
        row["tot_leaf"] = LE.total_error(d, g["rho"])
        rho, u, v = fields(d)
        row["tot_common"] = np.abs(rho - (mr.coarsen(g["rho"], nf) if g["rho"].shape[0] != nf else g["rho"])).mean() / mref
        if nf in uniform:
            row["adapt_leaf"] = LE.adaptation_error(d, uniform[nf])
        wo = O.wall_ours(d, True)
        wr = O.wall_ruler_at(wall, len(wo))
        rel = np.abs(wo - wr) / wr
        row["wall_mean"], row["wall_max"], row["wall_xmax"] = rel.mean(), rel.max(), (rel.argmax() + .5) / len(wo)
        row["zxl_mean"], row["zxl_max"], row["zxl_xmax"] = zxl_dev((np.arange(len(wo)) + .5) / len(wo), wo, Z)
        feats(rho, u, v, row)
        if nf == 800 and L0 != L1:
            lm = level_map(d, 800)
            qa = quiet.sum()
            row["quiet_levels"] = " ".join("L%d:%.3f" % (l, ((lm == l) & quiet).sum() / qa) for l in range(L0, L1 + 1))
            fin = lm == L1
            row["finest_area"] = fin.mean()
            row["finest_in_quiet"] = (fin & quiet).sum() / max(fin.sum(), 1)
            row["quiet_ge_Lm1"] = ((lm >= L1 - 1) & quiet).sum() / qa
            inner = quiet & ~anyst
            row["inner_quiet_ge_Lm1"] = (lm[inner] >= L1 - 1).mean()
            for side, s in strips.items():
                sq = s & quiet
                row["%s_quiet_ge_Lm1" % side] = (lm[sq] >= L1 - 1).mean() if sq.any() else np.nan
                row["%s_ge_Lm1" % side] = (lm[s] >= L1 - 1).mean()
            qleaf = np.zeros(d["n"], bool)
            for l in range(L0, L1 + 1):
                m = lev == l
                qleaf[m] = maxpool(~quiet, nlev(d, l))[d["i"][m].astype(np.int64), d["j"][m].astype(np.int64)] == 0
            q = qleaf & (lev > L0)
            row["quiet_leaves_above_lmin"] = int(q.sum())
            row["quiet_leaves_above_lmin_share"] = q.sum() / max(qleaf.sum(), 1)
        rows.append(row)
        print(name, " ".join("%s=%s" % (k, ("%.4g" % v) if isinstance(v, float) else v) for k, v in row.items()))
        sys.stdout.flush()
    keys = []
    for rw in rows:
        keys += [k for k in rw if k not in keys]
    with open(a.out, "w") as fh:
        fh.write("# shock_tube_metrics.py; reference %s (%s, t=%.9f); uniform %s; quiet h*ind<%g on the reference averaged onto 800x400\n" % (
            os.path.basename(a.ruler.rstrip("/")), fn, t, " ".join(os.path.basename(x) for x in a.uniform), QUIET))
        fh.write(",".join(keys) + "\n")
        for rw in rows:
            fh.write(",".join(("%.6g" % rw[k]) if isinstance(rw.get(k), (float, np.floating)) else str(rw.get(k, "")).replace(",", ";")
                              for k in keys) + "\n")
    print("wrote", a.out)




if __name__ == "__main__":
    main()
