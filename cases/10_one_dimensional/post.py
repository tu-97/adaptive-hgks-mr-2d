#!/usr/bin/env python3
"""Fig. 4b, c: density L1 error against finest-level cells N, one-dimensional smooth problem
rho = 1 + 0.2 sin(pi x), u = 1, p = 1 on [0,2], t = 2 (static two-level grid: level L for x < 1,
level L+1 for x >= 1).  (b) gas-kinetic scheme, CFL 0.5; (c) WENO5-ZI + HLLC + SSP-RK3, CFL 0.05.
usage: python3 post.py [RUN_DIR]     RUN_DIR = run.sh output (default out); 'archived' = data/archived
Writes RUN_DIR/fig4bc.png and RUN_DIR/fig4bc_data.csv; checks the numbers against data/plotted_L1.json,
the values the submitted figure script read (exact comparison of the printed digits)."""
import json, math, os, sys
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
arg = sys.argv[1] if len(sys.argv) > 1 else "out"
run = os.path.join(here, "data", "archived") if arg == "archived" else arg
if not os.path.isdir(run):
    sys.exit("no such directory: %s (run ./run.sh first, or use 'archived')" % run)
outdir = run if arg != "archived" else os.path.join(here, "out_archived")
os.makedirs(outdir, exist_ok=True)


def l1(path, key):
    txt = open(path).read()   # reactive_euler_1d writes bare nan for detonation-only keys
    for a, b in ((": nan", ": NaN"), (": -nan", ": -NaN"), (": inf", ": Infinity"), (": -inf", ": -Infinity")):
        txt = txt.replace(a, b)
    return json.loads(txt)[key]


def series(pre, key, r_uni, r_two):
    uni = {l: l1(f"{run}/{pre}_{r_uni}_uni_L{l}.json", key) for l in range(4, 9)}
    two = {l: l1(f"{run}/{pre}_{r_two}_two_L{l}.json", key) for l in range(4, 8)}
    return uni, two


# panel b: uniform = five-point run (identical to the three-point uniform run), two-level both radii
B = (series("gks", "l1", "r2", "r2")[0], series("gks", "l1", "r1", "r1")[1], series("gks", "l1", "r2", "r2")[1])
C = (series("wlow", "l1_exact", "r2", "r2")[0], series("wlow", "l1_exact", "r1", "r1")[1],
     series("wlow", "l1_exact", "r2", "r2")[1])
names = ["uniform", "two-level, three-point", "two-level, five-point"]

# ---- check against the archived plotted values ----
ref = json.load(open(os.path.join(here, "data", "plotted_L1.json")))["arms"]
bad = 0
for arm, (u, t3, t5) in (("hgks_pred2_cfl0.5", B), ("weno5zi_pred2_cfl0.05", C)):
    for k, v in ref[arm]["uniform_L1"].items():
        bad += u[int(k)] != v
    for k, v in ref[arm]["twolevel_L1"].items():
        bad += t5[int(k)] != v
for arm, (u, t3, t5) in (("hgks_pred1_cfl0.5", B), ("weno5zi_pred1_cfl0.05", C)):
    for k, v in ref[arm]["twolevel_L1"].items():
        bad += t3[int(k)] != v
print("comparison with data/plotted_L1.json: %s" % ("all 52 values identical" if bad == 0 else "%d values DIFFER" % bad))

# ---- table ----
rows = []
for label, (u, t3, t5) in (("b  HGKS, CFL 0.5", B), ("c  WENO5-ZI+HLLC, CFL 0.05", C)):
    print("\n(%s)\n   N   uniform     (order)  3-point     (order)  5-point     (order)" % label)
    for i, l in enumerate(range(4, 8)):
        # uniform: N = 2^l; two-level: finest level l+1 -> N = 2^(l+1)
        lu = l + 1   # uniform N=2^(l+1) is plotted at the same N as two-level key l
        o = lambda d, a, b: math.log2(d[a] / d[b])
        po = lambda d, k: ("%.2f" % o(d, k - 1, k)) if k - 1 in d else "   -"
        print("%4d   %.3e (%s)  %.3e (%s)  %.3e (%s)" % (2 ** lu, u[lu], po(u, lu), t3[l], po(t3, l), t5[l], po(t5, l)))
        rows.append((label[0], 2 ** lu, u[lu], t3[l], t5[l]))
    print("  uniform N=%d: %.3e" % (2 ** 4, u[4]))
with open(os.path.join(outdir, "fig4bc_data.csv"), "w") as f:
    f.write("panel,N,uniform_L1,two_level_3pt_L1,two_level_5pt_L1\n")
    for r in rows:
        f.write("%s,%d,%.12e,%.12e,%.12e\n" % r)

# ---- figure ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
fig.subplots_adjust(left=0.09, right=0.99, bottom=0.17, top=0.80, wspace=0.05)
st = [dict(color="tab:blue", marker="o", mfc="none", ms=3.5, lw=1.0),
      dict(color="tab:green", marker="^", mfc="none", ms=3.8, lw=1.0, ls="--"),
      dict(color="tab:red", marker="s", mfc="none", ms=3.3, lw=1.0)]
for ax, (u, t3, t5), title in zip(axs, (B, C), ("b  1D, gas-kinetic scheme", "c  1D, WENO5-ZI + HLLC")):
    xu = np.array([2 ** l for l in range(4, 9)])
    xt = np.array([2 ** (l + 1) for l in range(4, 8)])
    eu = np.array([u[l] for l in range(4, 9)])
    e3 = np.array([t3[l] for l in range(4, 8)])
    e5 = np.array([t5[l] for l in range(4, 8)])
    ax.plot(xu, eu, label="Uniform grid", **st[0])
    ax.plot(xt, e3, label="Two-level grid, three-point prediction", **st[1])
    ax.plot(xt, e5, label="Two-level grid, five-point prediction", **st[2])
    xl = xu.min()   # fourth/fifth-order reference lines from one start point, 30 times below the data
    f = min(np.min(es[(xs >= xl) & (xs <= 4 * xl)] * (xs[(xs >= xl) & (xs <= 4 * xl)] / xl) ** p)
            for p in (4, 5) for xs, es in ((xu, eu), (xt, e5), (xt, e3)))
    xs_ = np.array([xl, 4 * xl])
    for p, ls, txt in ((4, "--", "4th order"), (5, "-", "5th order")):
        ax.plot(xs_, f / 30 * (xs_ / xl) ** (-p), color="0.45", ls=ls, lw=0.7)
        ax.text(xs_[1] * 1.08, f / 30 * 4 ** (-p), txt, fontsize=7, color="0.35", ha="left", va="center")
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.grid(alpha=0.3, lw=0.6)
    ax.set_xticks(xu); ax.set_xticklabels([str(x) for x in xu]); ax.minorticks_off()
    ax.set_xlabel("Finest-level cells $N$"); ax.set_title(title, fontsize=9, loc="left")
axs[0].set_ylabel("$L_1$ error of $\\rho$")
h, lab = axs[0].get_legend_handles_labels()
fig.legend(h, lab, loc="upper center", ncol=3, fontsize=7.5, frameon=False)
png = os.path.join(outdir, "fig4bc.png")
fig.savefig(png, dpi=200)
print("\nwrote", png, "and", os.path.join(outdir, "fig4bc_data.csv"))
sys.exit(1 if bad else 0)
