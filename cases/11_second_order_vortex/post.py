#!/usr/bin/env python3
"""Fig. 20 and the numbers of Sect. 4.8 and Conclusion (5): HGKS against the second-order gas-kinetic scheme of
gks2d-str (with the van Leer limiter and with central slopes) in the same solver, on uniform and adaptive grids.
Isentropic vortex of Liu, Xing & Li (2026): periodic [0, 10]^2, t = 2, CFL 0.5, one core.

usage: python3 post.py [OUT | RUNS.csv | archived] [--gks2d-str-log LOG] [--gks2d-str-only]
  OUT        directory with the run records <stem>.json of the Fig. 20 inputs in inputs/ (default: out)
  RUNS.csv   one row per run, columns of fig20_runs.csv; outputs go next to it
  archived   = data/fig20_paper_runs.csv, the records of the paper runs; outputs go to out_archived/
  LOG        a gks2d-str log written by VERIFY.sh (default: the archived lines, data/gks2d_str_reference.txt)
  --gks2d-str-only   only the comparison of the uniform-grid runs found in OUT with gks2d-str

Reading rules (as in the paper): cost = wall-clock time of the time loop (JSON wall_s) or the mean number of
leaves per step (leaves_time_avg); the uniform curve of a scheme joins its uniform grids; the adaptive curve keeps
the adaptive runs for which no other adaptive run of that scheme has both a smaller error and a smaller cost; the
cost at a given error is interpolated linearly in log(error)-log(cost) along a curve, no extrapolation.

Writes into OUT: fig20_data.csv (the plotted points), fig20_runs.csv (one row per run), fig20_numbers_l1.json and
fig20_numbers_linf.json (costs at matched error), fig20_numbers.json (the numbers of the text) and fig20.png.
Prints the tables, the comparison with the numbers printed in the paper (exit code 1 if one differs) and the
comparison of the uniform-grid runs with gks2d-str (steps and errors in all printed digits)."""
import csv
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMES = {"o5": "HGKS", "o2c": "Second order, no limiter", "o2": "Second order, van Leer limiter"}
R39 = [(16, 5.00e-3), (32, 1.10e-3), (64, 2.41e-4), (128, 6.02e-5)]  # Liu, Xing & Li 2026, Table 1 (density L1, uniform)
TARGETS = {"l1": [1e-3, 3e-4, 1e-4, 3e-5, 1e-5], "linf": [2e-2, 6e-3, 2e-3, 6e-4, 2e-4]}
# Numbers as printed in the paper (Sect. 4.8, Fig. 20 caption, Conclusion (5)); checked to the printed digits.
PAPER = {"adaptive runs": "133", "R4": "5.8", "R35": "19", "R5": "97", "L4": "6.6", "V4": "24",
         "GL5": "1.4–1.9", "GL2": "1.4–2.4", "GC5": "1.2–1.7", "GC2": "0.9–1.6", "GINF": "2.7",
         "L1 uniform 128 van Leer": "2.4e-4", "L1 uniform 128 no limiter": "9.2e-5",
         "ratio to Ref. [47], no limiter, max": "1.5", "time bound from Ref. [47]": "1.9",
         "us per leaf update, HGKS uniform": "14.8", "us per leaf update, no limiter uniform": "3.2",
         "adaptive HGKS L1 below": "2e-4", "uniform N HGKS": "16–256", "uniform N second order": "32–512",
         "adaptive finest N HGKS": "32–256", "adaptive finest N second order": "64–512", "coarsest N": "12–24"}


# ---------------------------------------------------------------------------------------------- run records --
def from_json(outdir, partial=False):
    """One row per Fig. 20 input of inputs/ (o5_*, o2_*, o2c_*), from OUT/<stem>.json."""
    stems = sorted(f[:-3] for f in os.listdir(os.path.join(HERE, "inputs")) if re.match(r"o(5|2|2c)_(u|mr|lo)_.*\.in$", f))
    rows, missing = [], []
    for s in stems:
        p = os.path.join(outdir, s + ".json")
        if not os.path.exists(p):
            missing.append(s)
            continue
        d = json.load(open(p))
        r = d["runs"][-1]
        if d.get("blowup") or r.get("t_final", 0) < 2.0 - 1e-9:
            sys.exit(f"{p}: incomplete run (t_final {r.get('t_final')})")
        order, lim = d["order"], d.get("slope_limiter")
        scheme = "o5" if order == 5 else ("o2c" if lim == "none" else "o2")
        kind = "lo" if d.get("lohner_adapt") else ("mr" if d["adapt"] else "u")
        if not s.startswith(f"{scheme}_{kind}_"):
            sys.exit(f"{p}: record ({scheme}, {kind}) does not match the input name")
        rows.append(dict(name=s, scheme=scheme, kind=kind, N=r["ncells"], nlev=d["nlev"], eps=d["eps"],
                         adapt_every=d["adapt_every"], steps=r["steps"], leaves_final=r["n_leaves"],
                         leaves_avg=r["leaves_time_avg"], l1=r["l1"], l2=r["l2"], linf=r["linf"], wall_s=r["wall_s"],
                         cell_updates=r["cell_updates"], cons_rel_max=max(abs(x) for x in r["cons_rel"])))
    if missing and not partial:
        sys.exit(f"{len(missing)} of {len(stems)} run records missing in {outdir}, e.g. {missing[:3]}; run ./run.sh first")
    return rows


def from_csv(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k in ("N", "nlev", "adapt_every", "steps", "leaves_final"):
            r[k] = int(float(r[k]))
        for k in ("eps", "leaves_avg", "l1", "l2", "linf", "wall_s", "cell_updates", "cons_rel_max"):
            r[k] = float(r[k])
    return rows


# ------------------------------------------------------------------------------------------ reading rules --
def uni(rows, s):
    return sorted([r for r in rows if r["scheme"] == s and r["kind"] == "u"], key=lambda r: r["N"])


def ada(rows, s):
    return [r for r in rows if r["scheme"] == s and r["kind"] != "u"]


def envelope(rs, cost, err):
    """Runs not dominated in (cost, error), sorted by cost."""
    e = []
    for r in sorted(rs, key=lambda r: (r[cost], r[err])):
        if not e or r[err] < e[-1][err]:
            e.append(r)
    return e


def at_error(curve, cost, err, target):
    """Cost at the given error, log-log interpolation along the curve; None outside it."""
    pts = sorted([(r[err], r[cost]) for r in curve], reverse=True)
    for (e0, c0), (e1, c1) in zip(pts, pts[1:]):
        if e0 >= target >= e1:
            w = math.log(e0 / target) / math.log(e0 / e1) if e0 != e1 else 0.0
            return math.exp(math.log(c0) + w * math.log(c1 / c0))
    return None


def matched(rows, err):
    """Costs at the target errors of one norm: {target: {scheme_cost_uni|ada: value}} (post_o2 numbers.json layout)."""
    out = {"targets": {}, "uniform": {s: [(r["N"], r["l1"], r["linf"], r["wall_s"], r["leaves_avg"]) for r in uni(rows, s)] for s in SCHEMES}}
    for t in TARGETS[err]:
        d = {}
        for cost in ("wall_s", "leaves_avg"):
            for s in SCHEMES:
                d[f"{s}_{cost}_uni"] = at_error(uni(rows, s), cost, err, t)
                d[f"{s}_{cost}_ada"] = at_error(envelope(ada(rows, s), cost, err), cost, err, t)
        out["targets"][f"{t:.0e}"] = d
    out["ratio_to_ref47"] = {}
    for s in ("o2", "o2c"):
        u = {r["N"]: r["l1"] for r in uni(rows, s)}
        out["ratio_to_ref47"][s] = {n: u[n] / e for n, e in R39 if n in u}
    return out


def us_per_update(r):
    return 1e6 * r["wall_s"] / r["cell_updates"]


# --------------------------------------------------------------------------------------------- the numbers --
def text_numbers(rows, NL, NI):
    T, TI = NL["targets"], NI["targets"]
    def rat(M, t, a, b, cost, ka="ada", kb="ada"):
        x, y = M[t][f"{a}_{cost}_{ka}"], M[t][f"{b}_{cost}_{kb}"]
        return x / y if x and y else None
    def gains(s, cost):
        g = [rat(T, t, s, s, cost, "uni", "ada") for t in T]
        g = [x for x in g if x]
        return (min(g), max(g)), g
    u = {s: {r["N"]: r for r in uni(rows, s)} for s in SCHEMES}
    r47 = max(NL["ratio_to_ref47"]["o2c"].values())
    V = {"adaptive runs": sum(1 for r in rows if r["kind"] != "u"),
         "R4": rat(T, "1e-04", "o2c", "o5", "wall_s"), "R35": rat(T, "3e-05", "o2c", "o5", "wall_s"),
         "R5": rat(T, "1e-05", "o2c", "o5", "wall_s"), "L4": rat(T, "1e-04", "o2c", "o5", "leaves_avg"),
         "V4": rat(T, "1e-04", "o2", "o5", "wall_s"),
         "GL5": gains("o5", "leaves_avg")[0], "GL2": gains("o2c", "leaves_avg")[0],
         "GC5": gains("o5", "wall_s")[0], "GC2": gains("o2c", "wall_s")[0],
         "GINF": rat(TI, "2e-03", "o2c", "o2c", "wall_s", "uni", "ada"),
         "L1 uniform 128 van Leer": u["o2"][128]["l1"], "L1 uniform 128 no limiter": u["o2c"][128]["l1"],
         "ratio to Ref. [47], no limiter, max": r47, "time bound from Ref. [47]": r47 ** 1.5,
         "us per leaf update, HGKS uniform": [us_per_update(u["o5"][n]) for n in (128, 256)],
         "us per leaf update, no limiter uniform": [us_per_update(u["o2c"][n]) for n in (128, 256, 512)],
         "adaptive HGKS L1 below": max(r["l1"] for r in ada(rows, "o5")),
         "uniform N HGKS": (min(u["o5"]), max(u["o5"])), "uniform N second order": (min(u["o2"]), max(u["o2"])),
         "adaptive finest N HGKS": (min(r["N"] for r in ada(rows, "o5")), max(r["N"] for r in ada(rows, "o5"))),
         "adaptive finest N second order": (min(r["N"] for r in ada(rows, "o2") + ada(rows, "o2c")),
                                            max(r["N"] for r in ada(rows, "o2") + ada(rows, "o2c"))),
         "coarsest N": (min(r["N"] >> r["nlev"] for r in rows if r["kind"] != "u"),
                        max(r["N"] >> r["nlev"] for r in rows if r["kind"] != "u"))}
    per_target = {k: gains(*a)[1] for k, a in (("GL5", ("o5", "leaves_avg")), ("GL2", ("o2c", "leaves_avg")),
                                                  ("GC5", ("o5", "wall_s")), ("GC2", ("o2c", "wall_s")))}
    return V, per_target


def agrees(key, value, text):
    """value against the printed text: rounding to the printed digits (ranges: both ends; lists: every entry)."""
    if key == "adaptive HGKS L1 below":
        return value < float(text)
    if "e-" in text:
        m, e = text.split("e")
        return f"{value:.{len(m.split('.')[1]) if '.' in m else 0}e}" == f"{float(text):.{len(m.split('.')[1]) if '.' in m else 0}e}"
    parts = text.split("–")
    vals = list(value) if isinstance(value, (tuple, list)) else [value]
    if len(parts) == 2 and len(vals) == 2:
        pairs = zip(parts, vals)
    else:
        pairs = [(parts[0], v) for v in vals]
    ok = True
    for x, v in pairs:
        if v is None:
            return False
        dec = len(x.split(".")[1]) if "." in x else 0
        ok &= abs(float(x) - v) <= 0.5 * 10 ** -dec + 1e-9
    return ok


# ---------------------------------------------------------------------------------------- gks2d-str check --
def gks2d_str_lines(path):
    pat = re.compile(r"VORTEX scheme=(\d) N=(\d+) CFL=\S+ t=\S+ steps=(\d+) L1=(\S+) L2=(\S+) Linf=(\S+) cpu_s=(\S+)")
    d = {}
    for line in open(path):
        m = pat.match(line)
        if m:
            d[(int(m[1]), int(m[2]))] = (int(m[3]), m[4], m[5], m[6])
    return d


def check_gks2d_str(rows, path):
    """Uniform runs of the solver (HGKS, second order with the van Leer limiter) against gks2d-str, as printed (%.6e)."""
    G = gks2d_str_lines(path)
    print(f"\n== uniform grids: this solver against gks2d-str ({os.path.relpath(path, HERE)}), steps and errors as printed")
    n = bad = 0
    for s, k in (("o2", 2), ("o5", 5)):
        for r in uni(rows, s):
            if (k, r["N"]) not in G:
                continue
            g = G[(k, r["N"])]
            mine = (r["steps"], f"{r['l1']:.6e}", f"{r['l2']:.6e}", f"{r['linf']:.6e}")
            same = mine == g
            n += 1
            bad += not same
            print(f"   {SCHEMES[s]:31s} N={r['N']:4d} steps {mine[0]}/{g[0]}  L1 {mine[1]}/{g[1]}  L2 {mine[2]}/{g[2]}"
                  f"  Linf {mine[3]}/{g[3]}  {'same' if same else 'DIFFERENT'}")
    print(f"   {n - bad} of {n} uniform runs equal to gks2d-str in all printed digits"
          " (the run without limiter has no gks2d-str counterpart)")
    return bad == 0 and n > 0


# ----------------------------------------------------------------------------------------------------- main --
def main():
    args = [a for a in sys.argv[1:]]
    glog = os.path.join(HERE, "data", "gks2d_str_reference.txt")
    if "--gks2d-str-log" in args:
        i = args.index("--gks2d-str-log")
        glog = os.path.abspath(args[i + 1])
        del args[i:i + 2]
    only = "--gks2d-str-only" in args
    args = [a for a in args if a != "--gks2d-str-only"]
    src = args[0] if args else "out"
    if only:
        rows = (from_csv(os.path.join(HERE, "data", "fig20_paper_runs.csv")) if src == "archived"
                else from_csv(src) if src.endswith(".csv") else from_json(os.path.abspath(src), partial=True))
        sys.exit(0 if check_gks2d_str(rows, glog) else 1)
    if src == "archived":
        rows, outdir = from_csv(os.path.join(HERE, "data", "fig20_paper_runs.csv")), os.path.join(HERE, "out_archived")
    elif src.endswith(".csv"):
        rows, outdir = from_csv(src), os.path.dirname(os.path.abspath(src))
    else:
        outdir = os.path.abspath(src)
        rows = from_json(outdir)
    rows = [r for r in rows if r["N"] <= 512]
    os.makedirs(outdir, exist_ok=True)

    for s in SCHEMES:
        print(f"\n== {SCHEMES[s]}: uniform\n     N  steps        L1   order      Linf   wall_s  us/update")
        u = uni(rows, s)
        for i, r in enumerate(u):
            o = "%5.2f" % math.log(u[i - 1]["l1"] / r["l1"], r["N"] / u[i - 1]["N"]) if i else "    -"
            print(f"{r['N']:6d} {r['steps']:6d} {r['l1']:.3e}  {o}  {r['linf']:.3e} {r['wall_s']:8.2f} {us_per_update(r):8.2f}")
        for cost in ("wall_s", "leaves_avg"):
            print(f"-- adaptive lower envelope against {cost} (L1)")
            for r in envelope(ada(rows, s), cost, "l1"):
                print(f"   {r['name']:34s} L1 {r['l1']:.3e} Linf {r['linf']:.3e} wall {r['wall_s']:8.2f} "
                      f"leaves_avg {r['leaves_avg']:9.0f} us/update {us_per_update(r):.2f}")
    NUM = {e: matched(rows, e) for e in ("l1", "linf")}
    for err in ("l1", "linf"):
        T = NUM[err]["targets"]
        print(f"\n== cost at matched {err} error (log-log interpolation; '-' = outside the computed range)")
        for cost, lab in (("wall_s", "wall-clock time (s)"), ("leaves_avg", "mean number of leaves")):
            print(f"-- {lab}\n   error   " + "  ".join(f"{s + '-uni':>10s} {s + '-ada':>10s}" for s in SCHEMES)
                  + "   | o2c/o5 uni  o2c/o5 ada  o2/o5 ada | gain o2c  gain o5")
            for t, v in T.items():
                f = lambda x: f"{x:10.3g}" if x else "         -"
                q = lambda a, b: f"{a / b:8.1f}" if a and b else "       -"
                print(f"   {t}  " + "  ".join(f(v[f'{s}_{cost}_uni']) + " " + f(v[f'{s}_{cost}_ada']) for s in SCHEMES)
                      + "   |  " + q(v[f"o2c_{cost}_uni"], v[f"o5_{cost}_uni"]) + "    " + q(v[f"o2c_{cost}_ada"], v[f"o5_{cost}_ada"])
                      + "   " + q(v[f"o2_{cost}_ada"], v[f"o5_{cost}_ada"]) + "  | " + q(v[f"o2c_{cost}_uni"], v[f"o2c_{cost}_ada"])
                      + " " + q(v[f"o5_{cost}_uni"], v[f"o5_{cost}_ada"]))

    V, per_target = text_numbers(rows, NUM["l1"], NUM["linf"])
    print("\n== numbers of the paper (Sect. 4.8, Fig. 20, Conclusion (5)): computed against printed")
    ok_all = True
    for k, text in PAPER.items():
        v = V[k]
        ok = agrees(k, v, text)
        ok_all &= ok
        vs = " ".join(("%.4g" % x) for x in (v if isinstance(v, (tuple, list)) else [v]))
        extra = ("   per target: " + " ".join("%.2f" % x for x in per_target[k])) if k in per_target else ""
        print(f"   {k:40s} printed {text:9s} computed {vs:24s} {'OK' if ok else 'MISMATCH'}{extra}")
    print("ALL NUMBERS AGREE" if ok_all else "SOME NUMBERS DIFFER")
    ok_g = check_gks2d_str(rows, glog)

    with open(os.path.join(outdir, "fig20_data.csv"), "w") as f:
        f.write("scheme,series,name,N,L1,Linf,wall_s,leaves_avg,cell_updates\n")
        for s in SCHEMES:
            for lab, rs in (("uniform", uni(rows, s)), ("adaptive_envelope_cpu", envelope(ada(rows, s), "wall_s", "l1")),
                            ("adaptive_envelope_leaves", envelope(ada(rows, s), "leaves_avg", "l1"))):
                for r in rs:
                    f.write(f"{s},{lab},{r['name']},{r['N']},{r['l1']:.6e},{r['linf']:.6e},{r['wall_s']:.4f},{r['leaves_avg']:.1f},{r['cell_updates']:.0f}\n")
    keys = ("name", "scheme", "kind", "N", "nlev", "eps", "adapt_every", "steps", "leaves_final", "leaves_avg", "l1", "l2", "linf",
            "wall_s", "cell_updates", "cons_rel_max")
    with open(os.path.join(outdir, "fig20_runs.csv"), "w") as f:
        f.write(",".join(keys) + "\n")
        for r in sorted(rows, key=lambda r: r["name"]):
            f.write(",".join(str(r[k]) for k in keys) + "\n")
    for err in ("l1", "linf"):
        json.dump(NUM[err], open(os.path.join(outdir, f"fig20_numbers_{err}.json"), "w"), indent=1)
    json.dump({"computed": V, "printed": PAPER, "per_target": per_target}, open(os.path.join(outdir, "fig20_numbers.json"), "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.6))
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.14, top=0.75, wspace=0.26)
    col = {"o5": "tab:red", "o2c": "k", "o2": "tab:blue"}
    mk = {"o5": "o", "o2c": "s", "o2": "^"}
    H = []
    for k, (ax, cost, xl) in enumerate(((axes[0], "wall_s", "Wall-clock time on one core (s)"),
                                         (axes[1], "leaves_avg", "Mean number of leaves per step"))):
        for s in ("o5", "o2c", "o2"):
            e = envelope(ada(rows, s), cost, "l1")
            u = uni(rows, s)
            h2, = ax.plot([r[cost] for r in e], [r["l1"] for r in e], mk[s] + "-", color=col[s], ms=3, lw=1.0,
                          label=SCHEMES[s] + ", adaptive grids")
            h1, = ax.plot([r[cost] for r in u], [r["l1"] for r in u], mk[s] + "--", color=col[s], mfc="white", ms=3.5, lw=0.8,
                          label=SCHEMES[s] + ", uniform grids")
            if k == 0:
                H += [h2, h1]
        if k == 1:
            hp, = ax.plot([n * n for n, _ in R39], [e for _, e in R39], "D:", color="tab:green", mfc="white", ms=3.5, lw=1.0,
                          label="Second order, errors of Liu et al. (2026), uniform grids")
            H.append(hp)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(4e-9, 8e-3)
        ax.grid(True, which="major", lw=0.3, color="0.85")
        ax.set_xlabel(xl)
        ax.text(0.03, 0.05, "ab"[k], transform=ax.transAxes, fontsize=9, fontweight="bold")
    axes[0].set_ylabel("Density $L_1$ error")
    fig.legend(H, [h.get_label() for h in H], loc="upper center", ncol=2, fontsize=7, frameon=False, handlelength=2.6)
    png = os.path.join(outdir, "fig20.png")
    fig.savefig(png, dpi=200)
    print(f"\nwrote {png}, fig20_data.csv, fig20_runs.csv, fig20_numbers*.json in {outdir}")
    sys.exit(0 if ok_all and ok_g else 1)


if __name__ == "__main__":
    main()
