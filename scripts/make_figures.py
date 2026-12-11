"""Report figures and tables from one or more evaluate.py result folders.

    python scripts/make_figures.py --out figs/report \
        --runs main=results/final_main noft=results/abl_noft_bin \
        --pareto main noft \
        --curves "main:scratch nfe4" "noft:bridge nfe8" "main:bridge nfe8"

--runs     NAME=FOLDER pairs; each folder must contain results.json from evaluate.py
--pareto   run names to draw in the IoU-vs-flicker plot (default: all)
--curves   "RUN:LABEL" entries for the IoU-by-update plot (LABEL as printed by evaluate.py)

Writes pareto.pdf/.png, iou_by_update.pdf/.png and results_table.tex (every row of every run,
mean +- standard error over test trajectories).
"""
import argparse
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 7.5,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})


def load(runs):
    out = {}
    for spec in runs:
        name, folder = spec.split("=", 1)
        rows = json.load(open(os.path.join(folder, "results.json")))
        for r in rows:
            r["run"] = name
        out[name] = rows
    return out


def family(r):
    """Rows of one family are joined by a line in the Pareto plot."""
    tag = r["method"]
    if r["method"] == "bridge_sde":
        tag += f" κ={r['param']}"
    if r.get("restart_every"):
        tag += f" +restart{r['restart_every']}"
    return f"{r['run']}: {tag}"


def point_label(r):
    if r["method"] == "sdedit":
        return f"s₀={r['param']}" + (f", {r['nfe']}" if r["nfe"] != 4 else "")
    return f"{r['nfe']}"


def pareto(runs, names, path):
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    fams = defaultdict(list)
    for n in names:
        for r in runs[n]:
            fams[family(r)].append(r)
    for fam, rows in fams.items():
        rows.sort(key=lambda r: (r["nfe"], r["param"] if r["param"] is not None else 0))
        x = np.maximum([r["flicker_hyp"] for r in rows], 1e-4)  # keep zero-flicker points on the log axis
        y = np.array([r["iou_free"] for r in rows])
        xe = np.array([r.get("flicker_hyp_se", 0) for r in rows])
        ye = np.array([r.get("iou_free_se", 0) for r in rows])
        line = ax.errorbar(x, y, xerr=xe, yerr=ye, fmt="o-", ms=4, lw=1.2, capsize=2, label=fam)
        for xi, yi, r in zip(x, y, rows):
            ax.annotate(point_label(r), (xi, yi), textcoords="offset points", xytext=(4, 3), fontsize=6.5,
                        color=line[0].get_color())
    ax.set_xscale("log")
    ax.set_xlabel("flicker: fraction of unobserved cells flipped per update (log)")
    ax.set_ylabel("free-space IoU (unobserved cells)")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.25, which="both")
    plt.tight_layout()
    for ext in ("pdf", "png"):
        plt.savefig(f"{path}.{ext}", dpi=200)
    plt.close(fig)


def curves(runs, specs, path, every=3):
    fig, ax = plt.subplots(figsize=(5.5, 2.9))
    for spec in specs:
        run, label = spec.split(":", 1)
        match = [r for r in runs[run] if r["label"] == label]
        if not match:
            print(f"warning: no row '{label}' in run '{run}'; available: {[r['label'] for r in runs[run]]}")
            continue
        pts = sorted((int(t), v) for t, v in match[0]["iou_free_by_update"].items())
        ax.plot(*zip(*pts), "o-", ms=2.5, lw=1.2, label=f"{run}: {label}")
    ax.set_xlabel(f"update index (one update every {every} scans)")
    ax.set_ylabel("free-space IoU")
    ax.legend(frameon=False, fontsize=7)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        plt.savefig(f"{path}.{ext}", dpi=200)
    plt.close(fig)


def fmt(r, k, d=3, scale=1.0):
    v, se = r.get(k), r.get(k + "_se")
    if v is None:
        return "--"
    s = f"{v * scale:.{d}f}"
    return s + (f" {{\\scriptsize$\\pm${se * scale:.{d}f}}}" if se is not None and np.isfinite(se) else "")


def table(runs, path):
    lines = [r"\begin{tabular}{llrcccccc}", r"\toprule",
             r"Run & Method & NFE & IoU $\uparrow$ & Flicker (\%) $\downarrow$ & Diversity (\%) & "
             r"Flicker/Div. $\downarrow$ & AUROC$_\sigma$ $\uparrow$ & ms/update \\", r"\midrule"]
    for name, rows in runs.items():
        for r in rows:
            meth = r["method"].replace("_", r"\_")
            if r["param"] is not None:
                meth += f" ({r['param']})"
            if r.get("restart_every"):
                meth += f" +restart {r['restart_every']}"
            ratio = r["flicker_hyp"] / r["diversity"] if r.get("diversity") else float("nan")
            ms = r.get("sec_per_update")
            lines.append(f"{name} & {meth} & {r['nfe']} & {fmt(r, 'iou_free')} & {fmt(r, 'flicker_hyp', 2, 100)} & "
                         f"{fmt(r, 'diversity', 2, 100)} & {ratio:.2f} & {r.get('auroc_std', float('nan')):.3f} & "
                         f"{ms * 1000:.0f} \\\\" if ms else
                         f"{name} & {meth} & {r['nfe']} & {fmt(r, 'iou_free')} & {fmt(r, 'flicker_hyp', 2, 100)} & "
                         f"{fmt(r, 'diversity', 2, 100)} & {ratio:.2f} & {r.get('auroc_std', float('nan')):.3f} & -- \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    open(path, "w").write("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--pareto", nargs="*", default=None)
    p.add_argument("--curves", nargs="*", default=[])
    p.add_argument("--every", type=int, default=3)
    p.add_argument("--out", default="figs/report")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = load(a.runs)
    pareto(runs, a.pareto or list(runs), os.path.join(a.out, "pareto"))
    if a.curves:
        curves(runs, a.curves, os.path.join(a.out, "iou_by_update"), a.every)
    table(runs, os.path.join(a.out, "results_table.tex"))
    print("saved", a.out)


if __name__ == "__main__":
    main()