"""Qualitative figure: consecutive updates of one test trajectory, resampling vs. the bridge.

    python scripts/qualitative.py --base runs/base/ckpt.pt --bridge runs/bridge_bb_r1/ckpt.pt \
        --data data/test.npz --methods scratch:4 bridge:8 --binarize_prev --traj 3 --out figs/report/qualitative

Rows: the observed partial map, then sample #1 of each method. Columns: consecutive updates
(starting at --t0, default mid-trajectory) and the ground truth. Cells of the sample that
flipped since the previous update are drawn in red, and the flip rate is printed under
each panel. Both methods use the same random seed.
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from evaluate import load_net, parse_methods, run_trajectory  # noqa: E402
from mapbridge.data import Trajectories  # noqa: E402
from mapbridge.flows import sampling_precision  # noqa: E402

plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})


def to_rgb(occ, known=None, flips=None):
    """occ: bool occupied; known: bool observed mask (unknown -> gray); flips: bool -> red."""
    img = np.where(occ[..., None], 0.1, 1.0) * np.ones(3)
    if known is not None:
        img[~known] = 0.6 * img[~known] + 0.4 * np.array([0.75, 0.75, 0.75])
    if flips is not None:
        img[flips] = [0.85, 0.1, 0.1]
    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--bridge", default=None)
    p.add_argument("--data", default="data/test.npz")
    p.add_argument("--methods", nargs="+", default=["scratch:4", "bridge:8"])
    p.add_argument("--traj", type=int, default=0)
    p.add_argument("--t0", type=int, default=None, help="first update shown (default: middle)")
    p.add_argument("--n_cols", type=int, default=5)
    p.add_argument("--K", type=int, default=8)
    p.add_argument("--every", type=int, default=3)
    p.add_argument("--nfe_cold", type=int, default=8)
    p.add_argument("--binarize_prev", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="figs/report/qualitative")
    a = p.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    traj = Trajectories(a.data)
    nets = {"base": load_net(a.base, dev)[0]}
    sigma, schedule = 0.0, "sq"
    if a.bridge:
        nets["bridge"], ck = load_net(a.bridge, dev)
        sigma, schedule = float(ck.get("sigma", 0.0)), ck.get("schedule", "sq")
    methods = [m for spec in a.methods for m in parse_methods([spec])]

    runs = []
    for method in methods:
        gen = torch.Generator(device=dev).manual_seed(a.seed)
        with sampling_precision(dev, enabled=True):
            _, frames = run_trajectory(a.traj, traj, method, nets, a.K, a.every, a.nfe_cold, sigma, gen, dev,
                                       schedule=schedule, binarize_prev=a.binarize_prev)
        name = {"scratch": "Resample", "bridge": "Map bridge", "bridge_sde": "Map bridge (SDE)",
                "sdedit": "SDEdit"}.get(method[0], method[0])
        runs.append((f"{name}, {method[1]} step{'s' if method[1] > 1 else ''}", frames))

    T = len(runs[0][1])
    t0 = a.t0 if a.t0 is not None else max(1, T // 2 - a.n_cols // 2)
    cols = list(range(t0, min(T, t0 + a.n_cols)))
    gt = traj.grid[a.traj] > 0
    nr, nc = 1 + len(runs), len(cols) + 1
    fig, axes = plt.subplots(nr, nc, figsize=(1.15 * nc, 1.2 * nr + 0.2))
    for j, t in enumerate(cols):
        k, m, _ = runs[0][1][t]
        axes[0, j].imshow(to_rgb(gt & (m > 0.5), known=m > 0.5))
        axes[0, j].set_title(f"scan {k}", fontsize=7)
        for i, (label, frames) in enumerate(runs, start=1):
            _, m_t, H = frames[t]
            occ = H[0] > 0
            prev = frames[t - 1][2][0] > 0
            unknown = m_t < 0.5
            flips = (occ != prev) & unknown
            axes[i, j].imshow(to_rgb(occ, flips=flips))
            axes[i, j].set_xlabel(f"{100 * flips.sum() / max(unknown.sum(), 1):.1f}% flipped", fontsize=6, labelpad=1)
    axes[0, -1].imshow(to_rgb(gt))
    axes[0, -1].set_title("ground truth", fontsize=7)
    for i in range(1, nr):
        axes[i, -1].axis("off")
    axes[0, 0].set_ylabel("observed", fontsize=7)
    for i, (label, _) in enumerate(runs, start=1):
        axes[i, 0].set_ylabel(label, fontsize=7)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout(pad=0.3, w_pad=0.2, h_pad=0.4)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    for ext in ("pdf", "png"):
        plt.savefig(f"{a.out}.{ext}", dpi=250)
    print("saved", a.out, f"(updates {cols[0]}-{cols[-1]} of {T})")


if __name__ == "__main__":
    main()