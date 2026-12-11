"""Plot exploration trajectories: partial maps at several scans plus the ground truth.

    python scripts/visualize_data.py --data data/train.npz --out figs/data.png --n 3
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

# unknown = grey, free = white, occupied = near-black
CMAP = ListedColormap(["#ffffff", "#bdbdbd", "#262626"])


def render(grid, first_seen, k):
    """0 = free, 1 = unknown, 2 = occupied (for plotting)."""
    known = first_seen <= k
    img = np.ones(grid.shape, np.int8)
    img[known & (grid < 0)] = 0
    img[known & (grid > 0)] = 2
    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/train.npz")
    p.add_argument("--out", default="figs/data.png")
    p.add_argument("--n", type=int, default=3, help="number of trajectories")
    p.add_argument("--cols", type=int, default=4, help="partial-map snapshots per row")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    d = np.load(a.data)
    rng = np.random.default_rng(a.seed)
    idx = rng.choice(len(d["grid"]), a.n, replace=False)
    fig, axes = plt.subplots(a.n, a.cols + 1, figsize=(1.9 * (a.cols + 1), 1.9 * a.n))
    axes = np.atleast_2d(axes)
    for row, i in enumerate(idx):
        grid, fs, T = d["grid"][i], d["first_seen"][i], int(d["n_scans"][i])
        poses = d["poses"][i][:T]
        ks = np.linspace(0, T - 1, a.cols).round().astype(int)
        for col, k in enumerate(ks):
            ax = axes[row, col]
            ax.imshow(render(grid, fs, k), cmap=CMAP, vmin=0, vmax=2, interpolation="nearest")
            ax.plot(poses[: k + 1, 1], poses[: k + 1, 0], "-", color="#1f77b4", lw=0.8)
            ax.plot(poses[k, 1], poses[k, 0], "o", color="#d62728", ms=2.5)
            ax.set_title(f"scan {k}" if col else "first scan", fontsize=8)
        axes[row, -1].imshow(np.where(grid > 0, 2, 0), cmap=CMAP, vmin=0, vmax=2, interpolation="nearest")
        if row == 0:
            axes[row, -1].set_title("ground truth", fontsize=8)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout(pad=0.3)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    plt.savefig(a.out, dpi=200, bbox_inches="tight")
    print("saved", a.out)


if __name__ == "__main__":
    main()
