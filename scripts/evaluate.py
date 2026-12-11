"""Compare update rules along held-out exploration trajectories.

Each method is given as  name:NFE1,NFE2,...[@param]
    scratch            fresh samples from noise with the base model
    sdedit@s0          re-noise previous hypotheses to time s0, integrate base model
    bridge             map bridge, ODE (deterministic) sampling
    bridge_sde@kappa   map bridge, stochastic sampling (bb schedule: kappa in [0,1] = share of fresh
                       noise per step, 1 = ancestral; old sq schedule: diffusion kappa * gamma(s))

    python scripts/evaluate.py --base runs/base/ckpt.pt --bridge runs/bridge/ckpt.pt \
        --data data/test.npz --out results/houseexpo \
        --methods scratch:1,2,4,8,16,32 sdedit:2,4,8@0.5 bridge:1,2,4,8 bridge_sde:2,4,8@0.5
"""
import argparse
import json
import time
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mapbridge.data import Trajectories  # noqa: E402
from mapbridge.flows import sample_bridge, sample_scratch, sample_sdedit, sampling_precision  # noqa: E402
from mapbridge.metrics import step_metrics  # noqa: E402
from mapbridge.unet import build_model  # noqa: E402


def load_net(path, dev):
    ck = torch.load(path, map_location="cpu")
    net = build_model(ck["cfg"])
    net.load_state_dict(ck["ema"])
    return net.to(dev).eval(), ck


def parse_methods(specs):
    out = []
    for spec in specs:
        name, rest = spec.split(":")
        param = None
        if "@" in rest:
            rest, param = rest.split("@")
            param = float(param)
        for nfe in rest.split(","):
            if nfe.strip():  # tolerate stray commas, e.g. "scratch:1,2,"
                out.append((name, int(nfe), param))
    return out


def run_trajectory(i, traj, method, nets, K, every, nfe_cold, sigma, gen, dev,
                   cold_from_base=False, restart_every=0, schedule="sq", binarize_prev=False):
    """Roll one update rule along trajectory i.

    cold_from_base : start bridge methods from the base model instead of the
                     bridge network's noise mode.
    restart_every  : for sdedit/bridge methods, resample from scratch with the base
                     model every R updates (R = 0 disables), using the method's own NFE.
    binarize_prev  : feed sign(H_prev) to the bridge / SDEdit instead of the raw hypothesis.
                     Few-step outputs are soft (close to a posterior mean), unlike the
                     near-binary base samples the bridge was trained on; this keeps the
                     source in-distribution.
    """
    name, nfe, param = method
    T = int(traj.n_scans[i])
    ks = list(range(0, T, every))
    x = traj.grid[i].astype(np.float32)
    rows, frames = [], []
    H_prev, k_prev = None, None
    for t, k in enumerate(ks):
        c_plain = torch.from_numpy(traj.cond(i, k)[None]).to(dev)
        if H_prev is None:  # cold start
            use_bridge = name.startswith("bridge") and not cold_from_base
            cold_net = nets["bridge"] if use_bridge else nets["base"]
            H = sample_scratch(cold_net, c_plain, K, nfe_cold, generator=gen)
        elif name != "scratch" and restart_every > 0 and t % restart_every == 0:
            H = sample_scratch(nets["base"], c_plain, K, nfe, generator=gen)
        elif name == "scratch":
            H = sample_scratch(nets["base"], c_plain, K, nfe, generator=gen)
        elif name == "sdedit":
            src = torch.where(H_prev > 0, 1.0, -1.0).to(H_prev.dtype) if binarize_prev else H_prev
            H = sample_sdedit(nets["base"], src, c_plain, nfe, s_start=param, generator=gen)
        else:
            c_new = torch.from_numpy(traj.cond(i, k, k_prev)[None]).to(dev)
            kappa = param if name == "bridge_sde" else 0.0
            src = torch.where(H_prev > 0, 1.0, -1.0).to(H_prev.dtype) if binarize_prev else H_prev
            H = sample_bridge(nets["bridge"], src, c_new, nfe, sigma=sigma, kappa=kappa,
                              generator=gen, schedule=schedule)
        Hn = H[:, 0].float().cpu().numpy()
        m = traj.obs(i, k)[1]
        if H_prev is not None:
            r = step_metrics(Hn, x, m, H_prev[:, 0].float().cpu().numpy())
            if r is not None:
                r["t"] = t
                rows.append(r)
        frames.append((k, m, Hn))
        H_prev, k_prev = H, k
    return rows, frames


def save_example(frames, x, path, title, n_cols=6):
    idx = np.linspace(1, len(frames) - 1, min(n_cols, len(frames) - 1)).round().astype(int)
    fig, axes = plt.subplots(2, len(idx) + 1, figsize=(1.6 * (len(idx) + 1), 3.4))
    for c, j in enumerate(idx):
        k, m, H = frames[j]
        for r in range(2):  # two hypotheses
            img = np.where(H[r] > 0, 0.15, 1.0)
            img = np.where(m > 0.5, img, img * 0.75 + 0.1)  # shade unobserved cells
            axes[r, c].imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axes[r, c].set_title(f"scan {k}" if r == 0 else "", fontsize=7)
    for r in range(2):
        axes[r, -1].imshow(np.where(x > 0, 0.15, 1.0), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[0, -1].set_title("truth", fontsize=7)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title, fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--bridge", default=None)
    p.add_argument("--data", default="data/test.npz")
    p.add_argument("--out", default="results/eval")
    p.add_argument("--methods", nargs="+", default=["scratch:2,4,8,16", "sdedit:4,8@0.5", "bridge:1,2,4,8"])
    p.add_argument("--K", type=int, default=8, help="hypotheses kept by the robot")
    p.add_argument("--every", type=int, default=3, help="scans between updates")
    p.add_argument("--nfe_cold", type=int, default=32)
    p.add_argument("--n_traj", type=int, default=100)
    p.add_argument("--save_examples", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fp32", action="store_true", help="sample in full precision (slower)")
    p.add_argument("--cold_from_base", action="store_true",
                   help="start bridge methods from the base model, not the bridge's noise mode")
    p.add_argument("--restart_every", type=int, default=0,
                   help="sdedit/bridge: resample from scratch every R updates (0 = never)")
    p.add_argument("--binarize_prev", action="store_true",
                   help="sdedit/bridge: start each update from sign(previous hypothesis)")
    a = p.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    traj = Trajectories(a.data)
    nets = {"base": load_net(a.base, dev)[0]}
    sigma, schedule = 0.0, "sq"
    if a.bridge:
        nets["bridge"], ck = load_net(a.bridge, dev)
        sigma = float(ck.get("sigma", 0.0))
        schedule = ck.get("schedule", "sq")  # checkpoints saved before the fix used "sq"
        print(f"bridge: sigma={sigma} schedule={schedule} step={ck.get('step')}")
    methods = parse_methods(a.methods)
    os.makedirs(a.out, exist_ok=True)
    variant = ("_coldbase" if a.cold_from_base else "") + (f"_restart{a.restart_every}" if a.restart_every else "") \
        + ("_bin" if a.binarize_prev else "")

    results = []
    n = min(a.n_traj, len(traj))
    for method in methods:
        if method[0].startswith("bridge") and "bridge" not in nets:
            print("skipping", method, "(no --bridge checkpoint)")
            continue
        gen = torch.Generator(device=dev).manual_seed(a.seed)
        agg = defaultdict(list)
        per_traj = defaultdict(list)   # key -> one mean per trajectory (for standard errors)
        by_update = defaultdict(list)  # update index -> free-space IoU values
        secs, n_updates = 0.0, 0
        for i in tqdm(range(n), desc=f"{method}"):
            if dev == "cuda":
                torch.cuda.synchronize()
            t_start = time.time()
            with sampling_precision(dev, enabled=not a.fp32):
                rows, frames = run_trajectory(i, traj, method, nets, a.K, a.every, a.nfe_cold, sigma, gen, dev,
                                              cold_from_base=a.cold_from_base, restart_every=a.restart_every,
                                              schedule=schedule, binarize_prev=a.binarize_prev)
            if dev == "cuda":
                torch.cuda.synchronize()
            secs += time.time() - t_start  # includes the cold start and metric computation
            n_updates += len(frames)
            for r in rows:
                by_update[r["t"]].append(r["iou_free"])
                for key, v in r.items():
                    if key != "t":
                        agg[key].append(v)
            if rows:
                for key in rows[0]:
                    if key != "t":
                        per_traj[key].append(np.nanmean([r[key] for r in rows]))
            if i < a.save_examples and len(frames) > 2:
                tag = f"{method[0]}_nfe{method[1]}" + (f"_{method[2]}" if method[2] is not None else "") + variant
                save_example(frames, traj.grid[i], os.path.join(a.out, f"example{i}_{tag}.png"), tag)
        label = method[0] + (f" ({method[2]})" if method[2] is not None else "") + f" nfe{method[1]}"
        row = {"method": method[0], "nfe": method[1], "param": method[2],
               "cold_from_base": a.cold_from_base, "restart_every": a.restart_every,
               "binarize_prev": a.binarize_prev, "label": label}
        row.update({k: float(np.nanmean(v)) for k, v in agg.items()})
        # standard error across trajectories (trajectories are the independent units)
        for k, v in per_traj.items():
            v = np.asarray(v, dtype=float)
            v = v[np.isfinite(v)]
            row[k + "_se"] = float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")
        row["n_traj"] = n
        row["sec_per_update"] = secs / max(n_updates, 1)
        row["bridge_ckpt"] = a.bridge
        # IoU at each update index, kept only where at least 5 trajectories reach it
        row["iou_free_by_update"] = {int(t): float(np.nanmean(v)) for t, v in sorted(by_update.items()) if len(v) >= 5}
        results.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "iou_free_by_update" and not k.endswith("_se")}))

    json.dump(results, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    # metric vs NFE plots
    keys = ["iou_free", "iou_free_best_of_k", "flicker_hyp", "l2_change", "diversity", "auroc_std"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    for ax, key in zip(axes.flat, keys):
        fams = defaultdict(list)
        for r in results:
            if key in r:
                fams[(r["method"], r["param"])].append((r["nfe"], r[key]))
        for (name, param), pts in fams.items():
            pts.sort()
            lbl = name + (f" ({param})" if param is not None else "")
            ax.plot(*zip(*pts), "o-", label=lbl)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("NFE per update")
        ax.set_title(key)
    axes.flat[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(a.out, "metrics_vs_nfe.png"), dpi=150)
    plt.close(fig)
    # accuracy along the trajectory: flat = cold-start problem, falling = error build-up
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for r in results:
        pts = sorted((int(t), v) for t, v in r["iou_free_by_update"].items())
        if pts:
            ax.plot(*zip(*pts), "o-", ms=3, label=r["label"])
    ax.set_xlabel(f"update index (one update every {a.every} scans)")
    ax.set_ylabel("free-space IoU on unobserved cells")
    ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(a.out, "iou_by_update.png"), dpi=150)
    print("saved", a.out)

if __name__ == "__main__":
    main()