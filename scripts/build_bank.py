"""Build the sample bank of source hypotheses for bridge training.

mode=base    : independent base-model samples h ~ p(x | c_k) at every `stride` scans.
mode=rollout : roll a trained bridge forward along each training trajectory, so the
               bank holds the bridge's own outputs (reduces exposure bias).

    python scripts/build_bank.py --ckpt runs/base/ckpt.pt --data data/train.npz --out banks/base
    python scripts/build_bank.py --mode rollout --ckpt runs/bridge/ckpt.pt --out banks/rollout
"""
import argparse
import os
import sys

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mapbridge.data import Bank, Trajectories, bank_index, quantize  # noqa: E402
from mapbridge.flows import NOISE, integrate, sample_bridge, sample_scratch, sampling_precision  # noqa: E402
from mapbridge.unet import build_model  # noqa: E402


def load_net(path, dev):
    ck = torch.load(path, map_location="cpu")
    net = build_model(ck["cfg"])
    net.load_state_dict(ck["ema"])
    return net.to(dev).eval(), ck


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data", default="data/train.npz")
    p.add_argument("--out", required=True)
    p.add_argument("--mode", choices=["base", "rollout"], default="base")
    p.add_argument("--stride", type=int, default=6, help="scans between bank entries")
    p.add_argument("--slots", type=int, default=1, help="hypotheses stored per entry")
    p.add_argument("--nfe", type=int, default=8, help="sampling steps per hypothesis")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--max_traj", type=int, default=None)
    p.add_argument("--fp32", action="store_true", help="sample in full precision (slower)")
    a = p.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    traj = Trajectories(a.data)
    if a.max_traj:
        traj.n_scans = traj.n_scans[: a.max_traj]
        traj.grid, traj.first_seen = traj.grid[: a.max_traj], traj.first_seen[: a.max_traj]
    net, ck = load_net(a.ckpt, dev)
    size = traj.grid.shape[-1]
    index = bank_index(traj, a.stride, a.slots)
    bank = Bank.create(a.out, index, size, {"mode": a.mode, "ckpt": a.ckpt, "stride": a.stride,
                                            "slots": a.slots, "nfe": a.nfe})
    print(f"{len(index)} bank entries ({len(index) * size * size / 1e9:.2f} GB)")

    ctx = sampling_precision(dev, enabled=not a.fp32)
    ctx.__enter__()
    if a.mode == "base":
        # every entry is an independent sample, so batch freely across entries
        for start in tqdm(range(0, len(index), a.batch)):
            rows = index[start:start + a.batch]
            cond = torch.from_numpy(np.stack([traj.cond(i, k) for i, k, _ in rows])).to(dev)
            z0 = torch.randn((len(rows), 1, size, size), device=dev)
            h = integrate(net, z0, z0, cond, NOISE, a.nfe)
            bank.h[start:start + len(rows)] = quantize(h[:, 0].float().cpu().numpy())
    else:
        sigma = float(ck.get("sigma", 0.0))
        schedule = ck.get("schedule", "sq")  # checkpoints saved before the fix used "sq"
        pos = {tuple(r): e for e, r in enumerate(index)}
        for i in tqdm(range(len(traj))):
            ks = list(range(0, int(traj.n_scans[i]), a.stride))
            h, k_prev = None, None
            for k in ks:
                cond = torch.from_numpy(traj.cond(i, k, k_prev)[None]).to(dev)
                if h is None:
                    h = sample_scratch(net, cond, a.slots, a.nfe)
                else:
                    h = sample_bridge(net, h, cond, a.nfe, sigma=sigma, schedule=schedule)
                for r in range(a.slots):
                    bank.h[pos[(i, k, r)]] = quantize(h[r, 0].float().cpu().numpy())
                k_prev = k
    bank.h.flush()
    print("saved", a.out)


if __name__ == "__main__":
    main()
