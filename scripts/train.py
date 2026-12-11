"""Train the base flow-matching model or the map bridge.

Stage 1 (base, noise -> map):
    python scripts/train.py --stage base --data data/train.npz --out runs/base
Stage 2 (bridge, previous hypothesis -> map; needs a sample bank, see build_bank.py):
    python scripts/train.py --stage bridge --data data/train.npz --bank banks/base \
        --init runs/base/ckpt.pt --out runs/bridge --sigma 1.0
"""
import argparse
import copy
import json
import os
import sys
import time

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mapbridge.data import Bank, BaseDataset, BridgeDataset, Trajectories  # noqa: E402
from mapbridge.flows import NOISE, flow_loss  # noqa: E402
from mapbridge.unet import build_model  # noqa: E402

PRESETS = {
    # quick CPU smoke test
    "tiny": dict(ch=16, mults=(1, 2, 2), n_res=1, attn_res=(), batch=8, steps=30, lr=2e-4),
    # default single-GPU setting (~18M parameters at 128x128)
    "default": dict(ch=64, mults=(1, 2, 2, 4), n_res=2, attn_res=(16,), batch=64, steps=100_000, lr=2e-4),
}


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["base", "bridge"], required=True)
    p.add_argument("--data", default="data/train.npz")
    p.add_argument("--bank", default=None, help="sample bank folder (bridge stage)")
    p.add_argument("--init", default=None, help="checkpoint to initialize from (bridge stage)")
    p.add_argument("--out", required=True)
    p.add_argument("--preset", default="default", choices=PRESETS)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--accum", type=int, default=1,
                   help="gradient accumulation: split each batch into this many chunks (saves GPU memory)")
    p.add_argument("--sigma", type=float, default=1.0, help="bridge noise scale (bridge stage)")
    p.add_argument("--schedule", choices=["bb", "sq"], default="bb",
                   help="bridge noise schedule: bb = sigma*sqrt(s(1-s)) (use this), sq = old sigma*s(1-s)")
    p.add_argument("--max_gap", type=int, default=8, help="max scans between source and target")
    p.add_argument("--p_noise", type=float, default=0.2, help="fraction of noise-source batches")
    p.add_argument("--known_weight", type=float, default=0.1)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--save_every", type=int, default=2000)
    p.add_argument("--resume", action="store_true",
                   help="continue from <out>/ckpt.pt if it exists (e.g. after a Colab disconnect)")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    a = parse()
    cfg = dict(PRESETS[a.preset])
    for k in ("steps", "batch", "lr"):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)

    traj = Trajectories(a.data)
    cfg["img_size"] = int(traj.grid.shape[-1])
    ckpt_path = os.path.join(a.out, "ckpt.pt")
    resume = torch.load(ckpt_path, map_location="cpu") if a.resume and os.path.exists(ckpt_path) else None
    start_step = resume["step"] if resume else 0
    data_seed = a.seed + 1_000_003 * start_step  # fresh samples after a resume
    if a.stage == "base":
        ds = BaseDataset(traj, seed=data_seed)
    else:
        assert a.bank, "--bank is required for the bridge stage"
        ds = BridgeDataset(traj, Bank(a.bank), max_gap=a.max_gap, p_noise=a.p_noise, seed=data_seed)
    if cfg["batch"] % a.accum:
        raise SystemExit(f"--batch {cfg['batch']} must be divisible by --accum {a.accum}")
    dl = DataLoader(ds, batch_size=cfg["batch"] // a.accum, num_workers=a.workers, drop_last=True,
                    pin_memory=dev == "cuda", persistent_workers=a.workers > 0)

    if resume:
        cfg.update({k: resume["cfg"][k] for k in ("ch", "mults", "n_res", "attn_res", "img_size")})
        net = build_model(cfg)
        net.load_state_dict(resume["model"])
    elif a.init:
        ck = torch.load(a.init, map_location="cpu")
        cfg.update({k: ck["cfg"][k] for k in ("ch", "mults", "n_res", "attn_res", "img_size")})
        net = build_model(cfg)
        net.load_state_dict(ck["ema"])
    else:
        net = build_model(cfg)
    net.to(dev)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=0.0)
    # bfloat16 on Ampere or newer (A100, L4, RTX 30xx+); float16 + loss scaling on older GPUs (T4, V100)
    amp = dev == "cuda"
    bf16 = amp and torch.cuda.get_device_capability()[0] >= 8
    amp_dtype = torch.bfloat16 if bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp and not bf16)
    if resume:
        ema.load_state_dict(resume["ema"])
        if "opt" in resume:
            opt.load_state_dict(resume["opt"])
        if "scaler" in resume:
            scaler.load_state_dict(resume["scaler"])
        old = resume.get("schedule", "sq") if resume.get("stage") == "bridge" else a.schedule
        if old != a.schedule:
            print(f"note: this run was trained with --schedule {old}; keeping it")
            a.schedule = old
        print(f"resumed from {ckpt_path} at step {start_step}")
    n_params = sum(p.numel() for p in net.parameters()) / 1e6
    print(f"stage={a.stage} device={dev} params={n_params:.1f}M cfg={cfg}")
    json.dump({**vars(a), **cfg}, open(os.path.join(a.out, "args.json"), "w"), indent=1)

    step, t0 = start_step, time.time()
    it = iter(dl)
    while step < cfg["steps"]:
        opt.zero_grad(set_to_none=True)
        loss_sum, logs_sum = 0.0, {}
        for _ in range(a.accum):  # a.accum chunks of batch/accum samples = one optimizer step
            batch = next(it)
            x1 = batch["x1"].to(dev, non_blocking=True)
            cond = batch["cond"].to(dev, non_blocking=True)
            if a.stage == "base":
                x0 = torch.randn_like(x1)
                flag = torch.full((x1.shape[0],), NOISE, dtype=torch.long, device=dev)
                sigma = 0.0
            else:
                x0 = batch["x0"].to(dev, non_blocking=True)
                flag = batch["flag"].to(dev, non_blocking=True)
                sigma = a.sigma * flag.float()  # no bridge noise on noise-source samples
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp):
                loss, logs = flow_loss(net, x0, x1, cond, flag, sigma=sigma, known_weight=a.known_weight,
                                         schedule=a.schedule)
            scaler.scale(loss / a.accum).backward()
            loss_sum += loss.item() / a.accum
            for k, v in logs.items():
                logs_sum[k] = logs_sum.get(k, 0.0) + float(v) / a.accum
        logs = logs_sum
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), net.parameters()):
                pe.lerp_(p, 1 - a.ema)
        step += 1
        if step % a.log_every == 0 or step == 1:
            print(f"step {step:>7d}  loss {loss_sum:.4f}  v {logs['loss_v']:.4f}  "
                  f"eta {logs['loss_eta']:.4f}  {(time.time() - t0) / (step - start_step):.3f}s/it", flush=True)
        if step % a.save_every == 0 or step == cfg["steps"]:
            tmp = ckpt_path + ".tmp"  # write then rename, so a disconnect never leaves a broken file
            torch.save({"ema": ema.state_dict(), "model": net.state_dict(), "opt": opt.state_dict(),
                        "scaler": scaler.state_dict(), "cfg": cfg, "stage": a.stage,
                        "sigma": a.sigma if a.stage == "bridge" else 0.0,
                        "schedule": a.schedule, "step": step}, tmp)
            os.replace(tmp, ckpt_path)
    print("done")


if __name__ == "__main__":
    main()