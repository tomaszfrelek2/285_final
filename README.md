# Map Bridge: incremental map completion with diffusion bridges

Code for the course project *Bridging Map Beliefs*. A robot exploring a building keeps
K sampled completions of its partial occupancy map. Instead of regenerating them from
noise after every scan (what prior generative map predictors do), a **map bridge**
transports each previous hypothesis to an updated one in a few integration steps.

```
mapbridge/
  raster.py      HouseExpo polygons (or PNG maps) -> 128x128 occupancy grids
  sim.py         ray-casting LiDAR + nearest-frontier explorer
  data.py        trajectory store, base/bridge datasets, uint8 sample bank
  unet.py        conditional U-Net (velocity head + denoiser head)
  flows.py       losses, ODE/SDE samplers, scratch / SDEdit / bridge update rules
  metrics.py     accuracy, flicker, squared change, diversity, calibration
scripts/
  make_dataset.py    simulate exploration, write train/val/test .npz
  visualize_data.py  plot partial maps along trajectories
  train.py           --stage base | bridge
  build_bank.py      --mode base | rollout   (bridge training sources)
  evaluate.py        compare update rules along test trajectories
setup/
  download_houseexpo.sh, smoke_test.sh
```

## 1. Setup

```bash
python -m venv .venv && source .venv/bin/activate     # or a conda env, Python >= 3.10
# install PyTorch for your CUDA version first: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
bash setup/download_houseexpo.sh                       # -> data/raw/json (35,126 houses)
bash setup/smoke_test.sh                               # tiny end-to-end run, CPU is fine
```

## 2. Data

```bash
python scripts/make_dataset.py --json_dir data/raw/json --out data \
    --n_train 4000 --n_val 200 --n_test 300 --workers 8
python scripts/visualize_data.py --data data/test.npz --out figs/data.png --n 3
```

Defaults: 0.2 m per cell, 128x128 grid (25.6 m, fits about 90% of HouseExpo houses),
180-beam LiDAR with 4 m range, 1 m between scans, stop at 98% coverage or 150 scans.
Each trajectory is stored as the map plus `first_seen` (scan index at which each cell was
first observed), so the partial map after any scan k is `m_k = first_seen <= k`.
About 0.2 s per trajectory per CPU core.

Zero-shot test set from PNG maps (e.g. KTH floor plans exported by MapEx; white = free):

```bash
python scripts/make_dataset.py --png_dir path/to/kth_pngs --png_res 0.1 --only_test --out data/kth
```

## 3. Training

```bash
# Stage 1: base flow-matching model (noise -> map)
python scripts/train.py --stage base --data data/train.npz --out runs/base

# Stage 2: sample bank of source hypotheses from the base model
python scripts/build_bank.py --ckpt runs/base/ckpt.pt --data data/train.npz --out banks/base \
    --stride 6 --slots 1 --nfe 8

# Stage 3: map bridge (previous hypothesis -> map), initialized from the base model
python scripts/train.py --stage bridge --data data/train.npz --bank banks/base \
    --init runs/base/ckpt.pt --out runs/bridge_bb --schedule bb --sigma 1.0 --steps 30000

# Optional stage 4: rebuild the bank from bridge rollouts (exposure bias), then fine-tune again
python scripts/build_bank.py --mode rollout --ckpt runs/bridge_bb/ckpt.pt --out banks/rollout
python scripts/train.py --stage bridge --bank banks/rollout --init runs/bridge_bb/ckpt.pt \
    --out runs/bridge_bb_r1 --schedule bb --sigma 1.0 --steps 5000
```

**Noise schedule.** The bridge uses the Brownian-bridge schedule gamma(s) = sigma * sqrt(s(1-s))
(`--schedule bb`, the default). The schedule is saved in the
checkpoint and read automatically by `evaluate.py` and `build_bank.py`; resuming keeps the
schedule the run started with. Checkpoints store EMA weights.
Useful flags: `--steps`, `--batch`, `--lr`, `--max_gap` (max scans between source and
target), `--p_noise` (fraction of noise-source batches that keep cold-start ability).

The bank is a uint8 memmap: entries x 128 x 128 bytes. With 4000 trajectories,
stride 6 and 1 slot, expect about 0.6 GB on disk.

## 4. Evaluation

```bash
python scripts/evaluate.py --base runs/base/ckpt.pt --bridge runs/bridge_bb/ckpt.pt \
    --data data/test.npz --out results/houseexpo --K 8 --every 3 --n_traj 100 --nfe_cold 8 \
    --methods scratch:1,2,4,8 sdedit:2,4,8@0.5 bridge:1,2,4,8 bridge_sde:2,4,8@0.5
```

Writes `results.json`, `metrics_vs_nfe.png`, `iou_by_update.png` (IoU at each update, per
method) and example rollouts. Method syntax is `name:NFE1,NFE2[@param]`, where the param is the
SDEdit start time or the bridge `kappa` (for `bb` bridges: share of fresh noise per step in
[0, 1], 1 = ancestral sampling; for old `sq` bridges: SDE diffusion scale).


| metric | meaning |
| --- | --- |
| `iou_free`, `iou_free_best_of_k`, `acc` | accuracy of the mean map / best hypothesis |
| `flicker_hyp`, `flicker_mean` | fraction of labels that flip between consecutive updates |
| `l2_change` | mean squared change of a hypothesis (the cost bounded in the report's Prop. 2) |
| `diversity` | mean pairwise disagreement between hypotheses |
| `auroc_std` | does per-cell std flag the cells the mean map gets wrong? |


