"""Datasets for the base model and the map bridge, plus the hypothesis sample bank."""
import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset

NEVER = np.iinfo(np.int16).max


class Trajectories:
    """In-memory view of a dataset file written by scripts/make_dataset.py."""

    def __init__(self, path):
        d = np.load(path)
        self.grid = d["grid"]                # (N, H, W) int8
        self.first_seen = d["first_seen"]    # (N, H, W) int16
        self.n_scans = d["n_scans"]          # (N,)
        self.ids = d["ids"]

    def __len__(self):
        return len(self.grid)

    def obs(self, i, k):
        """Partial map after scan k: returns (o, m) as float32 arrays."""
        m = (self.first_seen[i] <= k).astype(np.float32)
        o = self.grid[i].astype(np.float32) * m
        return o, m

    def cond(self, i, k, k_prev=None):
        """Condition channels [o_k, m_k, dm] where dm marks cells first seen after k_prev."""
        o, m = self.obs(i, k)
        if k_prev is None:
            dm = np.zeros_like(m)
        else:
            fs = self.first_seen[i]
            dm = ((fs > k_prev) & (fs <= k)).astype(np.float32)
        return np.stack([o, m, dm])

    def target(self, i):
        return self.grid[i].astype(np.float32)[None]


def random_dihedral(rng, *arrays):
    """Apply the same random rotation/flip to every (C, H, W) array."""
    k, flip = rng.integers(4), rng.integers(2)
    out = []
    for a in arrays:
        a = np.rot90(a, k, axes=(-2, -1))
        if flip:
            a = a[..., ::-1]
        out.append(np.ascontiguousarray(a))
    return out


class BaseDataset(Dataset):
    """(target map, condition at a random scan) pairs for the noise -> map model."""

    def __init__(self, traj, length=10**7, augment=True, seed=0):
        self.t, self.length, self.augment, self.seed = traj, length, augment, seed

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        rng = np.random.default_rng([self.seed, idx])
        i = rng.integers(len(self.t))
        k = rng.integers(self.t.n_scans[i])
        x1, cond = self.t.target(i), self.t.cond(i, k)
        if self.augment:
            x1, cond = random_dihedral(rng, x1, cond)
        return {"x1": torch.from_numpy(x1), "cond": torch.from_numpy(cond)}


# ---------------------------------------------------------------- sample bank
# Hypotheses are stored as uint8 in a memory-mapped file: value = round((h + 1) * 127.5).

def quantize(h):
    return np.clip(np.rint((h + 1.0) * 127.5), 0, 255).astype(np.uint8)


def dequantize(q):
    return q.astype(np.float32) / 127.5 - 1.0


class Bank:
    """Hypotheses h for (trajectory i, scan k, slot r) entries, used as bridge sources."""

    def __init__(self, path, mode="r"):
        meta = json.load(open(os.path.join(path, "meta.json")))
        self.index = np.load(os.path.join(path, "index.npy"))  # (E, 3) = (i, k, slot)
        self.h = np.memmap(os.path.join(path, "h.u8"), dtype=np.uint8, mode=mode,
                           shape=(len(self.index), meta["size"], meta["size"]))
        self.meta = meta

    def __len__(self):
        return len(self.index)

    @staticmethod
    def create(path, index, size, meta):
        os.makedirs(path, exist_ok=True)
        np.save(os.path.join(path, "index.npy"), np.asarray(index, np.int32))
        json.dump({**meta, "size": size}, open(os.path.join(path, "meta.json"), "w"), indent=1)
        np.memmap(os.path.join(path, "h.u8"), dtype=np.uint8, mode="w+",
                  shape=(len(index), size, size)).flush()
        return Bank(path, mode="r+")


def bank_index(traj, stride, slots):
    """Entries (i, k, r) for every trajectory, every `stride` scans, `slots` samples each."""
    idx = []
    for i in range(len(traj)):
        for k in range(0, int(traj.n_scans[i]), stride):
            for r in range(slots):
                idx.append((i, k, r))
    return np.asarray(idx, np.int32)


class BridgeDataset(Dataset):
    """(previous hypothesis h, target map, condition at a later scan) triples.

    With probability p_noise a noise-source example is returned instead, so one
    network keeps the cold-start ability of the base model.
    """

    def __init__(self, traj, bank, max_gap=8, p_noise=0.2, length=10**7, augment=True, seed=0):
        self.t, self.bank = traj, bank
        self.max_gap, self.p_noise = max_gap, p_noise
        self.length, self.augment, self.seed = length, augment, seed

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        rng = np.random.default_rng([self.seed, idx])
        if rng.random() < self.p_noise:
            i = rng.integers(len(self.t))
            k = rng.integers(self.t.n_scans[i])
            x1, cond = self.t.target(i), self.t.cond(i, k)
            x0 = rng.standard_normal(x1.shape).astype(np.float32)
            flag = 0
        else:
            e = rng.integers(len(self.bank))
            i, k_prev, _ = self.bank.index[e]
            gap = rng.integers(1, self.max_gap + 1)
            k = min(int(k_prev) + int(gap), int(self.t.n_scans[i]) - 1)
            x1, cond = self.t.target(i), self.t.cond(i, k, k_prev)
            x0 = dequantize(np.asarray(self.bank.h[e]))[None]
            flag = 1
        if self.augment:
            x0, x1, cond = random_dihedral(rng, x0, x1, cond)
        return {"x0": torch.from_numpy(x0), "x1": torch.from_numpy(x1),
                "cond": torch.from_numpy(cond), "flag": torch.tensor(flag)}
