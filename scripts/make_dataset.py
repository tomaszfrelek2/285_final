"""Build train/val/test exploration datasets from HouseExpo (or a folder of PNG maps).

Each output file (e.g. data/train.npz) holds, for N trajectories:
    grid        int8  (N, H, W)   ground-truth map, +1 occupied / -1 free
    first_seen  int16 (N, H, W)   scan index at which each cell was first observed
    n_scans     int32 (N,)        number of scans in the trajectory
    poses       float32 (N, T, 2) robot positions (padded with -1)
    ids         str   (N,)        source map id

Example:
    python scripts/make_dataset.py --json_dir data/raw/json --out data --n_train 4000
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mapbridge.raster import load_houseexpo, load_png_map, rasterize_polygon  # noqa: E402
from mapbridge.sim import Lidar, explore  # noqa: E402


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--json_dir", default=None, help="HouseExpo json folder")
    p.add_argument("--png_dir", default=None, help="alternative: folder of PNG maps (white=free)")
    p.add_argument("--png_res", type=float, default=0.1, help="metres/pixel of the PNG maps")
    p.add_argument("--out", default="data")
    p.add_argument("--res", type=float, default=0.2, help="metres per grid cell")
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--lidar_range_m", type=float, default=4.0)
    p.add_argument("--beams", type=int, default=180)
    p.add_argument("--step_m", type=float, default=1.0, help="distance moved between scans")
    p.add_argument("--max_scans", type=int, default=150)
    p.add_argument("--n_train", type=int, default=4000)
    p.add_argument("--n_val", type=int, default=200)
    p.add_argument("--n_test", type=int, default=300)
    p.add_argument("--only_test", action="store_true", help="put every map in test.npz (zero-shot sets)")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


ARGS = None


def _init(args):
    global ARGS
    ARGS = args


def work(item):
    idx, path = item
    a = ARGS
    rng = np.random.default_rng([a.seed, idx])
    if a.png_dir:
        grid = load_png_map(path, a.png_res, res=a.res, size=a.size)
    else:
        grid = rasterize_polygon(load_houseexpo(path), res=a.res, size=a.size)
    if grid is None:
        return None
    lidar = Lidar(n_beams=a.beams, max_range_px=a.lidar_range_m / a.res)
    out = explore(grid, rng, lidar, step_px=max(1, int(round(a.step_m / a.res))), max_scans=a.max_scans)
    if out is None:
        return None
    first_seen, poses = out
    if len(poses) < 4:  # trivially small houses are not useful
        return None
    return os.path.splitext(os.path.basename(path))[0], grid, first_seen, poses


def save(path, results, max_scans):
    n = len(results)
    poses = -np.ones((n, max_scans, 2), np.float32)
    for i, r in enumerate(results):
        poses[i, : len(r[3])] = r[3]
    np.savez_compressed(
        path,
        ids=np.array([r[0] for r in results]),
        grid=np.stack([r[1] for r in results]),
        first_seen=np.stack([r[2] for r in results]),
        n_scans=np.array([len(r[3]) for r in results], np.int32),
        poses=poses,
    )
    print(f"wrote {path}: {n} trajectories, "
          f"mean scans {np.mean([len(r[3]) for r in results]):.1f}")


def main():
    args = parse()
    src = args.json_dir or args.png_dir
    exts = (".png",) if args.png_dir else (".json",)
    files = sorted(f for f in os.listdir(src) if f.endswith(exts))
    rng = np.random.default_rng(args.seed)
    rng.shuffle(files)
    need = 10**9 if args.only_test else args.n_train + args.n_val + args.n_test
    os.makedirs(args.out, exist_ok=True)

    results = []
    items = list(enumerate(os.path.join(src, f) for f in files))
    with Pool(args.workers, initializer=_init, initargs=(args,)) as pool:
        for r in pool.imap(work, items, chunksize=8):
            if r is not None:
                results.append(r)
                if len(results) % 250 == 0:
                    print(f"  {len(results)} trajectories")
            if len(results) >= need:
                pool.terminate()
                break

    if args.only_test:
        save(os.path.join(args.out, "test.npz"), results, args.max_scans)
        return
    # Splits are by house, so no test house is ever seen in training.
    nt, nv = args.n_test, args.n_val
    save(os.path.join(args.out, "test.npz"), results[:nt], args.max_scans)
    save(os.path.join(args.out, "val.npz"), results[nt:nt + nv], args.max_scans)
    save(os.path.join(args.out, "train.npz"), results[nt + nv:], args.max_scans)


if __name__ == "__main__":
    main()
