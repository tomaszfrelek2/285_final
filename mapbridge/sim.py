"""Lightweight 2D exploration simulator: a 360-degree LiDAR and a frontier explorer.

A trajectory is stored compactly as `first_seen`, an int16 grid giving the scan index
at which each cell was first observed (NEVER if it never was). The partial map after
scan k is then simply  m_k = first_seen <= k  and  o_k = grid * m_k.
"""
import cv2
import numpy as np

from .raster import FREE, OCC

NEVER = np.iinfo(np.int16).max


class Lidar:
    """Ray-marching LiDAR on an occupancy grid (positions are (row, col) in pixels)."""

    def __init__(self, n_beams=180, max_range_px=20.0, step=0.5):
        ang = np.linspace(0.0, 2 * np.pi, n_beams, endpoint=False)
        r = np.arange(0.0, max_range_px + 1e-6, step)
        # (B, S, 2) offsets in (row, col)
        self.offsets = np.stack([np.sin(ang)[:, None] * r, np.cos(ang)[:, None] * r], axis=-1)

    def scan(self, grid, pos):
        """Return flat indices of all cells seen from `pos` (free cells on each ray up
        to and including the first occupied cell)."""
        H, W = grid.shape
        pts = np.rint(np.asarray(pos)[None, None, :] + self.offsets).astype(np.int64)
        inside = (pts[..., 0] >= 0) & (pts[..., 0] < H) & (pts[..., 1] >= 0) & (pts[..., 1] < W)
        rr = np.clip(pts[..., 0], 0, H - 1)
        cc = np.clip(pts[..., 1], 0, W - 1)
        blocked = (grid[rr, cc] == OCC) | ~inside
        # index of the first blocking sample on each ray (last sample if none)
        S = blocked.shape[1]
        first = np.where(blocked.any(1), blocked.argmax(1), S - 1)
        visible = (np.arange(S)[None, :] <= first[:, None]) & inside
        return np.unique(rr[visible] * W + cc[visible])


def bfs_distance(passable, src):
    """4-connected geodesic distance from `src` over `passable` cells (-1 = unreachable).
    Implemented as a numpy wavefront, which is fast for small grids."""
    dist = np.full(passable.shape, -1, np.int32)
    front = np.zeros(passable.shape, bool)
    front[src] = True
    dist[src] = 0
    visited = front.copy()
    d = 0
    while front.any():
        d += 1
        nb = np.zeros_like(front)
        nb[1:] |= front[:-1]
        nb[:-1] |= front[1:]
        nb[:, 1:] |= front[:, :-1]
        nb[:, :-1] |= front[:, 1:]
        nb &= passable & ~visited
        dist[nb] = d
        visited |= nb
        front = nb
    return dist


def backtrack(dist, target):
    """Shortest path from the BFS source to `target`, as a list of (row, col)."""
    H, W = dist.shape
    path = [target]
    r, c = target
    while dist[r, c] > 0:
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rn, cn = r + dr, c + dc
            if 0 <= rn < H and 0 <= cn < W and dist[rn, cn] == dist[r, c] - 1:
                r, c = rn, cn
                break
        path.append((r, c))
    return path[::-1]


def frontier_cells(known_free, unknown):
    nb = np.zeros_like(unknown)
    nb[1:] |= unknown[:-1]
    nb[:-1] |= unknown[1:]
    nb[:, 1:] |= unknown[:, :-1]
    nb[:, :-1] |= unknown[:, 1:]
    return known_free & nb


def explore(grid, rng, lidar, step_px=5, max_scans=150, stop_coverage=0.98,
            eps_random=0.2, min_clearance=2.0):
    """Run a (slightly randomized) nearest-frontier explorer on `grid`.

    Returns (first_seen int16 grid, poses float32 (T, 2)) or None if no valid start.
    The explorer only uses the observed map, never the hidden ground truth, so
    trajectories look like real exploration runs.
    """
    free = grid == FREE
    clearance = cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, 3)
    starts = np.argwhere(clearance >= min_clearance)
    if len(starts) == 0:
        return None
    pos = tuple(starts[rng.integers(len(starts))])

    first_seen = np.full(grid.shape, NEVER, np.int16)
    fs_flat = first_seen.reshape(-1)
    banned = np.zeros(grid.shape, bool)  # frontier cells we stood on without resolving
    poses = []
    n_free = free.sum()

    for k in range(max_scans):
        seen = lidar.scan(grid, pos)
        new = seen[fs_flat[seen] == NEVER]
        fs_flat[new] = k
        poses.append(pos)

        known = first_seen != NEVER
        known_free = known & free
        if (known_free.sum() / n_free) >= stop_coverage:
            break
        banned[pos] = True
        frontier = frontier_cells(known_free, ~known) & ~banned
        dist = bfs_distance(known_free, pos)
        cand = np.argwhere(frontier & (dist > 0))
        if len(cand) == 0:
            break
        d = dist[cand[:, 0], cand[:, 1]]
        if rng.random() < eps_random:
            target = tuple(cand[rng.integers(len(cand))])
        else:
            nearest = cand[d == d.min()]
            target = tuple(nearest[rng.integers(len(nearest))])
        path = backtrack(dist, target)
        pos = path[min(step_px, len(path) - 1)]

    return first_seen, np.asarray(poses, np.float32)
