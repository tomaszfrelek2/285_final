"""Turn floor plans into binary occupancy grids.

Convention used everywhere in this project:
    +1 = occupied (walls and everything outside the building)
    -1 = free space
Grids are stored as int8.
"""
import json

import cv2
import numpy as np

OCC, FREE = 1, -1


def load_houseexpo(path):
    """Return the free-space outline of a HouseExpo house as an (N, 2) array in metres."""
    with open(path) as f:
        return np.asarray(json.load(f)["verts"], dtype=np.float64)


def _largest_free_component(free):
    """Keep only the largest 4-connected free region (the part a robot can reach)."""
    n, labels = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)
    if n <= 1:
        return free
    counts = np.bincount(labels.ravel())
    counts[0] = 0  # background
    return labels == counts.argmax()


def rasterize_polygon(verts, res=0.2, size=128, margin=2, min_free=300):
    """Rasterize a HouseExpo outline polygon into a size x size occupancy grid.

    The outline traces the boundary of free space; interior walls appear as thin
    notches in it. We fill the polygon as free space and then redraw its edges as
    1-pixel walls, so thin interior walls survive the coarse resolution.

    Returns None when the house does not fit in the grid or is too small.
    """
    v = verts - verts.min(axis=0)
    extent = v.max(axis=0) / res
    if extent.max() + 2 * margin + 1 > size:
        return None
    offset = (size - 1 - extent) / 2.0  # centre the house
    pts = np.round(v / res + offset).astype(np.int32)  # (x=col, y=row)

    free = np.zeros((size, size), np.uint8)
    cv2.fillPoly(free, [pts], 1)
    cv2.polylines(free, [pts], isClosed=True, color=0, thickness=1)
    free = _largest_free_component(free > 0)
    if free.sum() < min_free:
        return None
    return np.where(free, FREE, OCC).astype(np.int8)


def load_png_map(path, res_in, res=0.2, size=128, free_thresh=200, min_free=300):
    """Load an image occupancy map (white = free, dark = occupied), e.g. KTH maps
    exported by MapEx, resample it to `res` metres/pixel and centre it in the grid.
    `res_in` is the image's own resolution in metres/pixel."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    scale = res_in / res
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    free = img >= free_thresh
    h, w = free.shape
    if max(h, w) + 2 > size:
        return None
    out = np.zeros((size, size), bool)
    r0, c0 = (size - h) // 2, (size - w) // 2
    out[r0:r0 + h, c0:c0 + w] = free
    out = _largest_free_component(out)
    if out.sum() < min_free:
        return None
    return np.where(out, FREE, OCC).astype(np.int8)
