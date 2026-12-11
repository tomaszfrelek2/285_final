"""Per-update metrics on still-unobserved cells.

H, H_prev : (K, H, W) hypotheses in [-1, 1]   (> 0 means occupied)
x         : (H, W) ground truth (+1 occupied, -1 free)
m         : (H, W) observed mask at the current update
"""
import numpy as np
from scipy.stats import rankdata


def auroc(score, positive):
    pos = positive.astype(bool)
    n_p, n_n = pos.sum(), (~pos).sum()
    if n_p == 0 or n_n == 0:
        return np.nan
    r = rankdata(score)
    return (r[pos].sum() - n_p * (n_p + 1) / 2) / (n_p * n_n)


def iou(pred, gt):
    union = (pred | gt).sum()
    return np.nan if union == 0 else (pred & gt).sum() / union


def step_metrics(H, x, m, H_prev=None):
    U = m < 0.5
    if U.sum() == 0:
        return None
    h = H[:, U]                       # (K, n_unknown)
    gt_occ = x[U] > 0
    lab = h > 0
    mean = h.mean(0)
    pred_occ = mean > 0
    K = h.shape[0]

    out = {
        "acc": float((pred_occ == gt_occ).mean()),
        "iou_free": float(iou(~pred_occ, ~gt_occ)),
        "iou_free_best_of_k": float(np.nanmax([iou(~lab[k], ~gt_occ) for k in range(K)])),
        "iou_free_per_hyp": float(np.nanmean([iou(~lab[k], ~gt_occ) for k in range(K)])),
    }
    if K > 1:
        dis = [(lab[a] != lab[b]).mean() for a in range(K) for b in range(a + 1, K)]
        out["diversity"] = float(np.mean(dis))
        out["auroc_std"] = float(auroc(h.std(0), pred_occ != gt_occ))
    if H_prev is not None:
        hp = H_prev[:, U]
        out["flicker_hyp"] = float((lab != (hp > 0)).mean())            # label flips per hypothesis
        out["flicker_mean"] = float((pred_occ != (hp.mean(0) > 0)).mean())  # flips of the mean map
        out["l2_change"] = float(((h - hp) ** 2).mean())                 # convex cost (Prop. 2)
    return out
