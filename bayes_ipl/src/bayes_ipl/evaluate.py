"""Log loss and calibration for multiclass ball-outcome probabilities."""
from __future__ import annotations

import numpy as np

from .data import CLASSES


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1.0)
    return float(-np.mean(np.log(p[np.arange(len(y)), y])))


def bootstrap_diff(p_a, p_b, y, groups, n=2000, seed=0):
    """Mean of logloss(a) - logloss(b) and its 95% interval, resampling whole ``groups`` (matches).

    Balls of one match share players, pitch and conditions, so they are not independent."""
    codes = np.unique(np.asarray(groups), return_inverse=True)[1]
    n_groups = int(codes.max()) + 1
    if n_groups < 20:
        raise ValueError(f"need at least 20 groups for an interval, got {n_groups}")
    d = -np.log(np.clip(p_a[np.arange(len(y)), y], 1e-12, 1))
    d += np.log(np.clip(p_b[np.arange(len(y)), y], 1e-12, 1))
    total, size = np.bincount(codes, weights=d), np.bincount(codes)
    pick = np.random.default_rng(seed).integers(0, n_groups, (n, n_groups))
    means = total[pick].sum(1) / size[pick].sum(1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def calibration(p: np.ndarray, y: np.ndarray, bins: int = 10) -> dict:
    """One-vs-rest reliability per class using about equal-count bins.

    Equal predictions always share a bin: splitting them would add sampling noise to the ECE, most of
    all for a constant prediction.

    ECE per class = sum_b (n_b/N) |mean_pred_b - observed_freq_b|. `ece` is the mean over
    classes weighted by class frequency. `tables` has the reliability points."""
    N = len(y)
    tables, eces, weights = {}, {}, {}
    for k, name in enumerate(CLASSES):
        pk, yk = p[:, k], (y == k).astype(float)
        edges = np.unique(np.quantile(pk, np.linspace(0, 1, bins + 1)[1:-1]))
        which = np.searchsorted(edges, pk, side="right")
        rows, ece = [], 0.0
        for b in np.unique(which):
            chunk = np.flatnonzero(which == b)
            mp, of = float(pk[chunk].mean()), float(yk[chunk].mean())
            rows.append({"mean_pred": round(mp, 5), "observed": round(of, 5), "n": len(chunk)})
            ece += len(chunk) / N * abs(mp - of)
        tables[name], eces[name], weights[name] = rows, ece, float(yk.mean())
    overall = sum(eces[c] * weights[c] for c in CLASSES) / sum(weights.values())
    return {"ece": float(overall), "ece_by_class": eces, "tables": tables}


def summarize(p: np.ndarray, y: np.ndarray) -> dict:
    cal = calibration(p, y)
    return {"log_loss": log_loss(p, y), "ece": cal["ece"], "ece_by_class": cal["ece_by_class"],
            "calibration": cal["tables"]}
