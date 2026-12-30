"""Log loss and calibration for multiclass ball-outcome probabilities."""
from __future__ import annotations

import numpy as np

from .data import CLASSES


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1.0)
    return float(-np.mean(np.log(p[np.arange(len(y)), y])))


def bootstrap_diff(p_a, p_b, y, n=500, seed=0, block=None):
    """Paired bootstrap (resampling whole matches is not available here; balls are resampled in
    blocks of 120 consecutive deliveries ~ one innings) of logloss(a) - logloss(b)."""
    rng = np.random.default_rng(seed)
    la = -np.log(np.clip(p_a[np.arange(len(y)), y], 1e-12, 1))
    lb = -np.log(np.clip(p_b[np.arange(len(y)), y], 1e-12, 1))
    d = la - lb
    block = block or 120
    nb = max(len(d) // block, 1)
    chunks = np.array_split(d, nb)
    means = [np.mean(np.concatenate([chunks[i] for i in rng.integers(0, nb, nb)]))
             for _ in range(n)]
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def calibration(p: np.ndarray, y: np.ndarray, bins: int = 10) -> dict:
    """One-vs-rest reliability per class using equal-count bins.

    ECE per class = sum_b (n_b/N) |mean_pred_b - observed_freq_b|. `ece` is the mean over
    classes weighted by class frequency. `tables` has the reliability points."""
    N = len(y)
    tables, eces, weights = {}, {}, {}
    for k, name in enumerate(CLASSES):
        pk, yk = p[:, k], (y == k).astype(float)
        order = np.argsort(pk)
        rows, ece = [], 0.0
        for chunk in np.array_split(order, bins):
            if len(chunk) == 0:
                continue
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
