"""Held-out-by-date comparison: Bayesian hierarchical model vs historical averages."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import baseline, evaluate, model
from .data import load_balls, split_by_date


def run(test_years, train_years=None, warmup=300, draws=200, out: Path | None = None,
        max_test_balls=None) -> dict:
    df = load_balls()
    results = {"config": {"test_years": list(test_years), "train_years": train_years,
                          "warmup": warmup, "draws": draws, "classes": 8}, "folds": {}}
    pooled = {"bayes": [], "hist": [], "league": [], "y": []}
    for ty in test_years:
        train, test = split_by_date(df, ty, train_years)
        if max_test_balls:
            test = test.iloc[:max_test_balls]
        y = test["y"].to_numpy()
        t0 = time.time()
        bm = model.fit(train, warmup=warmup, draws=draws)
        fit_s = time.time() - t0
        preds = {
            "bayes": bm.predict(test),
            "historical_average": baseline.HistoricalAverage().fit(train).predict(test),
            "league_average": baseline.LeagueAverage().fit(train).predict(test),
        }
        seen_bat = test["batter"].isin(bm.batters).to_numpy()
        fold = {"n_train": len(train), "n_test": len(test), "fit_seconds": round(fit_s, 1),
                "train_dates": [str(train["date"].min().date()), str(train["date"].max().date())],
                "test_dates": [str(test["date"].min().date()), str(test["date"].max().date())],
                "model_diagnostics": bm.diagnostics,
                "share_test_balls_unseen_batter": float(1 - seen_bat.mean()),
                "methods": {n: evaluate.summarize(p, y) for n, p in preds.items()}}
        for ref in ("historical_average", "league_average"):
            d, lo, hi = evaluate.bootstrap_diff(preds["bayes"], preds[ref], y)
            fold[f"bayes_minus_{ref}_logloss"] = {"diff": d, "ci95": [lo, hi]}
        # sparse-data slice: balls where the batter had < 200 training balls
        counts = train["batter"].value_counts()
        sparse = test["batter"].map(counts).fillna(0).to_numpy() < 200
        if sparse.sum() > 50:
            fold["sparse_batter_slice"] = {
                "n": int(sparse.sum()),
                **{n: evaluate.log_loss(p[sparse], y[sparse]) for n, p in preds.items()}}
        results["folds"][str(ty)] = fold
        pooled["bayes"].append(preds["bayes"]); pooled["y"].append(y)
        pooled["hist"].append(preds["historical_average"])
        pooled["league"].append(preds["league_average"])
    P = {k: np.concatenate(v) for k, v in pooled.items()}
    results["pooled"] = {
        "n_test": len(P["y"]),
        "bayes": evaluate.summarize(P["bayes"], P["y"]),
        "historical_average": evaluate.summarize(P["hist"], P["y"]),
        "league_average": evaluate.summarize(P["league"], P["y"]),
    }
    d, lo, hi = evaluate.bootstrap_diff(P["bayes"], P["hist"], P["y"])
    results["pooled"]["bayes_minus_historical_logloss"] = {"diff": d, "ci95": [lo, hi]}
    results["pooled"]["bayes_beats_historical_logloss"] = bool(d < 0)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(results, indent=1))
    return results
