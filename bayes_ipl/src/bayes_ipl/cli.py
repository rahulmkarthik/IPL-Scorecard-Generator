"""`ipl-bayes` command line: scorecard (simulate) and compare (evaluate)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from . import compare, model
from .data import load_balls, train_before
from .simulate import lineups, simulate_match

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"
MODEL_VERSION = 2  # raise this when the model or the outcome classes change
FINAL_2022 = 1312200  # Rajasthan Royals v Gujarat Titans, 2022 final


def cmd_scorecard(a):
    df = load_balls()
    date = lineups(a.match_id)[-1]
    cutoff = pd.Timestamp(date)  # fit only on deliveries strictly before the match date
    train = train_before(df, cutoff, a.train_years or None)
    if train.empty:
        raise SystemExit(f"No deliveries before {cutoff.date()} to train on; pick a later match.")
    key = train[["batter", "bowler", "y"]].to_csv(index=False).encode()
    data = hashlib.sha256(key).hexdigest()[:10]  # a changed CSV must not reuse an old fit
    path = ARTIFACTS / (f"posterior_v{MODEL_VERSION}_{data}_{cutoff.date()}_{a.train_years}y_{a.warmup}w_{a.draws}d"
                        f"_s{a.fit_seed}.npz")
    if path.exists() and not a.refit:
        bm = model.BayesModel.load(path)
    else:
        print(f"Fitting hierarchical model on {len(train)} balls (CPU NUTS)...", flush=True)
        bm = model.fit(train, warmup=a.warmup, draws=a.draws, seed=a.fit_seed)
        ARTIFACTS.mkdir(exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
        bm.save(tmp)
        tmp.replace(path)  # an interrupted save must not leave a broken cache
    print(simulate_match(bm, train, a.match_id, a.seed))


def cmd_compare(a):
    res = compare.run(a.test_years, a.train_years, a.warmup, a.draws, out=Path(a.out))
    p = res["pooled"]
    print(json.dumps({"n_test": p["n_test"],
                      **{m: {"log_loss": round(p[m]["log_loss"], 4), "ece": round(p[m]["ece"], 4)}
                         for m in ("bayes", "historical_average", "smoothed_average", "league_average")},
                      "bayes_minus_hist": p["bayes_minus_historical_logloss"],
                      "bayes_minus_smoothed": p["bayes_minus_smoothed_logloss"],
                      "bayes_minus_league": p["bayes_minus_league_logloss"]}, indent=1))


def main():
    ap = argparse.ArgumentParser(prog="ipl-bayes")
    sub = ap.add_subparsers(required=True)
    s = sub.add_parser("scorecard", help="simulate a scorecard")
    s.add_argument("--match-id", type=int, default=FINAL_2022)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--train-years", type=int, default=0, help="0 = all earlier history")
    s.add_argument("--warmup", type=int, default=1000)
    s.add_argument("--draws", type=int, default=800)
    s.add_argument("--fit-seed", type=int, default=0)
    s.add_argument("--refit", action="store_true")
    s.set_defaults(fn=cmd_scorecard)
    c = sub.add_parser("compare", help="held-out-by-date comparison vs historical averages")
    c.add_argument("--test-years", type=int, nargs="+", default=[2020, 2021, 2022])
    c.add_argument("--train-years", type=int, default=0, help="0 = all earlier history")
    c.add_argument("--warmup", type=int, default=1000)
    c.add_argument("--draws", type=int, default=800)
    c.add_argument("--out", default="results/compare.json")
    c.set_defaults(fn=cmd_compare)
    a = ap.parse_args()
    a.fn(a)
