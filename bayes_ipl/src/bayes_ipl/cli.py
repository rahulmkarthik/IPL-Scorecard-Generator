"""`ipl-bayes` command line: scorecard (simulate) and compare (evaluate)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import compare, model
from .data import load_balls, split_by_date
from .simulate import simulate_match

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"
FINAL_2022 = 1312200  # Rajasthan Royals v Gujarat Titans, 2022 final


def cmd_scorecard(a):
    df = load_balls()
    train, _ = split_by_date(df, 2022, a.train_years)  # fit only on data before the match
    path = ARTIFACTS / f"posterior_{a.train_years}y_{a.draws}d.npz"
    if path.exists() and not a.refit:
        bm = model.BayesModel.load(path)
    else:
        print(f"Fitting hierarchical model on {len(train)} balls (CPU NUTS)...", flush=True)
        bm = model.fit(train, warmup=a.warmup, draws=a.draws)
        ARTIFACTS.mkdir(exist_ok=True)
        bm.save(path)
    print(simulate_match(bm, train, a.match_id, a.seed))


def cmd_compare(a):
    res = compare.run(a.test_years, a.train_years, a.warmup, a.draws, out=Path(a.out))
    p = res["pooled"]
    print(json.dumps({"n_test": p["n_test"],
                      **{m: {"log_loss": round(p[m]["log_loss"], 4), "ece": round(p[m]["ece"], 4)}
                         for m in ("bayes", "historical_average", "league_average")},
                      "bayes_minus_hist": p["bayes_minus_historical_logloss"]}, indent=1))


def main():
    ap = argparse.ArgumentParser(prog="ipl-bayes")
    sub = ap.add_subparsers(required=True)
    s = sub.add_parser("scorecard", help="simulate a scorecard")
    s.add_argument("--match-id", type=int, default=FINAL_2022)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--train-years", type=int, default=3)
    s.add_argument("--warmup", type=int, default=300)
    s.add_argument("--draws", type=int, default=200)
    s.add_argument("--refit", action="store_true")
    s.set_defaults(fn=cmd_scorecard)
    c = sub.add_parser("compare", help="held-out-by-date comparison vs historical averages")
    c.add_argument("--test-years", type=int, nargs="+", default=[2022])
    c.add_argument("--train-years", type=int, default=3)
    c.add_argument("--warmup", type=int, default=300)
    c.add_argument("--draws", type=int, default=200)
    c.add_argument("--out", default="results/compare.json")
    c.set_defaults(fn=cmd_compare)
    a = ap.parse_args()
    a.fn(a)
