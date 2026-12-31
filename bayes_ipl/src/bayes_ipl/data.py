"""Load ball-by-ball data and map each delivery to one of K outcome classes."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["dot", "1", "2", "3", "4", "6", "wicket", "extra"]
K = len(CLASSES)
DATASETS = Path(__file__).resolve().parents[3] / "Datasets"
RETIRED = {"retired hurt"}  # not out; "retired out" is a wicket


def outcome_class(df: pd.DataFrame) -> np.ndarray:
    """Return the class index per delivery.

    Wicket (not "retired hurt") beats everything; any wide/no-ball/bye/leg-bye/penalty
    delivery is "extra" (the bat-run detail on a no-ball is dropped); otherwise bat runs
    0/1/2/3(or 5)/4/6. Run-outs count as wickets for the striker and bowler, and any runs completed
    on a wicket ball are dropped (both listed in the README).
    """
    wicket = (df["isWicketDelivery"] == 1) & ~df["kind"].isin(RETIRED)
    extra = df["extra_type"].notna()
    runs = df["batsman_run"].to_numpy()
    bat = np.select(
        [runs == 0, runs == 1, runs == 2, (runs == 3) | (runs == 5), runs == 4, runs >= 6],
        [0, 1, 2, 3, 4, 5],
        default=0,
    )
    return np.where(wicket, 6, np.where(extra, 7, bat))


def load_balls(datasets: Path | None = None) -> pd.DataFrame:
    """Ball-by-ball 2008-2022 joined to match dates. Columns: date, year, match_id, batter,
    bowler, y (class index), kind (dismissal type, NaN if none), extra_type, extras_run,
    batsman_run. Sorted by date."""
    d = Path(datasets) if datasets else DATASETS
    balls = pd.read_csv(
        d / "IPL_Ball_by_Ball_2008_2022.csv",
        na_values=["NA"],
        keep_default_na=True,
        usecols=["ID", "innings", "overs", "ballnumber", "batter", "bowler", "extra_type",
                 "batsman_run", "extras_run", "isWicketDelivery", "kind"],
    )
    matches = pd.read_csv(d / "IPL_Matches_2008_2022.csv", usecols=["ID", "Date"])
    balls = balls[balls["innings"].isin([1, 2])].merge(matches, on="ID", how="inner")
    balls["date"] = pd.to_datetime(balls["Date"])
    out = pd.DataFrame(
        {
            "match_id": balls["ID"],
            "date": balls["date"],
            "year": balls["date"].dt.year,
            "innings": balls["innings"],
            "over": balls["overs"],
            "ball": balls["ballnumber"],
            "batter": balls["batter"].astype(str),
            "bowler": balls["bowler"].astype(str),
            "y": outcome_class(balls),
            "kind": balls["kind"],
            "extra_type": balls["extra_type"],
            "extras_run": balls["extras_run"],
            "batsman_run": balls["batsman_run"],
        }
    )
    return out.sort_values(["date", "match_id", "innings", "over", "ball"]).reset_index(drop=True)


def split_by_date(df: pd.DataFrame, test_year: int, train_years: int | None):
    """Train = deliveries strictly before 1 Jan of test_year (optionally only the last
    `train_years` years); test = deliveries in test_year. Splits are by date, never random."""
    cut = pd.Timestamp(year=test_year, month=1, day=1)
    train = df[df["date"] < cut]
    if train_years and train_years > 0:  # 0/None = all earlier history
        train = train[train["year"] >= test_year - train_years]
    test = df[df["year"] == test_year]
    return train, test


def train_before(df: pd.DataFrame, cutoff: pd.Timestamp, train_years: int | None = None):
    """All deliveries strictly before `cutoff` (optionally only the last `train_years` years)."""
    train = df[df["date"] < cutoff]
    if train_years and train_years > 0:  # 0/None = all earlier history
        train = train[train["date"] >= cutoff - pd.DateOffset(years=train_years)]
    return train
