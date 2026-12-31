"""Historical-average baseline: the logic of the original simulator expressed as ball-outcome
probabilities. Each player's raw career rates (no shrinkage) are combined multiplicatively with
the league rate (p ∝ p_bat * p_bowl / p_league). Players never seen get the league rate."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import K

EPS = 1e-3  # floor so an unseen outcome in a player's raw history is not probability zero


def _rates(df: pd.DataFrame, key: str) -> dict[str, np.ndarray]:
    counts = pd.crosstab(df[key], df["y"]).reindex(columns=range(K), fill_value=0)
    return {k: row.to_numpy(float) for k, row in counts.iterrows()}


class HistoricalAverage:
    def __init__(self, floor: float = EPS):
        self.floor = floor

    def fit(self, train: pd.DataFrame) -> HistoricalAverage:
        self.league = np.bincount(train["y"], minlength=K) / len(train)
        self.bat = _rates(train, "batter")
        self.bowl = _rates(train, "bowler")
        return self

    def _p(self, table, name):
        c = table.get(name)
        if c is None or c.sum() == 0:
            return self.league
        return np.maximum(c / c.sum(), self.floor)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        cache: dict[tuple[str, str], np.ndarray] = {}
        out = np.empty((len(df), K))
        for i, (b, w) in enumerate(zip(df["batter"], df["bowler"])):
            p = cache.get((b, w))
            if p is None:
                p = self._p(self.bat, b) * self._p(self.bowl, w)
                p = np.divide(p, self.league, out=np.zeros(K), where=self.league > 0)
                p = p / p.sum()
                cache[(b, w)] = p
            out[i] = p
        return out


class LeagueAverage:
    def fit(self, train: pd.DataFrame) -> LeagueAverage:
        self.league = np.bincount(train["y"], minlength=K) / len(train)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.tile(self.league, (len(df), 1))


class SmoothedAverage(HistoricalAverage):
    """Stronger non-Bayesian baseline: each player's rates are shrunk toward the league rate with
    `prior_balls` pseudo-observations (add-k smoothing, k tuned on the training years only)."""

    def __init__(self, prior_balls: float = 30.0):
        self.prior_balls = prior_balls
        self.floor = 0.0

    def _p(self, table, name):
        c = table.get(name)
        if c is None:
            return self.league
        return (c + self.prior_balls * self.league) / (c.sum() + self.prior_balls)
