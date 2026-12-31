"""Ball-by-ball innings simulation from the Bayesian model, printed as a scorecard."""
from __future__ import annotations

import ast
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import CLASSES, DATASETS
from .model import BayesModel

RUNS = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 6}
NO_BALL_COUNT = ("wides", "noballs")  # bowled again; byes and leg-byes are legal deliveries
W, X = CLASSES.index("wicket"), CLASSES.index("extra")


@dataclass
class Innings:
    team: str
    runs: int = 0
    wickets: int = 0
    balls: int = 0
    extras: int = 0
    bat: dict = field(default_factory=dict)
    bowl: dict = field(default_factory=dict)


def pick_bowlers(xi: list[str], train: pd.DataFrame, n: int = 5) -> list[str]:
    """The n players of the XI with the most balls bowled in the training data. Ties (newcomers with
    none) go to the end of the batting order, where specialist bowlers bat."""
    c = train["bowler"].value_counts()
    return sorted(xi, key=lambda p: (-int(c.get(p, 0)), -xi.index(p)))[:n]


def run_out_share(train: pd.DataFrame) -> float:
    """Fraction of wickets in the training data that were run-outs (not credited to a bowler)."""
    kinds = train.loc[train["y"] == W, "kind"]
    return float((kinds == "run out").mean()) if len(kinds) else 0.0


def extras_table(train: pd.DataFrame) -> tuple[list[tuple[str, int, int]], np.ndarray]:
    """Observed (type, extra runs, bat runs) for the "extra" class and their frequencies."""
    d = train[(train["y"] == X) & (train["extra_type"] != "penalty")]
    c = d.groupby(["extra_type", "extras_run", "batsman_run"]).size()
    if not len(c):
        return [("wides", 1, 0)], np.ones(1)
    return [(t, int(e), int(b)) for t, e, b in c.index], (c / c.sum()).to_numpy()


def simulate_innings(model: BayesModel, team: str, xi: list[str], bowlers: list[str],
                     rng: np.random.Generator, target: int | None = None,
                     run_outs: float = 0.0, extras=None) -> Innings:
    """``run_outs``: chance that a wicket is a run-out. The striker is always the one out.
    ``extras``: an ``extras_table``; without it every extra is a one-run wide."""
    if len(set(bowlers)) < 5 or len(xi) < 2:
        raise ValueError("need at least 5 bowlers (4 overs each) and 2 batters")
    kinds, freq = extras if extras is not None else ([("wides", 1, 0)], np.ones(1))
    inn = Innings(team)
    inn.bat = {p: {"runs": 0, "balls": 0, "4s": 0, "6s": 0, "out": "", "in": False} for p in xi}
    inn.bowl = {b: {"balls": 0, "runs": 0, "wkts": 0} for b in bowlers}
    pcache: dict[tuple[str, str], np.ndarray] = {}
    striker, non, nxt = xi[0], xi[1], 2
    inn.bat[striker]["in"] = inn.bat[non]["in"] = True
    last = None
    for over in range(20):
        avail = [b for b in bowlers if b != last and inn.bowl[b]["balls"] < 24]
        bowler = min(avail, key=lambda b: (inn.bowl[b]["balls"], rng.random()))
        last = bowler
        legal = 0
        while legal < 6:
            key = (striker, bowler)
            if key not in pcache:
                pcache[key] = model.predict_pairs([striker], [bowler])[0]
            k = int(rng.choice(len(CLASSES), p=pcache[key]))
            if k == X:
                kind, ex, bat = kinds[int(rng.choice(len(kinds), p=freq))]
                inn.runs += ex + bat; inn.extras += ex
                inn.bat[striker]["runs"] += bat  # only a no-ball can also have bat runs
                inn.bat[striker]["4s"] += int(bat == 4)
                inn.bat[striker]["6s"] += int(bat == 6)
                if kind in NO_BALL_COUNT:
                    # byes run off a no-ball are extras but are not charged to the bowler
                    inn.bowl[bowler]["runs"] += (1 if kind == "noballs" else ex) + bat
                    ran = ex - 1 + bat  # the first run is the penalty, not a run between wickets
                    inn.bat[striker]["balls"] += int(kind == "noballs")
                else:  # bye or leg-bye: legal ball, runs not charged to the bowler
                    ran = ex
                    legal += 1; inn.balls += 1
                    inn.bat[striker]["balls"] += 1
                    inn.bowl[bowler]["balls"] += 1
                if ran % 2:
                    striker, non = non, striker
            else:
                legal += 1; inn.balls += 1
                inn.bat[striker]["balls"] += 1
                inn.bowl[bowler]["balls"] += 1
                if k == W:
                    inn.wickets += 1
                    if rng.random() < run_outs:
                        inn.bat[striker]["out"] = "run out"
                    else:
                        inn.bowl[bowler]["wkts"] += 1
                        inn.bat[striker]["out"] = f"b {bowler}"
                    if inn.wickets == 10 or nxt >= len(xi) or inn.balls == 120:
                        return inn
                    striker, nxt = xi[nxt], nxt + 1
                    inn.bat[striker]["in"] = True
                else:
                    r = RUNS[k]
                    inn.runs += r; inn.bowl[bowler]["runs"] += r
                    inn.bat[striker]["runs"] += r
                    inn.bat[striker]["4s"] += int(k == 4)
                    inn.bat[striker]["6s"] += int(k == 5)
                    if r % 2:
                        striker, non = non, striker
            if target is not None and inn.runs >= target:
                return inn
        striker, non = non, striker
    return inn


def format_innings(inn: Innings) -> str:
    head = f"{inn.team}  {inn.runs}/{inn.wickets}  ({inn.balls // 6}.{inn.balls % 6} ov, "
    head += f"extras {inn.extras})"
    lines = [head, f"{'Batter':<20}{'R':>4}{'B':>5}{'4s':>4}{'6s':>4}  Out"]
    for p, s in inn.bat.items():
        if s["in"]:
            out = s["out"] or "not out"
            lines.append(f"{p:<20}{s['runs']:>4}{s['balls']:>5}{s['4s']:>4}{s['6s']:>4}  {out}")
    lines.append(f"{'Bowler':<20}{'O':>5}{'R':>5}{'W':>3}")
    for b, s in inn.bowl.items():
        lines.append(f"{b:<20}{s['balls'] // 6}.{s['balls'] % 6:<3}{s['runs']:>5}{s['wkts']:>3}")
    return "\n".join(lines)


def lineups(match_id: int):
    m = pd.read_csv(DATASETS / "IPL_Matches_2008_2022.csv")
    rows = m[m["ID"] == match_id]
    if rows.empty:
        raise SystemExit(f"No match with ID {match_id} in the 2008-2022 data.")
    r = rows.iloc[0]
    sides = [(r["Team1"], ast.literal_eval(r["Team1Players"])),
             (r["Team2"], ast.literal_eval(r["Team2Players"]))]
    # The side that batted first, from the toss.
    if (r["TossWinner"] == r["Team1"]) != (r["TossDecision"] == "bat"):
        sides.reverse()
    return (*sides[0], *sides[1], r["Venue"], r["Date"])


def simulate_match(model: BayesModel, train: pd.DataFrame, match_id: int, seed: int) -> str:
    t1, xi1, t2, xi2, venue, date = lineups(match_id)
    rng = np.random.default_rng(seed)
    kw = {"run_outs": run_out_share(train), "extras": extras_table(train)}
    a = simulate_innings(model, t1, xi1, pick_bowlers(xi2, train), rng, **kw)
    b = simulate_innings(model, t2, xi2, pick_bowlers(xi1, train), rng, target=a.runs + 1, **kw)
    if b.runs > a.runs:
        res = f"{t2} won by {10 - b.wickets} wickets"
    elif a.runs > b.runs:
        res = f"{t1} won by {a.runs - b.runs} runs"
    else:
        res = "Tie"
    head = f"SIMULATED (Bayesian hierarchical model) - {t1} v {t2}, {venue}, lineups of {date}"
    return "\n\n".join([head, format_innings(a), format_innings(b), f"Result: {res}"])
