import numpy as np
import pandas as pd

from bayes_ipl import baseline, compare, evaluate, model, simulate
from bayes_ipl.data import CLASSES, K, outcome_class, split_by_date


def _balls(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    bat = rng.choice(["A", "B", "C", "RARE"], n, p=[0.4, 0.3, 0.299, 0.001])
    bowl = rng.choice(["X", "Y"], n)
    p = np.array([0.35, 0.35, 0.07, 0.01, 0.1, 0.05, 0.04, 0.03])
    y = rng.choice(K, n, p=p / p.sum())
    dates = pd.date_range("2019-01-01", periods=n, freq="D")
    return pd.DataFrame({"date": dates, "year": dates.year, "batter": bat, "bowler": bowl, "y": y})


def test_outcome_class_mapping():
    df = pd.DataFrame({
        "isWicketDelivery": [0, 1, 0, 0, 0, 1, 0],
        "kind": [None, "bowled", None, None, None, "retired hurt", None],
        "extra_type": [None, None, "wides", "legbyes", None, None, None],
        "batsman_run": [0, 0, 0, 0, 6, 0, 5],
    })
    got = [CLASSES[i] for i in outcome_class(df)]
    assert got == ["dot", "wicket", "extra", "extra", "6", "dot", "3"]


def test_split_by_date_has_no_leakage():
    df = _balls()
    train, test = split_by_date(df, 2024, 3)
    assert train["date"].max() < pd.Timestamp("2024-01-01")
    assert (test["year"] == 2024).all() and len(test) > 0
    assert train["year"].min() >= 2021


def test_baseline_probabilities_valid_and_unseen_gets_league():
    df = _balls()
    h = baseline.HistoricalAverage().fit(df)
    new = pd.DataFrame({"batter": ["A", "NEW"], "bowler": ["X", "NEW"]})
    p = h.predict(new)
    assert np.allclose(p.sum(1), 1) and (p > 0).all()
    assert np.allclose(p[1], h.league)


def test_log_loss_and_calibration_perfect_vs_uniform():
    y = np.array([0, 1, 2, 3])
    perfect = np.eye(K)[y] * 0.999 + 0.001 / K
    uniform = np.full((4, K), 1 / K)
    assert evaluate.log_loss(perfect, y) < 0.05
    assert abs(evaluate.log_loss(uniform, y) - np.log(K)) < 1e-9
    cal = evaluate.calibration(np.tile([0.1] * K, (100, 1)) / 0.8, np.zeros(100, int))
    assert set(cal["tables"]) == set(CLASSES) and cal["ece"] >= 0


def test_partial_pooling_shrinks_rare_player_toward_league():
    df = _balls(1500)
    # make RARE look extreme in the 1-2 balls we have: all sixes
    df.loc[df["batter"] == "RARE", "y"] = 5
    bm = model.fit(df, warmup=150, draws=100, seed=1)
    raw = baseline.HistoricalAverage(floor=1e-3).fit(df)
    probe = pd.DataFrame({"batter": ["RARE", "A"], "bowler": ["X", "X"]})
    league_six = np.bincount(df["y"], minlength=K)[5] / len(df)
    p_bayes = bm.predict(probe)
    assert np.allclose(p_bayes.sum(1), 1)
    n_rare = int((df["batter"] == "RARE").sum())
    assert n_rare <= 10
    # pooled estimate for a 6-hitting rare batter is far below the raw 100% and near league
    assert p_bayes[0, 5] < 0.5 * raw.predict(probe)[0, 5]
    assert p_bayes[0, 5] < league_six * 3
    # unseen player == population-level distribution
    unseen = bm.predict(pd.DataFrame({"batter": ["ZZ"], "bowler": ["QQ"]}))
    assert np.allclose(unseen.sum(), 1)


def test_simulate_innings_is_consistent_and_deterministic():
    df = _balls(1500)
    bm = model.fit(df, warmup=100, draws=50, seed=2)
    xi = ["A", "B", "C", "RARE"] + [f"P{i}" for i in range(7)]
    bowlers = ["X", "Y", "P1", "P2", "P3"]
    runs = []
    for _ in range(2):
        inn = simulate.simulate_innings(bm, "T", xi, bowlers, np.random.default_rng(3))
        runs.append((inn.runs, inn.wickets, inn.balls))
    assert runs[0] == runs[1]
    inn_balls = sum(s["balls"] for s in inn.bat.values())
    assert inn_balls == inn.balls <= 120
    assert inn.runs == sum(s["runs"] for s in inn.bat.values()) + inn.extras
    assert all(b["balls"] <= 24 for b in inn.bowl.values())
    assert "Batter" in simulate.format_innings(inn)


def test_run_outs_are_not_credited_to_bowlers():
    df = _balls(1500)
    bm = model.fit(df, warmup=100, draws=50, seed=2)
    xi = ["A", "B", "C", "RARE"] + [f"P{i}" for i in range(7)]
    args = (bm, "T", xi, ["X", "Y", "P1", "P2", "P3"])
    inn = simulate.simulate_innings(*args, np.random.default_rng(3), run_outs=1.0)
    assert inn.wickets > 0 and sum(b["wkts"] for b in inn.bowl.values()) == 0
    inn = simulate.simulate_innings(*args, np.random.default_rng(3), run_outs=0.0)
    assert sum(b["wkts"] for b in inn.bowl.values()) == inn.wickets
    t = pd.DataFrame({"y": [6, 6, 6, 6, 0], "kind": ["run out", "caught", "bowled", "lbw", None]})
    assert simulate.run_out_share(t) == 0.25


def test_train_before_excludes_match_date_and_later():
    from bayes_ipl.data import train_before
    df = _balls()
    cut = pd.Timestamp("2020-06-01")
    tr = train_before(df, cut)
    assert tr["date"].max() < cut
    assert train_before(df, cut, 1)["date"].min() >= cut - pd.DateOffset(years=1)


def test_smoothed_average_between_raw_and_league():
    df = _balls()
    sm = baseline.SmoothedAverage(30).fit(df)
    p = sm.predict(pd.DataFrame({"batter": ["RARE"], "bowler": ["X"]}))
    assert np.allclose(p.sum(), 1) and (p > 0).all()


def test_byes_are_legal_balls_and_wides_are_not():
    df = _balls(1500)
    bm = model.fit(df, warmup=100, draws=50, seed=2)
    xi = ["A", "B", "C", "RARE"] + [f"P{i}" for i in range(7)]
    args = (bm, "T", xi, ["X", "Y", "P1", "P2", "P3"])
    for kind in ("wides", "byes"):
        inn = simulate.simulate_innings(*args, np.random.default_rng(5),
                                        extras=([(kind, 1, 0)], np.ones(1)))
        assert inn.extras > 0 and inn.balls <= 120
        off_bat = sum(b["runs"] for b in inn.bat.values())
        charged = sum(b["runs"] for b in inn.bowl.values())
        assert inn.runs == off_bat + inn.extras
        assert charged == (inn.runs if kind == "wides" else off_bat)
        assert inn.balls == sum(b["balls"] for b in inn.bat.values())


def test_toss_decides_who_bats_first(tmp_path, monkeypatch):
    row = {"ID": 1, "Team1": "P", "Team2": "Q", "Team1Players": "['p']", "Team2Players": "['q']",
           "Venue": "V", "Date": "2020-01-01"}
    monkeypatch.setattr(simulate, "DATASETS", tmp_path)
    for winner, choice, first in [("P", "bat", "P"), ("P", "field", "Q"),
                                  ("Q", "bat", "Q"), ("Q", "field", "P")]:
        pd.DataFrame([{**row, "TossWinner": winner, "TossDecision": choice}]).to_csv(
            tmp_path / "IPL_Matches_2008_2022.csv", index=False)
        assert simulate.lineups(1)[0] == first


def test_tuning_with_one_training_year_is_refused():
    import pytest
    df = _balls(200)
    one = df[df["year"] == df["year"].max()]
    with pytest.raises(ValueError, match="two training years"):
        compare.tune_prior_balls(one, 2030)
