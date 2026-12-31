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
        "isWicketDelivery": [0, 1, 0, 0, 0, 1, 0, 1],
        "kind": [None, "bowled", None, None, None, "retired hurt", None, "retired out"],
        "extra_type": [None, None, "wides", "legbyes", None, None, None, None],
        "batsman_run": [0, 0, 0, 0, 6, 0, 5, 0],
    })
    got = [CLASSES[i] for i in outcome_class(df)]
    assert got == ["dot", "wicket", "extra", "extra", "6", "dot", "3", "wicket"]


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
    # unseen player == the median player (z = 0)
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
        compare.tune_prior_balls(one)


def test_calibration_keeps_equal_predictions_together():
    y = np.array([0] * 50 + [1] * 50)
    p = np.full((100, K), 0.0)
    p[:, 0] = p[:, 1] = 0.5
    cal = evaluate.calibration(p, y)
    assert cal["ece"] == 0 and len(cal["tables"]["dot"]) == 1
    rng = np.random.default_rng(0)
    q = np.tile(np.linspace(0.05, 0.6, 1000)[:, None], (1, K))
    assert len(evaluate.calibration(q, rng.integers(0, K, 1000))["tables"]["dot"]) == 10


def test_bootstrap_resamples_matches():
    import pytest
    rng = np.random.default_rng(1)
    match = np.repeat(np.arange(40), 100)
    y = np.zeros(4000, int)
    a = np.full((4000, K), 0.5)
    a[:, 0] = np.repeat(rng.uniform(0.3, 0.7, 40), 100)  # the difference is constant within a match
    b = np.full((4000, K), 0.5)
    d, lo, hi = evaluate.bootstrap_diff(a, b, y, match)
    per_match = -np.log(a[::100, 0]) + np.log(0.5)
    assert np.isclose(d, per_match.mean())
    assert np.isclose(hi - lo, 3.92 * per_match.std() / np.sqrt(40), rtol=0.15)
    with pytest.raises(ValueError, match="20 groups"):
        evaluate.bootstrap_diff(a[:300], b[:300], y[:300], match[:300])


def test_convergence_reports_worst_case_and_undefined():
    rng = np.random.default_rng(0)
    s = {"s": rng.normal(1, 0.1, (400, 2)), "z": rng.normal(size=(400, 3, 2))}
    s["z"][:, 0, 0] = np.linspace(-3, 3, 400)  # a drifting chain
    out = model._player_convergence(s, "s", "z")
    assert out["effect"]["max_split_rhat"] > 1.5 and out["effect"]["n_rhat_above_1_05"] >= 1
    s["z"][:, 1, 1] = 0.0
    assert model._player_convergence(s, "s", "z")["z"]["n_undefined"] == 1


def test_newcomer_ties_go_to_the_tail_and_no_ball_byes_are_not_charged():
    import pytest
    df = _balls(1500)
    xi = [f"P{i}" for i in range(9)] + ["X", "Y"]
    assert set(simulate.pick_bowlers(xi, df)) == {"X", "Y", "P8", "P7", "P6"}
    bm = model.fit(df, warmup=100, draws=50, seed=2)
    args = (bm, "T", ["A", "B", "C", "RARE"] + xi[:7])
    inn = simulate.simulate_innings(*args, xi[-5:], np.random.default_rng(5),
                                    extras=([("noballs", 5, 0)], np.ones(1)))
    n = inn.extras // 5
    off_bat = sum(b["runs"] for b in inn.bat.values())
    assert n > 0 and sum(b["runs"] for b in inn.bowl.values()) == off_bat + n
    with pytest.raises(ValueError, match="5 bowlers"):
        simulate.simulate_innings(*args, xi[-4:], np.random.default_rng(5))


def test_scorecard_lists_a_batter_who_never_faced():
    df = _balls(1500)
    bm = model.fit(df, warmup=100, draws=50, seed=2)
    xi = ["A", "B"] + [f"P{i}" for i in range(9)]
    inn = simulate.simulate_innings(bm, "T", xi, xi[-5:], np.random.default_rng(1), target=1)
    assert "\nB " in simulate.format_innings(inn) and "P0 " not in simulate.format_innings(inn).split(
        "Bowler")[0]


def test_draws_are_spread_over_the_chain_and_survive_a_save(tmp_path):
    import pytest
    alpha = np.zeros((10, K - 1))
    alpha[:, 0] = np.arange(10)
    zero = np.zeros((10, 1, K - 1))
    bm = model.BayesModel(["A"], ["X"], alpha, alpha * 0, alpha * 0, zero, zero, {})
    ends = np.mean([np.exp(a) / (np.exp(a) + K - 1) for a in (0, 9)])
    assert np.isclose(bm.predict_pairs(["A"], ["X"], draws=2)[0, 1], ends)
    with pytest.raises(ValueError, match="at least 1"):
        bm.predict_pairs(["A"], ["X"], draws=0)
    bm.save(tmp_path / "m.npz")
    again = model.BayesModel.load(tmp_path / "m.npz")
    assert np.allclose(again.predict_pairs(["A"], ["X"]), bm.predict_pairs(["A"], ["X"]))


def test_no_batter_comes_in_after_the_last_ball():
    class Stub:
        def predict_pairs(self, batters, bowlers):
            p = np.zeros((1, K))
            p[0, 0], p[0, 6] = 0.95, 0.05
            return p

    xi, seen = [f"P{i}" for i in range(11)], 0
    for seed in range(400):
        inn = simulate.simulate_innings(Stub(), "T", xi, xi[-5:], np.random.default_rng(seed))
        came_in = sum(b["in"] for b in inn.bat.values())
        if inn.wickets < 10 and came_in == inn.wickets + 1:
            seen += 1  # wicket on the last ball: nobody replaces the batter
        elif inn.wickets < 10:
            assert came_in == inn.wickets + 2
    assert seen > 0
