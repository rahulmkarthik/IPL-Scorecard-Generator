"""Compare simulated with real 2022 first innings; the fit uses only balls before 2022."""
import numpy as np
import pandas as pd

from bayes_ipl import model, simulate
from bayes_ipl.data import DATASETS, RETIRED, load_balls, train_before

RUNS_PER_MATCH = 20

train = train_before(load_balls(), pd.Timestamp("2022-01-01"), None)
bm = model.fit(train, warmup=1000, draws=800)
exact, cache = bm.predict_pairs, {}


def cached(batters, bowlers):
    key = (batters[0], bowlers[0])
    if key not in cache:
        cache[key] = exact(batters, bowlers)
    return cache[key]


bm.predict_pairs = cached
matches = pd.read_csv(DATASETS / "IPL_Matches_2008_2022.csv")
ids = matches[pd.to_datetime(matches["Date"]).dt.year == 2022]["ID"].tolist()
kw = {"run_outs": simulate.run_out_share(train), "extras": simulate.extras_table(train)}
rng = np.random.default_rng(0)
sim, first_side = [], {}
for i in ids:
    t1, x1, _, x2, *_ = simulate.lineups(i)
    first_side[i] = t1
    bowlers = simulate.pick_bowlers(x2, train)
    for _ in range(RUNS_PER_MATCH):
        n = simulate.simulate_innings(bm, t1, x1, bowlers, rng, **kw)
        sim.append((n.runs, n.wickets, n.extras))

balls = pd.read_csv(DATASETS / "IPL_Ball_by_Ball_2008_2022.csv", na_values=["NA"])
balls["wicket"] = (balls["isWicketDelivery"] == 1) & ~balls["kind"].isin(RETIRED)
g = balls[(balls["innings"] == 1) & balls["ID"].isin(ids)].groupby("ID")
real = g.agg(runs=("total_run", "sum"), wickets=("wicket", "sum"),
             extras=("extras_run", "sum"))
side = g["BattingTeam"].first()
print(f"{len(ids)} matches; side batting first agrees in {sum(side[i] == first_side[i] for i in ids)}")
s = pd.DataFrame(sim, columns=["runs", "wickets", "extras"])
print(pd.DataFrame({"simulated": s.mean(), "real": real.mean(), "real_se": real.sem(),
                    "simulated_sd": s.std(), "real_sd": real.std()}).round(2))
