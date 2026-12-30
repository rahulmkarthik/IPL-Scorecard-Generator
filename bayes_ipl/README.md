# bayes_ipl — hierarchical Bayesian ball-outcome model (Milestone C4)

One command simulates a scorecard:

```
cd bayes_ipl && uv run ipl-bayes scorecard
```

(first run fits the model on CPU, ~15 s, and caches the posterior in `artifacts/`; it simulates the 2022 final lineups using only data from before 2022-01-01.)
Reproduce the evaluation: `uv run ipl-bayes compare --test-years 2020 2021 2022 --train-years 0 --warmup 500 --draws 300` (~2 min CPU, writes `results/compare.json`).

## What the current simulator does (plain English)

`IPL_scorecard_simulator.py` is not a ball-by-ball simulator. It (1) takes the venue's historical average team score and standard deviation, (2) draws one team total from a normal distribution, (3) splits that total across batters in proportion to each batter's career batting average, (4) splits 120 balls in proportion to strike rate, (5) splits wickets by each bowler's historical wicket count, and (6) hands out overs by a bowler "probability score" with a 4-over cap. Every player number is a raw historical average: a batter with 12 balls of history is trusted exactly as much as one with 3,000. It never produces probabilities for individual deliveries, so it cannot be scored with log loss directly; the comparison below expresses "historical averages" as ball-outcome probabilities.

## The model

Each delivery has 8 outcomes: dot, 1, 2, 3(+5), 4, 6, wicket (not retirements), extra (wide/no-ball/bye/leg-bye/penalty).
Multinomial logit, "dot" as reference class k=0:

`logit_k = alpha_k + s_bat_k * z_bat[batter,k] + s_bowl_k * z_bowl[bowler,k]`, `z ~ N(0,1)`, `s ~ HalfNormal(0.5)`, `alpha ~ N(0,2)`.

The spreads `s_*` are learned, so how hard players are pulled to the league rate is decided by the data (partial pooling): a batter with few balls stays near league average, one with thousands moves away. Inference is NUTS (numpyro/JAX, CPU, 1 chain; 500 warmup / 300 draws), no divergences in any fold. Unseen players get the league-level distribution.

Baselines: **historical_average** = each player's raw career outcome rates combined as `p_bat * p_bowl / p_league` (floor 1e-3 for zero counts; league rate if the player is unseen) — the current simulator's "trust the raw average" logic as probabilities; **league_average** = one fixed distribution.

## Result: did the Bayesian model beat the averages? Yes vs. historical averages; only narrowly vs. a flat league average.

Expanding-window, split by date: train on everything before 1 Jan of the test year, test on that year (2020, 2021, 2022; 46,835 balls). Lower is better.

| Method | Log loss | Calibration error (ECE) |
|---|---|---|
| **Bayesian hierarchical** | **1.6055** | **0.0087** |
| Historical average (raw) | 1.6723 | 0.0234 |
| League average (constant) | 1.6197 | 0.0106 |

- Bayes − historical: −0.067 nats/ball (95% block-bootstrap CI −0.082 to −0.053). Clear win, largest for batters with <200 training balls (e.g. 2022: 1.650 vs 1.925).
- Bayes − league: about −0.014 nats/ball, CI excludes zero in every fold (e.g. −0.020 to −0.013 in 2020) — real but small (<1%). Ball outcomes are mostly noise; player identity explains little of it.
- Calibration: Bayes is the best overall, but the constant league rate is slightly better calibrated for wicket probability (ECE 0.0028 vs 0.0042).
- Raw historical averages are *worse than ignoring players entirely* — that is the case for partial pooling.

Limitations: no venue, innings, over-phase, or match-state effects (so no pitch/powerplay/death-over modeling); player effects are static within a training window; the "historical average" baseline is deliberately unsmoothed, so it is a faithful stand-in for the current simulator, not the best possible non-Bayesian method (an empirically shrunk average would likely close part of the gap to Bayes); one chain only; extras are simulated as +1 run off a non-counted ball; wickets are credited to the bowler including run-outs; bootstrap resamples 120-ball blocks, not whole matches; the simulator picks the top-5 bowlers by training volume with a simple rotation, not real captaincy.

## Data provenance and redistribution

Checked 2026-12-30. The repo does not record where any CSV came from.
- `Datasets/IPL_Ball_by_Ball_2008_2022.csv`, `Datasets/IPL_Matches_2008_2022.csv` (used here): layout matches the widely shared Kaggle "IPL complete dataset 2008–2022", which derives from Cricsheet — **likely, not verified**.
- `Datasets/deliveries.csv` (2023, not used here): column layout matches Cricsheet-derived ball-by-ball data — likely, not verified.
- `dataset.csv`, `csv2023.csv`, `matches.csv`: win-predictor style tables; source unknown.
- Cricsheet itself publishes match data under the [Open Data Commons Attribution License](https://cricsheet.org/licensing/) (ODC-By 1.0; its XML match files under CC BY 4.0): sharing and adaptation are allowed provided it is attributed, the license is stated, and original notices are kept.
- Conclusion: redistribution is allowed *if* the files really are Cricsheet-derived and carry attribution; because the actual origin of each file is unverified, treat redistribution as **unconfirmed** until the original download pages are located. Attribution: "Ball-by-ball data: Cricsheet (cricsheet.org), ODC-By 1.0." This milestone added no data files. The 20 MB ball-by-ball file already in the repo exceeds the 10 MB raw-data guideline; consider moving it to a download script.
