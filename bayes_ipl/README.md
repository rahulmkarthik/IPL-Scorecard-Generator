# bayes_ipl — hierarchical Bayesian ball-outcome model (Milestone C4)

One command simulates a scorecard:

```
cd bayes_ipl && uv run ipl-bayes scorecard
```

(first run fits the model on CPU, ~1 min, and caches the posterior in `artifacts/`; it simulates the 2022 final lineups, training only on deliveries before that match's date, with the same 1000/800 sampler settings and full history as the evaluation. `--match-id` picks another match.)
Reproduce the evaluation: `uv run ipl-bayes compare` (defaults: test 2020-22, all earlier history, 1000/800; ~3 min CPU, writes `results/compare.json`).

## What the original simulator did (plain English)

`legacy/IPL_scorecard_simulator.py` is not a ball-by-ball simulator. It (1) takes the venue's historical average team score and standard deviation, (2) draws team totals from a normal distribution, a fresh draw for each batter, (3) gives each batter a share of that draw in proportion to career batting average, (4) splits 120 balls in proportion to strike rate, (5) splits wickets by each bowler's historical wicket count, and (6) hands out overs by a bowler "probability score" with a 4-over cap. Every player number is a raw historical average: a batter with 12 balls of history is trusted exactly as much as one with 3,000. It never produces probabilities for individual deliveries, so it cannot be scored with log loss directly; the comparison below expresses "historical averages" as ball-outcome probabilities.

## The model

Each delivery has 8 outcomes: dot, 1, 2, 3(+5), 4, 6, wicket (not "retired hurt"), extra (wide/no-ball/bye/leg-bye/penalty).
Multinomial logit, "dot" as reference class k=0:

`logit_k = alpha_k + s_bat_k * z_bat[batter,k] + s_bowl_k * z_bowl[bowler,k]`, `z ~ N(0,1)`, `s ~ HalfNormal(0.5)`, `alpha ~ N(0,2)`.

The spreads `s_*` are learned, so how hard players are pulled to the league rate is decided by the data (partial pooling): a batter with few balls stays near league average, one with thousands moves away. Inference is NUTS (numpyro/JAX, CPU, 1 chain; 1000 warmup / 800 draws), no divergences in any fold. Unseen players get z=0 (the model's median player).

Baselines: **smoothed_average** = add-k shrinkage of each player toward the league rate; **historical_average** = each player's raw career outcome rates combined as `p_bat * p_bowl / p_league` (floor 1e-3 for zero counts; league rate if the player is unseen) — the original simulator's "trust the raw average" logic as probabilities; **league_average** = one fixed distribution.

## Result: did the Bayesian model beat the averages?

**Yes against raw historical averages (large). Against a simple smoothed average it wins by a hair, and against a flat league average by a small margin.**

Expanding-window, split by date: train on everything before 1 Jan of the test year, test on that year (2020, 2021, 2022; 46,835 balls). Lower is better. CIs resample whole matches (paired log-loss difference).

| Method | Log loss | Calibration error (ECE) |
|---|---|---|
| **Bayesian hierarchical** | **1.6055** | 0.0087 |
| Smoothed average (add-k shrinkage toward league, k tuned on the last training year) | 1.6066 | 0.0111 |
| League average (constant) | 1.6198 | 0.0088 |
| Historical average (raw, unsmoothed) | 1.6723 | 0.0235 |

- Bayes − raw historical: −0.067 nats/ball (95% CI −0.084 to −0.053); largest for batters with <200 training balls.
- Bayes − smoothed average: −0.0011 (CI −0.0019 to −0.0004). Detectable when the three years are pooled (in 2020 and 2021 alone the interval includes zero) and practically negligible: **most of the benefit comes from shrinking toward the league rate, which a one-line add-k average also does.** The hierarchical model's extra value here is a learned shrinkage strength and posterior uncertainty, not much extra accuracy.
- Bayes − league: −0.0143 (CI −0.0163 to −0.0123). Real but under 1%: player identity explains little of ball-by-ball noise.
- Calibration: **no advantage over a flat league average.** Pooled ECE is tied (0.0087 vs 0.0088), and the league average is better in each year taken alone (0.0117 vs 0.0119, 0.0072 vs 0.0127, 0.0078 vs 0.0150). Equal predictions share a bin; an earlier version split them, which overstated the league average's ECE and wrongly favoured this model. No CI on ECE.
- Sampler: 1 chain, 1000 warmup / 800 draws, 0 divergences. Worst cases per fold: shared parameters (league rates and spreads) split-R-hat <= 1.02 and minimum ESS 84-125; player effects split-R-hat <= 1.02 and minimum ESS 194-393. Adequate for means, thin for tails. One chain cannot show disagreement between chains. (An earlier 500/300 run had R-hat up to 1.26 and ESS 14; log loss was the same to 3 decimals.)

Limitations: no venue, innings, over-phase, or match-state effects; player effects are static within the window; the raw "historical average" baseline is an *interpretation* of the original simulator as ball probabilities (the simulator itself works with team totals, not ball rates), so the 0.067 gap overstates the practical gain and the smoothed baseline is the fair comparison; unseen players are set to z=0 (the model's median player, softmax(alpha)), not averaged over z~N(0,1), which probably understates rare outcomes for newcomers (7-11% of test balls have an unseen batter); one chain only; wickets off wides and no-balls (47 of about 11,100) count as legal balls; the striker is always the one run out; all 1,000 run-outs in the data, 480 of them of the non-striker, count towards the striker's and bowler's wicket rates; runs completed on a wicket ball (336 cases with runs off the bat) are dropped; the intervals treat matches as independent although players recur across them; the simulator picks the top-5 bowlers by training volume with simple rotation, not real captaincy.

## Do simulated totals look like real ones?

Partly. Fit on seasons before 2022, then 20 simulated first innings for each of the 74 matches of 2022
(`uv run python scripts/totals_check.py`):

| First innings, 2022 | Simulated | Real |
|---|---|---|
| Runs | 157.9 | 171.1 (± 3.4) |
| Spread (standard deviation) | 24.3 | 29.0 |
| Wickets | 6.13 | 6.14 |
| Extras | 7.7 | 9.2 |

**Scores come out about 13 runs too low and too similar to each other.** Likely causes, not tested: the
model averages over all seasons since 2008, and it ignores the venue and the stage of the innings.

Wides and no-balls are bowled again and charged to the bowler. Byes and leg-byes are legal balls and are
not charged. Their run values are drawn from the training data. The toss decides who bats first.

## Data provenance and redistribution

Checked 2026-12-30. The repo does not record where any CSV came from.
- `Datasets/IPL_Ball_by_Ball_2008_2022.csv`, `Datasets/IPL_Matches_2008_2022.csv` (used here): layout matches the widely shared Kaggle "IPL complete dataset 2008–2022", which derives from Cricsheet — **likely, not verified**.
- `Datasets/deliveries.csv` (2023, not used here): column layout matches Cricsheet-derived ball-by-ball data — likely, not verified.
- `dataset.csv`, `csv2023.csv`, `matches.csv`: win-predictor style tables; source unknown.
- Cricsheet itself publishes match data under the [Open Data Commons Attribution License](https://cricsheet.org/licensing/) (ODC-By 1.0; its XML match files under CC BY 4.0): sharing and adaptation are allowed provided it is attributed, the license is stated, and original notices are kept.
- Conclusion: redistribution is allowed *if* the files really are Cricsheet-derived and carry attribution; because the actual origin of each file is unverified, treat redistribution as **unconfirmed** until the original download pages are located. Attribution: "Ball-by-ball data: Cricsheet (cricsheet.org), ODC-By 1.0." This milestone added no data files. The 20 MB ball-by-ball file already in the repo exceeds the 10 MB raw-data guideline; consider moving it to a download script.
