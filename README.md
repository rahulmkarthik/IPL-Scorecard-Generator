# IPL Scorecard Simulator

Simulates Indian Premier League (T20 cricket) scorecards ball by ball with a hierarchical Bayesian
model. Began as the final project for AMS561, Introduction to Computational Science.

```
cd bayes_ipl && uv run ipl-bayes scorecard
```

The first run fits the model (about a minute on a CPU). Options and method: [`bayes_ipl/README.md`](bayes_ipl/README.md).

## How it works

Each ball ends in one of eight ways: dot, 1, 2, 3, 4, 6, wicket or extra. The chances depend on the
batter and the bowler. Players with few balls are pulled towards the league average; players with
many are not. A match is simulated using only balls bowled before its date.

## How good is it?

Tested on 46,835 balls from 2020 to 2022, always training on earlier seasons only. Lower is better.

| Method | Log loss per ball |
|---|---|
| **This model** | **1.6055** |
| Simple smoothed average | 1.6066 |
| League average for everyone | 1.6198 |
| Raw career averages | 1.6723 |

It clearly beats raw averages. Its lead over a simple smoothed average is tiny, and its
probabilities are no better calibrated than a flat league average.

## Limits

Simulated first innings for 2022 average 158 runs; real ones averaged 171. Wickets match (6.1 each). The
model has no venue, innings, phase-of-play or match-situation effects. The origin of the CSV files in
`Datasets/` is not recorded; see the data section of the package README.

## The original project

The first simulator and the machine-learning notebooks are in [`legacy/`](legacy/README.md), with a list of
the errors found in them. They are not used any more.
