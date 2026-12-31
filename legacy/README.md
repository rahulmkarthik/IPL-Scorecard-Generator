# Original course project (retired)

Kept for the record. Do not use its numbers; use [`bayes_ipl`](../bayes_ipl/README.md) instead.
Run the scripts from the repository root, because they read `Datasets/...`. The notebooks need
their dataset paths changed to `../Datasets/...`.

Problems found in `IPL_scorecard_simulator.py`:

| Problem | Effect |
|---|---|
| A misplaced bracket in the wides and no-balls filter (`(a) | b == c`) | Economy, bowling strike rate and wides-and-no-balls per over count wides and no-balls as legal balls. For JJ Bumrah, 0 were excluded instead of 93 |
| Every wicket on a bowler's delivery is credited to the bowler | Run-outs are included: 161 instead of 148 for Bumrah |
| Match totals have one row per innings and are merged on match ID only | Every ball appears once per innings, so usually twice. Counts such as wickets are doubled; most ratios are not. The Bumrah figures above are true counts, without this doubling |
| Economy leaves out all extras | Wides and no-balls count against a bowler, so economy is too low |
| `~isna().astype(int)` for the 2023 data | The wicket flag is -2 or -1 instead of 0 or 1 |
| 1 is added to every innings total | Totals are one run too high |
| Team total drawn from a venue average, afresh for each batter, who gets a share by career average | Not a ball-by-ball simulation, and players with few balls get extreme values |
| Averages use every season, including later ones | A past match is simulated with information from after it |
