# State: c4-bayesian-hierarchical (after review round 1)
- Branch: c4-bayesian-hierarchical (main checkout, no worktree: no other thread seen; base branch untouched)
- Last commit: see `git log -1` (round-1 fixes commit)
- Done: bayes_ipl package (numpyro NUTS hierarchical multinomial logit), 3 baselines, log loss/ECE/bootstrap, scorecard CLI (no-leak cutoff = match date), 8 offline tests, ruff clean, results/compare.json, READMEs, data provenance.
- Result (test 2020-22): Bayes 1.6055; smoothed avg 1.6066; league 1.6197; raw hist avg 1.6723. Bayes wins big vs raw, ~0.001 vs smoothed.
- Reviews: Gemini Neon quota exhausted (429, resets ~4.5h) -> interim Opus Pass 2: 0 HIGH, 6 MED, all addressed or disclosed. NEON REVIEW STILL OWED before merge.
- Open: Neon re-run: ~/dev/_playbook/scripts/agy_review.sh <repo> <base>
- Update 2026-12-30 (owner decision): Bayesian model is now the main simulator; the original code moved to legacy/ with a list of its errors; simulated run-outs no longer credited to bowlers; README rewritten. Neon review must cover this too.
- Next: none for C4 (draft PR open). Human merges.
- Gotchas: uv sync --reinstall-package bayes-ipl if import fails; mps-run is a zsh function (zsh -ic); rm -rf is hook-blocked; repo CSV origin unverified (Cricsheet = ODC-By).
