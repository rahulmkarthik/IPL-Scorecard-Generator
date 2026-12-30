# State: c4-bayesian-hierarchical (round 0, pre-review)
- Branch: c4-bayesian-hierarchical (in main checkout, no worktree: no other thread seen; main untouched)
- Last commit: see `git log -1`
- Done: bayes_ipl uv package (numpyro NUTS hierarchical multinomial logit), baselines, eval (log loss, ECE, block bootstrap), scorecard CLI, 6 offline tests, ruff clean, results/compare.json, READMEs, data provenance.
- Result: Bayes 1.6055 vs hist-avg 1.6723 vs league 1.6197 log loss (test 2020-22). Beats both; vs league only ~0.014.
- Open: Neon review (agy_review.sh) -> fix to 0 HIGH; draft PR; docs/handoffs/<branch>.html.
- Next: run review, record rounds here, push, `gh pr create --draft`.
- Gotchas: uv sync must run after src exists (--reinstall-package bayes-ipl); mps-run is a zsh function (use zsh -ic); Cricsheet license ok but repo CSV origin unverified; never merge.
