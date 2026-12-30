IPL Scorecard Simulator

AMS561: Introduction to Computational Science – Final Project
Prepared and presented by Rahul Karthik (SB ID: 115691575)

📜 Overview

This project implements a statistical and probability-based simulator for Indian Premier League (IPL) T20 matches. It predicts player scores, wickets, extras, and the overall match outcome to generate realistic match scorecards. While a machine learning approach was initially explored, it was later discarded due to the complexity of encoding categorical variables. (An experimental ML notebook is included but is not relevant to the core project.)

🏏 Background: T20 Cricket & the IPL

Cricket is a bat-and-ball sport similar to baseball, played in several formats—Test, ODI, and T20. Since 2008, the Indian Premier League (IPL) has become the world’s biggest T20 franchise league. This project focuses on simulating T20 match scorecards and outcomes using data-driven statistical methods.

🎯 Project Scope

Datasets: Comprehensive ball-by-ball, match details, and result data from past IPL seasons.

Goal: Simulate realistic IPL matches and produce scorecards.

Approach:

Statistical and probability-based models to compute most probable scores given venue and playing teams.

Distribute runs, wickets, and extras across players based on historical averages and strike rates.

Assign overs to bowlers based on historical patterns.

🛠 Features
Scorecard Simulator

Predicts total team scores and wickets using venue + team statistics.

Assigns runs, wickets, and extras to individual players based on their career and venue-specific stats.

Allocates overs to bowlers following historical bowling patterns.

Produces simulated match scorecards.

Example simulated scorecards: CSK vs DC, SRH vs GT.

Experimental ML Notebook (Optional)

Contains an unused machine-learning attempt (Logistic Regression & SVM).

Retained for reference but not part of the main simulator.

📚 Implementation Details

Python classes for batting, bowling, and venue statistics.

Data manipulation using NumPy and pandas.

Basic probability and statistical techniques to compute outcomes.

⚠️ Limitations

Does not predict fall of wickets or wicket types.

No functionality for all-outs or super overs.

Does not account for individual batter–bowler matchups or tactical changes mid-game.

💡 Key Learnings

Data extraction and processing of large cricket datasets.

Application of statistical and probability-based methods for score prediction.

Writing reusable classes and functions for performance metrics and venue stats.

🧮 Bayesian model (Milestone C4)

See `bayes_ipl/README.md`: a hierarchical, partially pooled ball-outcome model with a held-out-by-date comparison against historical averages, plus a one-command ball-by-ball scorecard (`cd bayes_ipl && uv run ipl-bayes scorecard`). Result: it beats raw historical averages clearly, but only marginally beats a simple smoothed average (most of the gain is shrinkage itself).
