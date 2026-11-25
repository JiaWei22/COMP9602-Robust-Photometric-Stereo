# Accuracy-only controlled study with disclosed LP completion

`run_controlled_lp.py` preserves the frozen generator, 280 settings/arms, fixed thresholds and strict 1e-5 matched-scale stopping rule from `run_controlled.py`. The original ADMM-only remote attempt failed its first L1 solve (sigma 0.01, no outliers) after 30,000 iterations. That failed run and its original source are preserved.

For this separately identified protocol, L1 still runs ADMM up to 30,000 iterations. Only pixels that have not reached tolerance are then solved using the existing v5 solver's HiGHS linear program for exactly the same L1 objective. The dual gap is recomputed after completion. Nonunique L1 optima can produce different normals; this is already a limitation of the estimator.

The run remains an accuracy and corruption-sensitivity experiment, not a timing benchmark. LP-completed pixel-solve instances are recorded per solve and in COMPLETE.json. If certification still fails, execution aborts and preserves evidence.

```bash
python run_controlled_lp.py --device cuda:0 --out NEW_UNIQUE_DIRECTORY
```

After all data have been copied back, the analyzer independently reconstructs all observed arrays/scales, recalculates angular metrics, validates saved certificates and LP counts, then creates two-panel curves, full tables and an HTML report:

```bash
python analyze_controlled.py --results RUN_DIRECTORY --analysis NEW_ANALYSIS_DIRECTORY --figures NEW_FIGURE_DIRECTORY
```

The original dual iterates are not retained by the solver, so the analyzer validates recorded L1 gap certificates rather than independently recomputing every L1 dual gap. Prior independent LP solver checks remain distinct evidence.
