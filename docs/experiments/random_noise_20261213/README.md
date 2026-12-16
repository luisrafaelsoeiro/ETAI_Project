# `random_noise` as a negative control (13 December 2026)

Produced by `python -m experiments.noise_control` (defaults: 50 controls), on development rows only; the locked holdout and test.csv are not read. Shown in notebook 00, section 6.7.1.

- `regression_folds.csv`, `classification_folds.csv`: one row per task, seed, fold and arm. `primary`/`secondary` are F1/ROC-AUC (classification, threshold 0.5) and RMSE/MAE in euros (regression). Arms: `base` (configured inputs), `observed` (+ `random_noise`), `control_01`–`control_50` (the column replaced by an N(0, 1) draw with seed 1000 + k; classification seed 42 only).
- `summary.csv`: means, folds better, corrected p (Nadeau–Bengio, `src/evaluate.corrected_ttest`, observed vs base, seeds averaged within folds) and the position of `random_noise` among the controls (seed 42).

Each fold keeps the hyperparameters of the final models' nested tuning (`docs/experiments/gap_bounds_20261213/orf_calendar_seed*_per_fold.csv`; regression from `config.yaml`, with `max_depth` 3, the blend delivered at the time); the `base` arm reproduces the archived out-of-fold probabilities and fold RMSE exactly, which the script asserts. Nothing is re-tuned with the column. Runtime about 1.5 hours with 6 workers.

The design adapts an exploratory study by a group member (earlier classifier and threshold, 50 controls, permutation ranks and an in-sample coefficient test). Its `base` and `observed` results for the current models were reproduced here to the last digit; its permutation ranks and coefficient tests are not repeated.

## Regression with the delivered depth-2 blend

`regression_depth2/` repeats the regression part with the blend now delivered:

    python -m experiments.noise_control --tasks regression --regression-max-depth 2 --output docs/experiments/random_noise_20261213/regression_depth2

The `base` arm reproduces the depth-2 fold RMSE of the [nested grid records](../nested_grid/README.md). With `random_noise`, RMSE goes from €1,886.50 to €1,889.24 (better on one of five folds, corrected p = 0.47) and MAE from €1,206.05 to €1,208.03. 28 of the 50 pure-noise columns give an RMSE at least as good. The conclusion does not change.
