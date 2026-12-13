# Limits for the last purchase gap: effect on the models (13 December 2026)

Rule: `config.yaml → diagnostics.gap_bounds`, `src/cleaning.py → gap_bounds`, `fill_gaps_from_bounds`;
evidence and hide-and-recover check: notebook 03, section 17; tests: `tests/test_gap_bounds.py`.

Protocol: development rows only (the locked holdout is not read), 5 expanding temporal folds with a 90-day gap.

- Classification: `python -m classification.calendar_study --arms orf_calendar --seeds <k>` (oblique random
  forest + calendar, nested Optuna on ROC-AUC, threshold 0.5). Before = `../model_comparison_20261212/calendar_study/`.
- Regression: `python main.py --task regression` (gradient boosting + business-rule blend). Before = the same
  command on the commit before the rule.

`fold_scores.csv` has one row per task, seed and fold (`before`, `after`); `orf_calendar_seed<k>_per_fold.csv` are
the raw outputs of the new runs.

| | before | after | change |
|---|---|---|---|
| Classification F1, seed 42 | 0.7554 | 0.7572 | +0.0018 |
| Classification F1, mean of seeds 42, 1, 2, 3 | 0.7524 | 0.7528 | +0.0004 (seeds averaged: better on 1/5 folds, worse on 1, equal on 3) |
| Regression RMSE (blend) | 1890.67 | 1890.63 | −0.03 € (folds 1–3 change by < 0.2 €, folds 4–5 identical) |

The rule fills 5 classification and 4 regression validation purchases over the 5 folds and none of the 986
test.csv purchases. It changes the models through the tuning folds as well (fold 4 of seed 42 has no filled
validation row but a different tuned forest). The effect is noise in both directions; the rule is adopted on its
definition (a row-specific estimate that is always inside the true limits) and its hide-and-recover accuracy, not
on these scores.
