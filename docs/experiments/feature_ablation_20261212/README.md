# Feature ablation, classification (12 December 2026)

Code: `python -m classification.feature_ablation [<variant> ...]`, then `--summarize` (module docstring for details).
Files: one `<variant>.csv` per variant (per-fold scores) and `summary.csv`.

**Protocol.** Development rows only (5,024; the locked holdout is not read). Recipe of `config.yaml` before the
final model choice: target encoding, MinMax, `log1p`, `active_windows`, **no calendar columns**. Model: logistic
regression, nested Optuna (ROC-AUC, 20 trials per outer fold, 3 inner temporal folds, at least 200 rows), threshold
fixed at 0.5, 5 expanding temporal folds with a 90-day gap. Each variant changes only the feature lists. p-values:
Nadeau–Bengio corrected paired test (`corrected_pvalue`) against the baseline on the same folds; Holm over the 19
variants. The baseline (0.7429) equals the logistic regression of the algorithm comparison and arm A of the separate ensemble study.

The ablation first ran on an isolated clone of `origin/main` (00039de) with the signed `log1p` as a local patch;
the repository now has that `SkewLog1p` fix, and the module re-runs the variants unchanged (checked: baseline,
`+calendar` and `+financial_ratios` reproduce the saved per-fold scores).

| Variant | features | mean F1 | Δ vs baseline | folds won/lost | corrected p | Holm |
|---|---|---|---|---|---|---|
| + calendar (7) | 36 | 0.7511 | **+0.0082** | 4/1 | 0.46 | 1.0 |
| + calendar + time-safe customer columns + ratios | 51 | 0.7474 | +0.0045 | 2/3 | 0.77 | 1.0 |
| + all groups (incl. excluded and snapshot columns) | 60 | 0.7472 | +0.0043 | 2/3 | 0.76 | 1.0 |
| + financial ratios (5) | 34 | 0.7454 | +0.0025 | 3/2 | 0.37 | 1.0 |
| + all ratios (13) | 42 | 0.7454 | +0.0025 | 4/1 | 0.38 | 1.0 |
| − `is_first_purchase` − `has_gap_history` | 27 | 0.7441 | +0.0012 | 2/2 | 0.73 | 1.0 |
| − `active_windows` | 28 | 0.7439 | +0.0010 | 2/2 | 0.68 | 1.0 |
| − `is_first_purchase` | 28 | 0.7434 | +0.0005 | 3/2 | 0.89 | 1.0 |
| − `has_gap_history` | 28 | 0.7430 | +0.0001 | 2/2 | 0.95 | 1.0 |
| **baseline** | 29 | **0.7429** | 0 | – | – | – |
| re-add one excluded column (6 variants) | 30 | 0.7419–0.7426 | −0.0010 to −0.0003 | 0–2 / 1–2 | 0.46–0.83 | 1.0 |
| re-add all 6 excluded columns | 35 | 0.7425 | −0.0004 | 2/2 | 0.92 | 1.0 |
| + behaviour ratios (8) | 37 | 0.7382 | −0.0047 | 3/2 | 0.72 | 1.0 |
| + customer columns, time-safe only (2) | 31 | 0.7320 | −0.0109 | 1/4 | 0.29 | 1.0 |
| + customer columns with snapshot (5) | 34 | 0.7257 | −0.0172 | 1/4 | 0.27 | 1.0 |

Groups: calendar = purchase month, weekday, quarter, month sine/cosine, month end, holiday season; time-safe customer
columns = `years_as_customer`, `customer_since_before_records`; snapshot = `profile_completeness`,
`country_or_region`, `commercial_region` (static master data of unknown extraction date); behaviour ratios =
`overdue_ratio`, `purchase_rate`, `count_share_90d`, `spend_trend`, `gap_variability`, `spend_share_30d`,
`spend_share_90d`, `ticket_vs_usual`; financial ratios = `margin`, `margin_rate`, `discount_rate`,
`avg_line_value`, `tax_rate`.

**Reading.**
- No variant shows a demonstrated gain (every corrected p ≥ 0.27, Holm 1.0).
- The current exclusions hold with F1: re-adding the excluded columns changes F1 by −0.001 to 0.000.
- Customer-table columns hurt (−0.011 and −0.017, 4 of 5 folds lost), which confirms their exclusion.
- The calendar is the only promising group: +0.008, 4 of 5 folds, but p = 0.46 and it loses on the most recent fold
  (per fold: 0.791 vs 0.775, 0.748 vs 0.725, 0.734 vs 0.734, 0.756 vs 0.747, 0.727 vs 0.734). This result led to
  the model × calendar study (`classification.calendar_study`), which adopted the oblique random forest + calendar.
- `active_windows` and the two flags are neutral with F1 (removing them: +0.000 to +0.001). They are kept (cheap,
  interpretable), but they cannot be said to raise F1.
- The leakage invariance checks written alongside this ablation are in `tests/test_invariance.py`.
