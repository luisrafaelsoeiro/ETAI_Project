# Can earlier purchases improve missing amounts and predictions?

The identities below recovered 99 of 133 missing annual amounts in the classification folds and 53 of 73 in the regression folds. Estimating the remaining amounts reduced reconstruction error. The prediction changes were small and varied by model, so the delivery configuration stays unchanged.

[Cleaning](../../../notebooks/01_data_cleaning.ipynb#amount-history) · [Imputation](../../../notebooks/03_missing_values.ipynb#annual-estimate) · [Purchase patterns](../../../notebooks/06_feature_engineering_selection.ipynb#purchase-patterns)

**Historical baseline.** “Current” refers to the recipe at the time of this study. The scripts remove `diagnostics.gap_bounds` in memory before preparing each task, reproducing the configuration used for these comparisons. The [later gap limits](../gap_bounds_20261213/README.md) remain enabled for delivery. Compare each variant against the baseline in its own table.

## What changes in each comparison?

- **Current** uses the configured imputers. For annual spend the classification model uses a bounded median. Regression uses the annual purchase count multiplied by the historical mean, with row bounds.
- **Identities** subtracts cumulative totals at the start of the annual purchase window, or uses zero counts or equal counts in nested windows. For the prior maximum, compare the last purchase value with the maximum recorded before that purchase. Keep the current imputer as a fallback.
- **Extended** also estimates spend between days 181 and 365 using the average historical purchase before the last 180 days. This is an assumption about the older purchases. The original missing-spend flag remains available to the model.
- **Rhythm** adds three features to the current preparation. They describe the spread of previous gaps, the most recent gap relative to the historical mean and the time since the first purchase divided by the number of earlier purchases.
- **Both** combines extended recovery and the three rhythm features.

## Reconstructing hidden amounts

We masked one known amount at a time after the common preparation step. Each imputer was fitted on its training rows. The primary comparison pools absolute errors across eligible validation purchases. For annual spend these were customers with more than a year of history and at least one purchase that year. For the maximum, there had to be more than two prior purchases.

| Annual spend sample | Rows | Current MAE | Identities MAE | Extended MAE |
|---|---:|---:|---:|---:|
| Classification | 2,913 | €2,906.29 | €694.62 | €255.06 |
| Regression | 1,699 | €1,644.30 | €383.44 | €277.75 |

The samples overlap. The weighted check in [mask_folds.csv](mask_folds.csv) assigns the observed amounts in each group a total weight equal to its actual missing count. Groups use fold, whether deduction was possible and purchase count (0, 1, 2–3, 4–7, 8–15, 16+). For annual spend, comparable groups covered 121/133 and 72/73 gaps respectively. Weighted MAE fell from €2,831.47 to €258.50 for classification and from €1,819.26 to €332.83 for regression. The amounts missing in the source are unknown.

## Predicting the next 90 days

Each score is a mean over five expanding temporal validation blocks and then over seeds. We froze predictor history before each block. Only strictly earlier purchases from the same customer can supply totals. The 90-day gap contributes predictors only. Validation rows cannot supply history to one another.

**Classification** uses calendar features and the 0.50 threshold on 4,186 validation rows. Higher F1 is better.

| Model | Current | Identities | Extended | Rhythm | Both |
|---|---:|---:|---:|---:|---:|
| Oblique random forest | 0.75243 | 0.75169 | 0.75157 | 0.75300 | 0.75262 |
| Logistic regression | 0.75107 | 0.75136 | 0.75136 | 0.74978 | 0.74978 |
| Extra Trees | 0.74965 | 0.74960 | 0.74964 | 0.74818 | 0.74820 |
| Random forest | 0.74889 | 0.74915 | 0.74894 | 0.74607 | 0.74613 |
| Histogram gradient boosting | 0.74265 | 0.74311 | 0.74340 | 0.74514 | 0.74593 |

**Regression** covers 2,215 purchases with observed future spend. Lower RMSE in euros is better.

| Model | Current | Identities | Extended | Rhythm | Both |
|---|---:|---:|---:|---:|---:|
| Boosting and business rule, equal weights | 1,890.67 | 1,889.66 | 1,889.83 | 1,890.04 | 1,888.54 |
| Random forest | 1,983.25 | 1,982.68 | 1,983.36 | 2,005.94 | 2,009.02 |
| Histogram gradient boosting | 1,999.27 | 1,999.28 | 1,999.62 | 1,999.54 | 1,995.09 |
| Ridge | 2,039.71 | 2,040.32 | 2,040.69 | 2,561.61 | 2,562.18 |

The forests use seeds 42, 1, 2 and 3. Other models run once per fold. Classification reuses [archived inner-fold settings](../model_comparison_20261212/). Only logistic regression and the oblique forest had calendar-specific tuning. The oblique forest uses each seed’s saved parameters. The other forests keep the parameters selected with seed 42. The regression models use the project settings. No model was retuned per variant.

These comparisons reuse previously examined development periods. The [purchase pattern study](behaviour_folds.csv) also includes three exploratory combinations added after seeing partial results and checking date coverage. Adding columns changes the random projections in the oblique forest. No holdout or leaderboard score was used to choose a variant here.

## Reproduction

Run from the repository root with the project environment. The first command checks the recorded folds and displays the comparisons without refitting.

~~~sh
python -m experiments.recovery_summary
~~~

To rebuild the evidence, run the following in order. The model comparisons can take several minutes. Lower the worker count if memory is limited.

~~~sh
python -m experiments.history_recovery
python -m experiments.recovery_models classification --jobs 3
python -m experiments.recovery_models regression --jobs 3
python -m experiments.purchase_patterns --jobs 3
python -m experiments.recovery_summary
python -m unittest discover -s tests -p test_history_recovery.py
~~~

For a quick check of history availability alone, use the purchase patterns command with the option `--coverage-only`.
