# Decisions and supporting evidence

[Project home](../README.md) · [Methods](methods.md) · [Commands and tests](running.md) · [Explanations and business scenarios](interpretation.md)

## Reading the results

**Final configuration** refers to [config.yaml](../config.yaml) after the gap limits were added. **Historical experiments** retain the settings used to make each decision. **Exploratory experiments** test alternatives or business assumptions. A **rejected alternative** remains available for comparison. Compare scores within a study before comparing across dates.

## What went into the delivered models?

| Decision | Choice and reasoning | Evidence |
|---|---|---|
| Time split | Five expanding temporal folds with 90 days for the labels to mature. Use only earlier customer activity and keep each validation block isolated. | [Cleaning and validation](../notebooks/01_data_cleaning.ipynb#cv), [invariance tests](../tests/test_invariance.py) |
| Targets | Fit return on dated labels. Fit spend on observed amounts for actual returners. Retain the return label when spend is unknown. | [Target coverage](../notebooks/03_missing_values.ipynb#target) |
| Missing inputs | Recover identities and prior history first. Bound the last gap using window counts where possible. Retain a median fallback and a missing-spend flag. | [Imputation decisions](../notebooks/03_missing_values.ipynb#summary), [gap check](experiments/gap_bounds_20261213/README.md) |
| Outliers | Keep genuine large purchases. Row removal and the anomaly score lacked a consistent benefit. | [Outlier decisions](../notebooks/04_outlier_detection.ipynb#decision) |
| Encoding and scaling | Both tasks use target encoding and MinMax. Classification applies signed log1p to skewed inputs. Spend keeps original inputs before scaling and uses a target in euros. | [Encoder and scaler comparison](../notebooks/05_pipeline_and_models.ipynb#encoder-scaler) |
| Customer data | Only spend uses years since registration. The later customer snapshot cannot establish historical geography. | [Customer data](../notebooks/02_customer_table.ipynb), [spend inputs](../notebooks/08_regression_modelling.ipynb) |
| Calendar and history | Use seven calendar terms and `active_windows` for classification. Use month and weekday for regression. The reference models disagreed on adding `active_windows` for spend. | [Feature decisions](../notebooks/06_feature_engineering_selection.ipynb), [ablation](experiments/feature_ablation_20261212/README.md) |
| Random noise | Exclude it. Adding it moved F1 from 0.7528 to 0.7521 and RMSE from €1,890.63 to €1,892.22. | [Negative control with 50 noise columns](experiments/random_noise_20261213/README.md) |
| Classifier | The calendar forest had the highest mean in the exploratory comparison. Learned thresholds reduced its F1. Use 0.50 and seed 42. | [Nine candidates and calendar check](methods.md#model-selection-on-12-december), [seed results](experiments/model_comparison_20261212/calendar_study/by_seed.csv) |
| Spend | Average boosting with the business rule. The blend won four development folds on RMSE. The rule had lower historical holdout RMSE. | [Challengers](experiments/regression_20261209/challenger_summary.csv), [holdout](experiments/regression_20261209/historical_holdout.json) |

## Which numbers belong together?

| Stage | Classification F1 | Spend RMSE |
|---|---:|---:|
| Selection before the gap rule | 0.7524 across four forest seeds | €1,890.67 |
| Current five-fold validation | 0.7528 across four forest seeds | €1,890.63 |
| Current delivery seed in validation | 0.7572 for seed 42 | Same fixed regressor |
| Historical holdout | Previously examined with an earlier classifier | €2,389.15 on 685 observed returns |
| Public Kaggle result from 12 December | 0.80407 on the public portion | Outside the competition metric |

The [paired fold records](experiments/gap_bounds_20261213/fold_scores.csv) isolate the gap change. The arithmetic bounds and hidden-value reconstruction informed this choice. Both score changes were small. The [evaluation history](evaluation_corrections.md) explains how the use of corrected p-values changed.

## Experiments and older records

- **Alternatives.** [Amount recovery and purchase patterns](experiments/history_recovery/README.md), [seasonal spend](experiments/conditional_spend/README.md), [threshold policies](experiments/threshold_policies/README.md) and [earlier classifier](experiments/07_classification_modelling_20261207.ipynb).
- **Preprocessing.** [Rule reference](preprocessing_reference.md), [decision register](preprocessing_decisions.md), [experiments](preprocessing_experiments.md), [recipe comparisons](recipe_comparisons.md) and [archived notebook settings](experiments/configs_of_the_time/).
- **Exploration.** [Supporting distributions](experiments/exploration_distributions/README.md) and [data dictionary](../data/README.md).
- **Dated reviews.** [Planning history](../TODO.md), [Exploration](mines_notebook_review.md), [regression](regression_notebook_review.md), [integration report](branch_integration_report.md) and [December review](review_20261212.md). Tasks marked pending in these records describe their date. Use the [delivery checklist](../README.md#delivery-checklist) for current checks.
