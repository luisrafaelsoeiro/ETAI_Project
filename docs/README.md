# Decisions and supporting evidence

[Project home](../README.md) · [Methods](methods.md) · [Commands and tests](running.md) · [Explanations and business scenarios](interpretation.md)

## Reading the results

The **final configuration** is [config.yaml](../config.yaml). Rejected alternatives stay in the code so they can be compared. The models changed during the project, so compare scores within one study.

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
| Random noise | Exclude it. Adding it moved F1 from 0.7528 to 0.7521 and the spend RMSE from €1,886.50 to €1,889.24 (€1,890.63 to €1,892.22 with the earlier depth-3 blend). | [Negative control with 50 noise columns](experiments/random_noise_20261213/README.md) |
| Classifier | The calendar forest had the highest mean in the exploratory comparison. Learned thresholds reduced its F1. Use 0.50 and seed 42. | [Nine candidates and calendar check](methods.md#model-selection), [seed results](experiments/model_comparison_20261212/calendar_study/by_seed.csv) |
| Spend | Average depth-2 boosting with the business rule. The depth-3 blend won four development folds against the rule on RMSE; the rule had lower RMSE on the historical holdout, and depth 2, scored there once after the choice, was €38.54 above depth 3. A higher rule weight and a nested grid search did not help. Depth 2 replaced depth 3 as the simpler model with a smaller training–validation gap; its gain is small and inconclusive (two of five folds, corrected p = 0.75). | [Challengers](experiments/regression_20261209/challenger_summary.csv), [depth-3 holdout](experiments/regression_20261209/historical_holdout.json), [depth-2 holdout](experiments/regression_depth2/historical_holdout.json), [nested grid search](experiments/nested_grid/README.md), [decision](../notebooks/08_regression_modelling.ipynb#decision), [final model errors and SHAP](experiments/regression_depth2/README.md) |

## Which numbers belong together?

| Stage | Classification F1 | Spend RMSE |
|---|---:|---:|
| Selection before the gap rule | 0.7524 across four forest seeds | €1,890.67 (depth 3) |
| Current five-fold validation | 0.7528 across four forest seeds | €1,886.50 with depth 2 (€1,890.63 with depth 3) |
| Current delivery seed in validation | 0.7572 for seed 42 | Same fixed regressor |
| Historical holdout | Already seen with the first classifier | €2,427.69 for depth 2 (scored once after the choice) and €2,389.15 for depth 3, on 685 observed returns |
| Public Kaggle result | 0.80407 on the public portion | Outside the competition metric |

The [paired fold records](experiments/gap_bounds_20261213/fold_scores.csv) isolate the gap change. The arithmetic bounds and hidden-value reconstruction informed this choice. Both score changes were small. [How our evaluation changed](evaluation_corrections.md) explains the decision rule.

## Other experiments

- **Alternatives.** [Amount recovery and purchase patterns](experiments/history_recovery/README.md), [seasonal spend](experiments/conditional_spend/README.md), [nested grid search for the spend blend](experiments/nested_grid/README.md), [threshold policies](experiments/threshold_policies/README.md) and [earlier classifier in Git history](https://github.com/luisrafaelsoeiro/ETAI_Project/blob/2c3685aa7bfa85ab4250c6079df4e942454ce2a4/docs/experiments/07_classification_modelling_20261207.ipynb).
- **Preprocessing.** [Classifier sensitivity check](running.md#preprocessing-sensitivity) and the [settings used by the earlier notebooks](experiments/configs_of_the_time/).
- **Exploration.** [Supporting distributions](experiments/exploration_distributions/README.md) and [data dictionary](../data/README.md).
