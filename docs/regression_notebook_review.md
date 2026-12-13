# Regression notebook review

> **Historical review.** For the selected blend and the holdout comparison, see [notebook 08](../notebooks/08_regression_modelling.ipynb).

## Follow-up — 2026-12-04

Run `python -m regression.checks` for the business rule, Gamma loss, feature selector, target coverage by year and the classifier's development coverage. The [recorded outputs](experiments/regression_20261204/) use the same regression development folds as the comparison below.

The business rule's mean RMSE is €1,953.46, compared with €1,987.56 for the forest. The forest is better in four periods and for first purchases. In fold 4, its loss is concentrated in 33 large purchases. Gamma improves the boosting model's MAE while increasing RMSE and the underestimation of high spend. The forest selector raises both errors. The configured forest stays the delivery reference.

The configured logistic regression misses 704 of 2,315 actual returners in development. A combined Windows replay matches all 986 classification rows and 603 filtered regression rows, plus two individual predictions. The saved pipelines produce finite inputs for both estimators on eligible training rows and on `test.csv`. Repeat the combined check with the group's final classifier configuration.

## Regression selection — 2026-12-03

The comparison uses the same purchase-time inputs for all six regressors and the mean baseline, on five development folds (2,659 rows, minimum gap 91 days). The notebook reads the dated results. Replay from raw inputs with these commands.

```bash
python -m regression.experiment
python -m regression.explain
```

The first command compares the models and feature variants and runs a seeded, eight-trial nested search on the shortlist. The second evaluates and explains the fixed configuration on the previously observed holdout. Outputs go to `results/regression_experiment`.

The forest with the later customer snapshot scored €1,934.80 mean fold RMSE. Dropping mutable geography and profile completeness raised this to €1,987.56. That is still the lowest RMSE among the six models. Histogram Gradient Boosting had the lowest MAE (€1,273.71 versus €1,287.89 for the forest). Using the median directly for annual-spend gaps lowered the forest's RMSE by €3.31 (three of five folds) and increased MAE by €3.01. We kept the current formula and fallback. LOF and `active_windows` did not pass the adoption screen, and the nested search did not improve RMSE. The final model uses 300 trees and a minimum leaf size of five.

The historical holdout contains 685 actual returners with an observed amount. RMSE is €2,534.66, MAE €1,327.48 and R² 0.402. On development, the top spend quartile has mean signed bias of −€2,391.50. Prior screening used the same development periods, and the historical holdout was already observed in November.

A Windows terminal replay reproduced the development and holdout metrics, refitted on all 3,425 eligible training purchases and matched 986 predictions from the saved model, including two purchases independently replayed as one-row files. The [delivery checks](experiments/regression_20261203/delivery_checks.json) also record the earlier combined run with the reference classifier.

See the [model and fold record](experiments/regression_20261203/decision.json), [mean scores](experiments/regression_20261203/summary.csv), [fold scores](experiments/regression_20261203/fold_scores.csv) and [historical holdout results](experiments/regression_20261203/historical_holdout.json).

## Historical review

The notebook, regression implementation and evidence come from `data-exploration` at `54a5165`. This branch uses `data-preprocessing` at `25f87b6` as its base. The evidence records retain their original branch and commit for provenance.

## Results and execution scope

Corrected a double sign inversion: `src.evaluate` already returns positive EUR errors. Human-readable tuning aggregates and their ordering now use positive errors; sklearn/Optuna's internal negative objectives remain unchanged. Random Forest has the lowest recorded mean nested RMSE, but tuning did not improve its RMSE over the untuned forest. The text also no longer claims it wins every fold.

The **full six-model/nested search was not rerun**. Published aggregates were archived with their original notebook hash and display precision, then sign-corrected algebraically. Retained tables carry provenance notes; these are not reconstructed raw fold records. Original residual and log-target experiment outputs were retained and their interpretation reviewed.

Fresh execution covered setup/helpers, the labelled mean-metric plot, permutation importance, its plot, spend-driver summaries and guarded holdout prediction (zero-based cells 3, 4, 21, 36, 37, 39, 24). Importance fits the published fixed forest parameters afresh on five development folds. It shuffles 37 model inputs after freezing fitted history, preserves pandas dtypes, and leaves lookup IDs/dates unchanged. One shuffle per feature/fold was used; across-fold standard deviations are descriptive, not confidence intervals. Parameters were selected on development data, so this diagnostic is not independent nested evaluation.

The largest mean MAE increases concern annual, 90-day and 180-day spending; annual-spend importance varies substantially across folds. These are model-reliance diagnostics, not causal effects or a completed feature-selection decision.

The published run had already scored the holdout. That result is archived in the evidence JSON and is not an unseen test. The refreshed November prediction cell respected `test_set.evaluate: false`.

## Evidence and replay

Evidence: [execution record](experiments/mines_notebook_review_20261117/execution_record.json), [published aggregates](experiments/mines_notebook_review_20261117/recorded_regression_results.json), [fold importance](experiments/mines_notebook_review_20261117/permutation_by_fold.csv), [importance summary](experiments/mines_notebook_review_20261117/permutation_summary.csv). The execution record includes runtime versions, data/config fingerprints and artifact hashes. These records describe the November pipeline. Their configuration fingerprint is historical.

The original diagnostic replay is available in revision `2f4c455`. The current [notebook 08](../notebooks/08_regression_modelling.ipynb) reads the December evidence.
