# Regression notebook review

The notebook, regression implementation and evidence come from `data-exploration` at `54a5165`. This branch uses `data-preprocessing` at `25f87b6` as its base. The evidence records retain their original branch and commit for provenance.

## Results and execution scope

Corrected a double sign inversion: `src.evaluate` already returns positive EUR errors. Human-readable tuning aggregates and their ordering now use positive errors; sklearn/Optuna's internal negative objectives remain unchanged. Random Forest has the lowest recorded mean nested RMSE, but tuning did not improve its RMSE over the untuned forest. The text also no longer claims it wins every fold.

The **full six-model/nested search was not rerun**. Published aggregates were archived with their original notebook hash and display precision, then sign-corrected algebraically. Retained tables carry provenance notes; these are not reconstructed raw fold records. Original residual and log-target experiment outputs were retained and their interpretation reviewed.

Fresh execution covered setup/helpers, the labelled mean-metric plot, permutation importance, its plot, spend-driver summaries and guarded holdout prediction (zero-based cells 3, 4, 21, 36, 37, 39, 24). Importance fits the published fixed forest parameters afresh on five development folds. It shuffles 37 model inputs after freezing fitted history, preserves pandas dtypes, and leaves lookup IDs/dates unchanged. One shuffle per feature/fold was used; across-fold standard deviations are descriptive, not confidence intervals. Parameters were selected on development data, so this diagnostic is not independent nested evaluation.

The largest mean MAE increases concern annual, 90-day and 180-day spending; annual-spend importance varies substantially across folds. These are model-reliance diagnostics, not causal effects or a completed feature-selection decision.

The published run had already scored the holdout. That result is archived in the evidence JSON and is not an unseen test. The refreshed prediction cell respects `test_set.evaluate: false` and did not score it. A future full Run All will rerun tuning; scoring remains governed by configuration.

## Evidence and replay

Evidence: [execution record](experiments/mines_notebook_review_20261117/execution_record.json), [published aggregates](experiments/mines_notebook_review_20261117/recorded_regression_results.json), [fold importance](experiments/mines_notebook_review_20261117/permutation_by_fold.csv), [importance summary](experiments/mines_notebook_review_20261117/permutation_summary.csv). The execution record includes runtime versions, data/config fingerprints and artifact hashes. Published aggregates are loaded for section-only replay only while the recorded data/config fingerprints match; this check does not establish equivalence of other environments or code revisions.

To replay the diagnostics in [notebook 08](../notebooks/08_regression_modelling.ipynb), run setup, helpers, the mean-metric plot, importance and spend-driver cells, then guarded prediction. Run the whole notebook to refresh the candidate and nested-tuning comparisons.
