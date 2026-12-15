# Evaluation corrections — 2026-11-15

Branch: `data-preprocessing`. Starting commit: `535981dafcb7b6acf22537b055e127327ae46d09`.

## 1. Original units before outlier transformations

Notebook 04 previously applied log1p or winsorisation to the raw dataframe before the
numeric imputer. That changed inputs to formulas such as purchase count × mean value
and mixed transformed and original units in row bounds.

The common numeric pipeline now runs:

`RowBoundedImputer → optional numeric_transform → scale`

Notebook 04 imports `SkewLog1p`/`Winsorizer` from `src/outliers.py` and supplies the optional
transform through its recipe. Both learn from the imputed training fold only. The default
recipe still has no outlier transformation. Row identities apply in original units;
logarithms/clipping in model space need not preserve those identities afterwards.

## 2. Freeze history at each training cutoff

History filling used to precede the internal temporal split. An earlier validation
purchase could therefore provide a missing category or a previous-purchase date to a
later purchase in the same validation block.

`prepare_task_data` now returns statelessly prepared, unfilled matrices. The first pipeline
step, `CustomerHistoryFiller`, freezes the prepared train.csv reference at the latest date
of the rows passed to that particular `fit`. The source keeps only lookup predictors,
not target values. Each query additionally requires a same-customer, strictly earlier
source purchase. This excludes the embargo, validation period and future locked period.

Earlier purchases without a usable regression target remain valid predictor-only context.
Restricting the source to labelled returners would unnecessarily discard known past purchases.
The implemented policy is deliberately frozen per fit, not an online simulation in which
newly observed validation purchases can update history. Random-split diagnostics must
disable history; a date-cutoff policy is intended for temporal splits.

IDs, customer IDs and dates accompany X as lookup context. They are excluded from the
model matrix by explicit feature lists, with a validation error if listed as predictors.
Saved models retain their frozen history, so prediction needs no history file reload.
`predict_new_records(..., history=...)` retains its old argument for compatibility but
ignores it; only refitting can change the model's source. Disable history in the config
before fitting for a no-history experiment. A development-fitted model also uses its
development cutoff for test.csv; a later refit can use a later cutoff.

Because this step is inside the estimator, ordinary CV, Optuna trials, nested inner/outer
fits and notebook manual fit/predict loops all rebuild their own source. Notebooks 01
and 05 now use the common task preparation instead of prefilling their matrices.
Notebook 07 explanations also apply the fitted history step before preprocessing.

## 3. Descriptive paired comparisons

The old `abs(mean difference) > 2 × SE` rule treated dependent fold results too strongly.
It no longer produces a `decisive` verdict. `paired_comparison` reports mean advantage,
standard deviation, range, wins and ties; positive means A is better even for RMSE.
It rejects missing/non-finite or mismatched scores instead of silently ignoring failed folds.

`consistent_gain` means a strict improvement on every fold, with at least two folds.
This is a conservative screening heuristic, not a statistical test. Tiny improvements
still need practical justification. Notebook 07's provisional selection code retains
the current model unless its challenger passes this screen; the recommendation still
needs review of magnitude, reasoning and complexity.

The dependence problem is discussed in
[scikit-learn's statistical comparison example](https://scikit-learn.org/1.7/auto_examples/model_selection/plot_grid_search_stats.html).
Its corrected repeated-CV test was not applied as if it automatically covered expanding
temporal folds. Earlier numerical ablations are historical until rerun; previous claims
of significance/equivalence were withdrawn. Notebook 06's permutation error bars now
show between-fold SD, not a naive SE interpreted as uncertainty of an independent mean.

## Verification

- Pipeline suite: 31/31 passed. Added adversarial history-boundary/batch checks, original-unit
  formula/transform checks, training-only quantile checks, and descriptive comparison checks.
  The actual nested tuning test also records fits and checks every expected inner/outer cutoff.
- Both CLI tasks completed on the five configured temporal folds, with the same models,
  feature lists, hyperparameters and 90-day gap. Holdout evaluation was disabled in the
  validation run; the historical holdout has already been evaluated in earlier work.
- Both saved/reloaded models produced identical predictions and all 986 ordered test.csv IDs.

| Configured model | Previous run | Fold-local history | Difference |
|---|---:|---:|---:|
| Classification accuracy | 0.709743857 | 0.709504909 | −0.000238949 |
| Regression RMSE (€) | 1937.702591 | 1937.329331 | −0.373260 |

These are observed changes on development folds, not evidence of a predictive improvement.
The objective of these edits is correct transformation order and explicit evaluation boundaries.

The previous scores are recorded in the local `history_independence_run/runs.csv`;
the corrected CLI run is `20261115_232351`, recorded in `fold_local_run/runs.csv` under
the temporary review environment. The refreshed scores are also in the README.

Notebook 01 (29 code cells) and notebook 04 (13 code cells) were executed in full.
Notebook 04's refreshed comparisons show classification `log1p` accuracy 0.7160
(+0.0065, 4/5 folds), and regression robust-scaling RMSE 1936.7117 (0.62 euros lower,
5/5 folds). The latter passes the consistency screen but the relative effect is only
0.032%; no default recipe was changed. Isolation Forest removal gains 21.60 euros
on average in regression but only on 3/5 folds, with advantages from −68.85 to +183.52.
IQR removal worsens regression RMSE by 227.56 euros, on every fold.

Notebook execution scope is recorded at the top of each affected notebook. Full multi-model
Optuna tuning was not rerun or replaced with a smaller experiment presented as equivalent.
Outputs not refreshed under this protocol were cleared. The two proposed improvement
experiments (categorical history alternatives and tax-consistent `ticket_vs_usual`) are
not part of these corrections.

Reproduce the checks from the repository root with the dependencies in `requirements.txt`:

```powershell
python tests/test_pipeline.py
python main.py --task both
```

For a development-only verification run, copy config.yaml and set `test_set.evaluate: false`;
use `--config` to point to that copy and separate output directories. The checked environment
used Python 3.11, pandas 2.3.3, NumPy 2.4.6 and scikit-learn 1.7.2.

---

# Time-dependent data corrections — 2026-12-02

Branch: `classification-modelling`. Checked against the course notebook *13 · Time-dependent
data* with one question for every split, fill, feature and label: *at the moment of the
prediction, could we have known this?* Evidence: [notebook 11](../notebooks/11_time_dependent_checks.ipynb).

## 4. Hidden shuffles: audited, target encoder kept

sklearn's `TargetEncoder` cross-fits the encodings of its training rows on 5 **shuffled**
internal folds. This was checked as a possible time leak and is **not** one: the internal
folds only decide how training rows are encoded; a validation row is always encoded from the
training labels, never from a validation or gap label. A blocked alternative
(`encoder: target_blocked`, `shuffle=False` on date-ordered rows = contiguous time blocks) was
measured and is worse: classification accuracy −0.006 (4/5 folds worse); regression RMSE
€52 higher on average (better on 3/5 folds). The default stays `target`. `prepare_task_data`
now keeps the labelled rows in date order (then id), so positions follow time; this changes
the random internal folds of the encoder, hence the small shifts in the refreshed scores below.

Audit of every other learned step (nb11 §3): imputers, indicators, scalers, rare-category
grouping, count / one-hot encoders and the selectors have no internal split; forest
bootstraps resample training rows only; Optuna uses temporal inner folds. Two conditional
cases are documented, not changed: `HistGradientBoosting*` holds out a random 10 % for early
stopping only above 10,000 rows (development: ~5,000), and the nb07 SVM challenger's
`probability=True` calibrates on shuffled internal folds — calibrate it with temporal folds
if it is ever chosen.

## 5. The gap rows are history (`customer_history.policy` / `lookahead_days`)

The fold-local history stopped at the last *training* date, so the 90-day gap before each
validation block was lost twice: as training rows (correct: their labels are incomplete)
and as history (unnecessary: their predictors are known). The source now reaches the last
training date + `lookahead_days` (= the CV gap, 90). Training rows are unaffected (every
lookup is strictly earlier than the row), and each validation row sees the history known at
the start of its block — the same situation as test.csv, whose rows may only use train.csv.
`policy: growing` (all of train.csv, so a row also uses earlier purchases of its own
validation block) is available for comparison. Neither policy can show a row its own future.

Measured effect (nb11 §2): of 502 missing values in validation rows, the old policy filled
386, lookahead 90 fills 406, growing 463. Classification accuracy moves by at most 0.0005 and
regression RMSE by at most €0.51 between the three; no option wins most folds.

## 6. New, optional, time-safe features

- `PastLabelFeatures` (`classification.past_labels`): the customer's past return rate from
  training labels whose 90-day window had closed before the row. Off by default: −0.005
  accuracy with the configured model, −0.003 with the tuned one (nb11 §4).
- Calendar parts (`diagnostics.date_features`): quarter, month as sin/cos, last week of the
  month, December. Computed for every row; a task uses them only when it lists them. None
  helps the classifier (nb11 §4).

## 7. Walk-forward evaluation

`walk_forward_folds` / `walk_forward_predictions` (src/evaluate.py, `walk_forward` in
config.yaml) predict the last 18 development months in calendar blocks as long as a
retraining interval (1, 3, 6 or 18 months), each block from a model retrained on every
earlier row minus the gap. Result (nb11 §1): the cadence does not matter (trained once:
accuracy 0.723, ROC-AUC 0.791; monthly: 0.723, 0.783); 0.5 remains the accuracy-best
threshold for the configured model.

## 8. Refreshed development scores

With every change above (date order, history lookahead 90), the configured pipelines score,
on the same 5 temporal folds: classification accuracy **0.7112** (ROC-AUC 0.7749),
regression RMSE **€1934.80** (MAE €1279.24). The previous run recorded 0.7095 and €1937.33.
These are observed changes, not evidence of an improvement. Re-scoring the rows in file
order with `lookahead_days: 0` reproduces the previous run exactly (0.7095, €1937.33). The
lookahead adds +0.0005 accuracy (€+0.2–0.4 RMSE); the date order adds +0.0012 accuracy and
€−2.9 RMSE, because the encoder's random internal folds are drawn on a different row order.

## Feature integration — 2026-12-04

The production config adds `active_windows` to both task recipes. The time-dependent corrections above remain unchanged. Notebook 06 §§13–14 and their stored CSVs describe the earlier history protocol, not the merged production pipeline. Notebook 03 §15 and notebook 06 use the archived pre-adoption configuration for historical experiment evidence; stored configuration and normalized data fingerprints are retained. Re-evaluate the combined pipeline on development folds; do not use the already-inspected locked test for recipe selection.

# Audit corrections — 2026-12-09 (data-preprocessing)

Branch: `data-preprocessing` (starting commit `46ff276`). F1 on the repurchase class is the confirmed Kaggle metric.

## One decision rule

§3 above made every comparison descriptive. Notebook 03 (2026-12-08) then adopted the corrected resampled t-test, and the classification branch's notebook 07 used a one-SE rule with a naive SE. The project then used one rule: an option was adopted only with a real gain, better on average **and** a Nadeau–Bengio corrected p < 0.05 on the same folds; otherwise the simpler or current option stayed (the final rule, 13 December, weighs the p-value with the mean, consistency, gain size and simplicity: §9 below). `src/evaluate.py → corrected_ttest` implements it on top of `paired_comparison` (whose descriptive summaries are unchanged); the classification branch applies the same formula to model selection.

## Code notebook 03 imports

Notebook 03 (commit `46ff276`) imported `corrected_ttest` and a scikit-learn `CountEncoder` that had not been committed, so its setup cell failed. Both are now in `src/` as the notebook describes them: `corrected_ttest` in `src/evaluate.py`, `CountEncoder` in `src/preprocessing.py` (training counts, 0 for an unseen or missing category, refitted per fold). `category-encoders` is no longer imported or listed in `requirements.txt`. On the full classification pipeline with `encoder: count`, the new encoder gives the same F1 on every fold as `category_encoders.CountEncoder(handle_unknown=0, handle_missing=0)`.

The recorded outputs of notebook 03 were produced before the 2026-12-08 recipe change (`minmax` + `log1p`, commit `9ed3f33`): rerunning its cells with the current `config.yaml` gives different classification scores (configured target encoder: mean F1 0.745 now, 0.7288 recorded). Its decisions were taken on the earlier recipe.

## Classification metric

`classification.selection_metric` is now `f1`. The encoder × scaler × `log1p` grid of notebook 05 and the README's model comparison were decided on accuracy; re-check them on F1 before freezing the final classifier.

# Audit corrections — 2026-12-09 (classification-modelling)

Branch: `classification-modelling` (starting commit `3058de1`). F1 on the repurchase class is the confirmed Kaggle metric.

## 9. One decision rule for every comparison

**Final rule (13 December 2026; supersedes the rule quoted below).** On the same temporal folds, a decision weighs together: the mean of the main metric in temporal validation (F1 for classification, RMSE for regression); consistency across folds (the most recent included) and across seeds; the practical size of the gain; the statistical evidence, with the Nadeau–Bengio corrected paired t-test as a complementary measure; and simplicity versus added complexity. For cleaning rules, mathematical coherence with the column definitions and the quality of the reconstruction of known values also count. The p-value is not a universal cut-off: with 5 folds the corrected test rarely reaches p < 0.05, and p > 0.05 is not proof of equality.

**How the rule evolved.** Until 8 December comparisons were descriptive (§3). From 9 to 11 December the project used the stricter rule quoted below (better mean **and** corrected p < 0.05, otherwise the simpler option), which decided the preprocessing comparisons of notebooks 03–06 and the threshold study (§10). On 12 December we chose the final models by weighing the criteria above (README, *Validation*). With five overlapping temporal folds, the corrected test has limited precision. A sufficiently consistent gain can still yield p < 0.05. The earlier decisions are kept in their context; under the final rule they do not change, because none of them showed a gain that was large and consistent but missed p < 0.05. `classification.selection.select_model` implements the strict rule and is kept to reproduce those experiments (`python -m classification.model_comparison --summarize`).

**The strict rule (9–11 December, historical).** Three rules were in use: descriptive fold-by-fold screens (§3 above), notebook 07's one-SE rule with a naive SE (std/√k, which ignores that expanding folds share training rows), and, on the preprocessing branch, notebook 03's corrected t-test. The project now uses one rule everywhere:

> An option replaces the current / simpler one only with a **real gain**: better on average **and** a Nadeau–Bengio corrected resampled t-test p < 0.05 on the same folds (variance × (1/k + n_validation/n_train)). Otherwise the simpler option stays. A p-value above 0.05 is not proof that the options are equal.

- Model selection: `classification.selection.select_model` walks the predeclared simplicity order and returns the first candidate that no other candidate beats in that way. It replaces `select_one_se` for new runs (kept only to reproduce the recorded 7 December run).
- Preprocessing changes: `src/evaluate.py → corrected_ttest` on the preprocessing branch (notebook 03), same formula.
- The 7 December choice does not change: logistic regression had the highest mean F1, so no candidate could beat it; the smallest corrected p versus it was 0.21 (oblique tree, §4 table of the archived 7 December notebook 07).
- The correction is still approximate for expanding temporal folds; p-values remain evidence, not proof.
- Superseded on 12–13 December by the final rule at the top of this section.

## 10. The decision threshold

Notebook 07 froze the F1-best threshold of the most recent 18 months of out-of-fold rows (0.3677). A nested comparison (each outer fold learns its threshold from inner out-of-fold rows only; `python -m classification.threshold_experiment`) shows no F1 gain over a fixed 0.5: mean F1 0.7401 (fixed 0.5) vs 0.7395 (recent 18 months, p = 0.96) vs 0.7389 (all out-of-fold rows). The F1-best threshold in hindsight moves with each period's repurchase rate (0.37–0.55), so a threshold learned on the past does not carry over. Under §9 the fixed 0.5 stays: `threshold_policy: {mode: fixed}`. Evidence: [threshold policies](experiments/threshold_policies/README.md). `main.py` now runs every tuned classifier through the nested protocol of notebook 07 (`evaluate_candidate`), whatever the threshold policy, and archives the run in the layout `scripts/finalize_classification.py` reads.

## 11. Explanations of the final model (notebook 14)

`src/explain.py` and the `explain` section of `config.yaml`: `main.py` explains the model refit on all development rows (the saved model) with permutation importance per temporal fold (original columns and groups of correlated columns), SHAP on 1,000 development rows with 100 background rows (probability units; additivity checked), and SHAP + LIME for two purchases, with LIME's fidelity and stability over seeds. Permutation importance fills each fold's validation rows with that fold's history step **before** shuffling, so a shuffled gap is not refilled from the customer's history. Notebook 07's SHAP/LIME (30 rows, scaled model space) remain fold-level diagnostics. `model_space` now takes its feature names from `get_feature_names_out` instead of building them by hand.

## 12. Reproducible finalisation

`scripts/finalize_classification.py --run-dir <archive>` no longer hard-codes the run name, threshold, row counts or F1. The model, parameters and threshold come from the archive's `frozen_config.yaml` and are checked against the archived study, comparison, fold scores, out-of-fold predictions (the threshold is recomputed from them with the experiment's policy) and fold models. `main.py` writes the same archive layout as notebook 07, so the final submission can be regenerated from code, without the notebook's local `results/` folder.
