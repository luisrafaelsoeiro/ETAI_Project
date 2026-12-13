# Next steps

> **Planning history.** These notes preserve earlier tasks and integration decisions. Use the [delivery checklist](README.md#delivery-checklist) for current actions and the [decision guide](docs/README.md) for what was adopted.

Status on 2026-12-09. The classification branch integrated `data-preprocessing` by hand on 2026-12-04 (not a git merge); the preprocessing branch's 2026-12-08 recipe (`minmax` + `log1p`) and its `numeric_transform` API are not in this branch. Nothing has been merged into `main` yet. Two decisions are open with the team: the merge strategy and which recipe the final classifier uses (§2).

**Update 2026-12-10 (branch integration).** `data-preprocessing` (with its 2026-12-09 audit work) is merged into this branch by git. Decision taken: classification keeps the preprocessing recipe (target + `minmax` + `log1p`), so its recorded nested F1 and threshold study must be rerun. `07_dashboard_export` is renumbered `10_dashboard_export` (§2 proposal), so 07 is only classification modelling. `classification-modelling` is merged into `missing-values-deployment`, and that into `regression-modelling` (this file's latest state). Decisions taken there: one `predict.py` (missing-values-deployment's API + regression's `--single`, `--submissions-dir` and expected spend), with the classifier replay kept in `replay_classification.py`; regression keeps the regression branch's purchase-time recipe without `log1p` (the data-preprocessing recipe stays in `config.yaml` as a commented alternative); `08_missing_values_and_deployment` is renumbered `09_…`, so 08 is only regression modelling.

## 1. Classification (this branch)

- [x] **Re-run notebook 07 end to end** under the F1 protocol (2026-12-07 run): logistic regression selected (nested F1 0.7392), no balanced class weights.
- [x] **Chosen model in `config.yaml`**: logistic regression, `C` tuned by Optuna (ROC-AUC) inside every run; `C: 0.0128` is only the untuned starting point.
- [x] **Classification threshold**: a nested comparison shows no F1 gain from a learned threshold, so it is a fixed 0.5 (`threshold_policy: {mode: fixed}`; [evidence](docs/experiments/threshold_policies/README.md)). Rerun it after the recipe decision.
- [x] **One decision rule** for every comparison: mean, consistency across folds and seeds, gain size, corrected (Nadeau–Bengio) t-test as complementary evidence, simplicity ([evaluation corrections §9](docs/evaluation_corrections.md); the strict p < 0.05 rule of 9–11 December is kept for those decisions).
- [x] **Week 14 explanations** of the final model: `src/explain.py`, `explain` in `config.yaml`, called by `main.py` (results/explain_<run>/), README section.
- [ ] After the recipe decision: rerun notebook 07's comparison with `select_model`, then `python main.py --task classification` and `python finalize_classification.py --run-dir <that run>`.
- [ ] Confirm the **column exclusions** on the final model (nb07 §2.1 / nb06 §8–9.1): the 6 excluded columns and `is_first_purchase`.
- [ ] Test the cheap fixes listed in nb07 §11: log transform or cap of `prior_mean_gap_days`, month as a categorical or cyclic feature, dropping `cost`.
- [ ] Fill in the "Not changed by this notebook" list in nb07 §11 (it is empty).

## 2. Bring the branches together

- [x] Agree on the **notebook numbering** before merging (applied 2026-12-10: `07_dashboard_export` → `10_…`, `08_missing_values_and_deployment` → `09_…`). Before, two notebooks share 07 (`07_classification_modelling`, `07_dashboard_export`) and two share 08 (`08_missing_values_and_deployment`, `08_regression_modelling`). Proposal: 00 exploration, 01–06 preprocessing, 07 classification, 08 regression, 09 missing values + deployment, 10 dashboard export. Update the `[NN §x]` references in README / config / docs.
- [x] Merge the branches by git, in this order (2026-12-10): each branch below contains the one above it, so merging them into `main` in this order is conflict-free (a fast-forward each time). Still open: the merges into `main` themselves.
  1. `data-preprocessing` (base)
  2. `classification-modelling` (this branch)
  3. `missing-values-deployment` (built on this branch; week-10 imputers, `predict.py`, 40 tests). Needs this merge first.
  4. `regression-modelling` (changes `regression/*.py`)
  5. `data-exploration` (notebook 00)
- [ ] After the merge, run `python tests/test_pipeline.py` and `python main.py`, and check that `README.md` has one consistent story (test count, notebook list, Best Model table).
- [ ] Update the local `data-exploration` branch (42 commits behind its remote).

## 3. Regression

- [ ] Re-run the full nested search of notebook 08 (its published numbers are archived aggregates, not a fresh run).
- [ ] Decide the final regressor and parameters; tuning did not beat the untuned forest (nested RMSE 1947.9 vs CV 1937.3).
- [ ] Address the error pattern: overprediction of low spend, underprediction of the top spend band.
- [ ] Explainability: add SHAP (or equivalent) to match classification; today there is only permutation importance.

## 4. Final evaluation and submission

- [x] **Locked test set:** already scored by nb07 and nb08, so no longer unseen; the README says so. Never tune on it again.
- [ ] Classification: `python finalize_classification.py --run-dir results/classification_<model>_<run>` on the run of the chosen recipe (scores the locked test once, refits on development + locked rows). Regression: `test_set.evaluate: true`, then `refit_on_all_rows: true`.
- [ ] Submit the finalisation's `final_deployment/submission.csv` (checked against `sample_submission.csv`).

## 5. Open items still listed in the README

- [ ] Compare the preprocessed models with the week-2 baseline.
- [ ] Leakage demo: fitting the scaler / encoder on all rows vs per fold.
- [ ] Re-check the shared exclusions and the kept flags on each final model (nb06 §8, §9, §9.1).

## 6. Deliverables

- [ ] Dashboard: build it on `data/dashboard/*.csv`.
- [ ] Client interface for single new purchases (today `predict.py` takes a CSV).
- [ ] Final report / presentation: drivers of return (nb07 §6) and of spend (nb08 §4), business value of the threshold (nb07 §5; README, *What the predictions mean for the business*).

## 7. Time-dependent data (gaps found against `13_time_dependent_data.ipynb`)

Done on 2026-12-02. Evidence: [notebook 11](notebooks/11_time_dependent_checks.ipynb); protocol changes: [evaluation corrections §4–8](docs/evaluation_corrections.md). The question to ask of every split, fill, feature and label: *at the moment of the prediction, could we have known this?*

### 7.1 Validation design

- [x] **Walk-forward over the retraining cadence.** `walk_forward_folds` / `walk_forward_predictions` + `walk_forward` in config.yaml. Monthly, quarterly, half-yearly and one-off retraining over the last 18 development months all score the same (accuracy 0.719–0.723), so one model for test.csv is fine. The drift is a quarterly swing (0.41–0.60), not a trend. Threshold 0.5 holds for the configured model; the balanced tuned model under-predicts returners (see §1 threshold item).
- [x] **Feature lists as a learned step.** Classification: in-CV selection reproduces the exclusions' gain. Regression: it does not (€3.3 RMSE, read as an upper bound). The limitation is stated in the README; the lists are unchanged.

### 7.2 Customer history

- [x] **Gap rows as history.** New default `customer_history.policy: frozen`, `lookahead_days: 90`. Correct by nb13 §2; effect ≈ 0 (accuracy +0.0005).
- [x] **Growing history.** Available as `policy: growing`; effect ≈ 0, and it would give CV more context than test.csv may use, so it is not the default.

### 7.3 Fitted preprocessing

- [x] **Hidden shuffles.** The target encoder's shuffled cross-fitting is **not** a time leak (validation rows are encoded from training labels only), and blocked folds are worse (−0.006 accuracy, 4/5 folds), so `target` is kept and `target_blocked` added. Development rows are now kept in date order. No other learned step shuffles; the SVM `probability=True` and HistGradientBoosting early-stopping caveats are documented.

### 7.4 Feature engineering

- [x] **Past-label features.** `PastLabelFeatures` (`classification.past_labels`), only labels already known 90 days before the row. No gain (−0.005 / −0.003 accuracy), so it is off.
- [x] **Time and customer features in classification.** Calendar parts added to `date_features` (quarter, month sin/cos, month end, December). None helps the classifier, and neither do the customer-table features; the recipe is unchanged.
- [x] **Customer-table snapshot audit.** `clientes.csv` is a 2026 snapshot. The registration year is consistent with every first purchase, and profile completeness shows no link to future activity. Geography is assumed stable (stated in the README).

### 7.5 Evaluation and reporting

- [x] **What each leak was worth.** nb11 §7: the future feature (+0.022 ROC-AUC) is the red flag; shuffled folds, no gap and a future fill barely move this data; past labels without the horizon shift *lower* the score (train/serve mismatch).
- [x] **Red-flag rule and checklist** added to the README methodology ("Time-dependent data").
- [ ] Rerun notebook 08 and `python main.py` under the 2026-12-02 protocol (notebooks 04 and 07 rerun 2026-12-03), and refresh the README Results table (configured pipelines now: accuracy 0.711, RMSE €1935).

## 8. Anomaly detection (gaps found against `12_outliers.ipynb`)

**Already covered by [notebook 04](notebooks/04_outlier_detection.ipynb):**
- invalid vs extreme: the consistency rules turn impossible values into `NaN` (§2);
- removing rows from training only, per fold, with 8 detectors (§9): none improves on every fold, and IQR removal hurts the regression;
- capping and `log1p`: `Winsorizer` / `SkewLog1p` in `src/outliers.py`, available through the `outlier_transform` slot, which is off (§8).

**Missing:** the anomaly score as a **feature** (the course's `AnomalyScore`). Removal also runs only in a manual fold loop, not as a pipeline step.

### 8.1 `AnomalyScore` step

Done on 2026-12-03.

- [x] `AnomalyScore` in `src/outliers.py`, next to `SkewLog1p` / `Winsorizer`:
  - Isolation Forest score = `-score_samples`;
  - LOF with `novelty=True`, and `fit_transform` returns `negative_outlier_factor_` for the training rows;
  - `get_feature_names_out` appends `anomaly_score`;
  - no `contamination`: the continuous score is kept.
- [x] Config `preprocessing.anomaly: {method: none, n_neighbors: 20, random_state: 42}`, overridable in `<task>.preprocessing.anomaly`. **Placed as the last step of the numeric branch** of `build_preprocessor()` (after scaling) instead of after `prep` in `build_pipeline()`. So the detector sees only the scaled numeric block, and `prep.get_feature_names_out()` returns `numeric__anomaly_score` with no extra code in nb07 (SHAP, LIME, importance).
- [x] **Columns the detector sees:** only the scaled numeric block. Target encodings are cross-fitted on training rows only, and the 0/1 flags distort distances.
- [x] **LOF `n_neighbors` rule** (nb04 §11.2): the largest group of identical rows in the scaled numeric block is **2** (the money columns are continuous), and LOF doesn't explode for any k = 5 / 10 / 20 / 50. k = 20 is kept.
- [x] Downstream: save/load and prediction checked in the test; `main.py` records the anomaly method in the scoreboard row and table.
- [x] Test `test_anomaly_score_appends_one_column_fitted_on_training_rows_only`: one more column, scoring doesn't refit, LOF training rows use `negative_outlier_factor_`, new rows can be scored, the step is named in the numeric branch, `method: none` adds no step, and the pipeline survives joblib. 40/40 tests pass.

### 8.2 Does the score help?

Done on 2026-12-03 (nb04 §11, nb07 §2.2). **Verdict: no consistent gain; `anomaly.method: none`.**

- [x] **Descriptive check** (nb04 §11.4): the Isolation Forest top 5 % return at 0.877 vs 0.532, but 210 of those 252 purchases have 20+ previous purchases, and the score correlates 0.43–0.58 with activity. It mostly re-measures "very active customer". LOF carries little target signal (0.508 vs 0.552).
- [x] **Ablation**, 5 temporal folds, seeds averaged within folds:
  - Classification, logistic regression: Isolation Forest −0.0006 (1/5), LOF +0.0024 (3/5).
  - nb07 §2.2, untuned: forest (Isolation Forest −0.0041 on every fold; LOF +0.0019, 4/5), XGBoost (Isolation Forest +0.0036, 4/5; LOF unstable), SVM (accuracy unchanged).
  - Regression, random forest: Isolation Forest −€3.60 (2/5), **LOF −€9.75 RMSE (4/5)**.
- [x] Recorded in nb04 §11–12 and the final decision, nb07 §2.2 and summary, `docs/preprocessing_decisions.md` §9 and the `config.yaml` comment.
- [ ] **Regression follow-up:** re-test `anomaly: {method: lof}` with the tuned regressors in nb08, the only candidate left.
- [ ] **Guess first** (course step): write the pre-run guess and the outcome in the README.

### 8.3 Other options (only if 8.2 or nb04 makes them worth it)

- [ ] **Train-only removal as a pipeline step:** an `imblearn` `FunctionSampler` inside an `imblearn.pipeline.Pipeline`, so `main.py` and nested tuning can use it.
  - Check that it works with `CustomerHistoryFiller` and save/load, and add `imbalanced-learn` to `requirements.txt`.
  - Candidates from nb04 §9: classification LOF / k-NN distance (+0.0024 / +0.0026, mixed folds); regression Isolation Forest (+€21.6, 3/5 folds).
- [ ] **Re-run nb04's removal detectors (§9) after the real preprocessor**, as nb12 does. Today they see median-imputed, `RobustScaler`-scaled numeric columns, without the history fill or row bounds. (The §11 anomaly score already uses the real preprocessor.)
- [ ] **Capping:** nothing new to build. Revisit only together with the `prior_mean_gap_days` log/cap item in §1 (`log1p` +0.0065 accuracy, 4/5 folds).
- [ ] **Tune `prep__numeric__anomaly__n_neighbors`** (lower limit above the largest identical group, which is 2), only if LOF survives the nb08 re-test.
