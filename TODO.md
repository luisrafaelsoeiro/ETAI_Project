# Next steps

Status on 2026-11-25. Branch `classification-modelling` now includes the latest `data-preprocessing` (final feature engineering and selection, dashboard export). Nothing has been merged into `main` yet.

## 1. Classification (this branch)

- [ ] **Re-run notebook 07 end to end** on the merged code (nb06 final feature lists). Replace every *"Conclusion pending rerun"* placeholder (sections 2.1, 3, 5, 6, 11) with conclusions read from the new outputs, using the descriptive fold-by-fold rule (the 2SE rule is withdrawn).
- [ ] **Put the chosen model into `config.yaml`**: nb07 selects tuned logistic regression (`C = 0.024`, `class_weight: balanced`), but the config still has the untuned `{max_iter: 2000}`. Confirm after the rerun, then update `classification.model.params`.
- [ ] Decide the **classification threshold** for the Kaggle file (0.5 with `class_weight: balanced` predicts only 48.6 % returners against a 60 % rate in the latest period; see nb07 §7).
- [ ] Confirm the **column exclusions** on the final model (nb07 §2.1 / nb06 §8–9.1): the 6 excluded columns and `is_first_purchase`.
- [ ] Test the cheap fixes listed in nb07 §11: log transform or cap of `prior_mean_gap_days`, month as a categorical or cyclic feature, dropping `cost`.
- [ ] Fill in the "Not changed by this notebook" list in nb07 §11 (it is empty).

## 2. Bring the branches together

- [ ] Agree on the **notebook numbering** before merging. Today two notebooks share 07 (`07_classification_modelling`, `07_dashboard_export`) and two share 08 (`08_missing_values_and_deployment`, `08_regression_modelling`). Proposal: 00 exploration, 01–06 preprocessing, 07 classification, 08 regression, 09 missing values + deployment, 10 dashboard export. Update the `[NN §x]` references in README / config / docs.
- [ ] Merge into one integration branch, then into `main`, in this order:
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

- [ ] **Locked test set:** both nb07 and nb08 have already scored it, so it is no longer unseen. Record this in the README (it still says "has not been scored yet") and do not tune on it again.
- [ ] Final run with the chosen models: `test_set.evaluate: true`, then `refit_on_all_rows: true`.
- [ ] Generate and submit the Kaggle file (`results/predictions/classification.csv`), checked against `sample_submission.csv`.

## 5. Open items still listed in the README

- [ ] Compare the preprocessed models with the week-2 baseline.
- [ ] Leakage demo: fitting the scaler / encoder on all rows vs per fold.
- [ ] Re-check the shared exclusions and the kept flags on each final model (nb06 §8, §9, §9.1).

## 6. Deliverables

- [ ] Dashboard: build it on `data/dashboard/*.csv`.
- [ ] Client interface for single new purchases (today `predict.py` takes a CSV).
- [ ] Final report / presentation: drivers of return (nb07 §10) and of spend (nb08 §9), business value of the threshold (nb07 §7).
