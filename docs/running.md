# Running and checking the pipelines

[Project home](../README.md) · [Decision guide](README.md) · [Methods](methods.md) · [Commands](running.md) · [Interpretation](interpretation.md)

Use the [quick start](../README.md#quick-start) to build the delivery files on Windows or macOS. Run all commands from the repository root with the project environment active.

## Optional training and checks

The development commands below also write fitted models. After a development run, repeat the all-rows refit before generating delivery predictions. The tests and the saved recovery summary can run independently. The threshold experiment fits additional models.

```bash
python main.py                          # both tasks
python main.py --task classification    # or: --task regression
```

### Checks and experiments

```bash
python tests/test_pipeline.py           # automated pipeline checks
python tests/test_classification_config.py  # config, oblique models, calibration and export
python tests/test_nested_selection.py       # nested threshold and leakage checks
python tests/test_explainability.py         # OOF, campaign and prediction-space checks
python tests/test_finalization.py           # frozen config and single-evaluation guard
python tests/test_automated_explainability.py  # original fold models and automatic XAI
python tests/test_invariance.py              # leakage: future rows and other test rows change no prediction
python tests/test_gap_bounds.py              # limits for the last purchase gap: maths, edge cases, folds
python -m unittest discover -s tests -p test_history_recovery.py  # optional purchase history study
python -m experiments.recovery_summary  # check the archived development folds without fitting models
python tests/test_explain.py               # permutation importance, SHAP, LIME on a small pipeline
```

The optional nested threshold study uses development data.

```bash
python -m classification.threshold_experiment
```

## Prediction examples

```bash
python predict.py data/examples/new_purchases.csv predictions.csv   # predict new purchases with the saved models
python predict.py data/raw/test.csv predictions.csv --task classification
python predict.py data/raw/test.csv results/purchase_predictions.csv --submissions-dir results/replayed
python -c "import pandas as pd; pd.read_csv('data/raw/test.csv', nrows=1).to_csv('results/one_purchase.csv', index=False)"
python predict.py results/one_purchase.csv results/one_prediction.csv --single
```

With both tasks, the per-purchase output gives the return probability, return decision, expected spend
conditional on return, and `expected_spend_eur` (probability times conditional spend, with zero spend on
non-return). A new purchase uses the same columns as `test.csv`.

## Files written by training

For each task, `main.py` loads and validates the data, cleans it, sets the locked test set aside, cross-validates the configured pipeline against a dummy baseline, optionally tunes it (Optuna + nested CV; for classification the notebook 07 protocol, archived in `results/classification_<model>_<run>/`, which `finalize_classification.py` can read for the historical-holdout report), refits it, saves it, writes the test.csv predictions and then, for classification, explains it: the saved model in `results/explain_<run>/` (SHAP and LIME in-sample, permutation importance on fold models) and the fold models out of fold in `results/classification_<model>_<run>/explainability/`. An explanation failure only warns. `test_set.evaluate: true` reports the chosen models on the historical holdout (already observed by earlier runs); for delivery, `--refit-on-all-rows` refits on every eligible labelled purchase, including gap rows.

| Output (git-ignored) | Content |
|---|---|
| `results/runs.csv` | scoreboard: one row per run and task |
| `results/<task>_<model>_<run>.txt` | full run report (per-fold scores, tuning, out-of-fold diagnostics) |
| `results/predictions/classification.csv` | Kaggle submission (`ID`, `repeat_purchase_90d`), checked against `sample_submission.csv` |
| `results/predictions/regression.csv` | conditional spend for predicted returners (`ID`, `repeat_purchase_90d`, `spend_next_90d`), created when both tasks run |
| `results/predictions/regression_all_purchases.csv` | conditional spend for every input purchase, useful for regression-only runs |
| `models/<task>_pipeline.joblib` | fitted pipeline (preprocessing + model), ready for `predict.py`, or `src/pipeline.py` → `load_pipeline()` / `predict_new_records()` |
| `models/<task>_pipeline.versions.json` | the library versions the pipeline was saved with; `load_pipeline()` warns when the installed ones differ |

`results/`, `models/` and `predictions.csv` are generated and git-ignored.

## Predicting new data (`predict.py`)

```bash
python predict.py <input.csv> [output.csv] [--task classification|regression|both] [--config config.yaml] [--single] [--submissions-dir DIR]
```

It loads the pipelines saved by `python main.py` and predicts a CSV with the columns of test.csv (original Portuguese or English names; no target needed). There is no training. Every row goes through the same stateless cleaning as training: placeholder tokens → `NaN`, schema checks, consistency rules and the customer-table join. Then the saved pipeline fills the gaps with what it learned in training (frozen customer history, imputers) and encodes categories never seen in training. **No row is dropped, not even a duplicate.** The output has one row per input row, in the input's order:

| Column | Content |
|---|---|
| `ID` | the purchase id, as in the input |
| `repeat_probability` | probability that the customer buys again within 90 days |
| `repeat_purchase_90d` | that prediction at threshold 0.5 (0/1, as in the Kaggle file) |
| `spend_next_90d` | predicted spend in the next 90 days **if** the customer returns, in euros (the regression only learned from returning customers) |
| `expected_spend_eur` | Probability of returning times conditional spend, with zero spend on non-return |

`data/examples/new_purchases.csv` holds 20 test.csv purchases made messy on purpose: placeholder tokens, a blank value, an unseen and an invalid category label, a customer with no history, the `1000000000` placeholder and the same purchase twice. It gives 20 predictions. `predict.py` stops with a clear message naming every missing column when the input lacks one the model needs. It also warns when the installed library versions differ from the saved ones. Only load `.joblib` files you trust: loading one can run code.

## Configuration

Every rule and modelling choice lives in [`config.yaml`](../config.yaml), with comments pointing to the notebook section that justifies it.

| To… | Edit |
|---|---|
| change the model | `<task>.model.type` and `params` (dummy, logistic_regression / ridge, knn, svm, decision_tree, random_forest, extra_trees, gradient_boosting, hist_gradient_boosting, xgboost; classification also supports oblique_tree, oblique_random_forest, blend_lr_et, blend_lr_svm_et) |
| enable tuning | `<task>.tuning.enabled: true` (search spaces in `<task>.tuning.search_spaces`) |
| change the metrics | `<task>.metrics`, `<task>.selection_metric` |
| change the recipe | `<task>.preprocessing` or the shared `preprocessing` section (encoder, scaler, imputation, `exclude_features`, `selection`) |
| change the numeric imputer | `imputation.numeric_strategy`: median \| mean \| constant \| knn \| iterative \| random_forest; `categorical_helpers: true` lets knn / iterative / random_forest also see the categories; `n_imputations: 5` (iterative only) trains 5 pipelines on drawn datasets and averages them. The imputer is shown on the scoreboard |
| deliver the final models | `python main.py --refit-on-all-rows`, then `predict.py` (see the [quick start](../README.md#quick-start)); keep both holdout flags false for normal runs |
| report the historical holdout once | `python finalize_classification.py --run-dir results/classification_oblique_random_forest_<run>` (also refits on all labelled rows: model and Kaggle file in `final_deployment/`) |
| report on the historical holdout after selection | `test_set.evaluate: true` |
| train delivery models on all eligible labels | `--refit-on-all-rows` or `test_set.refit_on_all_rows: true` |
| change the explanations | `explain` (rows, background, repeats, LIME seeds, purchases to explain, groups of correlated columns) |

## Classification run archives

Run `python main.py --task classification` for one configured candidate. It saves fold-specific decisions and `frozen_config.yaml` in the run folder. The latter fixes the exact model parameters and threshold; keep both holdout flags false during experimentation. The CLI refuses locked-test evaluation while tuning or threshold optimization is enabled. `untuned` in the CLI scoreboard is the original configured-threshold baseline, not a threshold-matched estimate of the tuning gain. For this completed run use the dedicated finalisation command below, not another experimental `main.py` run. It does not repeat CV or Optuna. The locked test was examined historically and is not an untouched independent check. `predict.py` uses the saved model and matching frozen config (no retraining).

## Explaining the fitted folds

Replace `<model>` and `<run>` in any example with the directory name from a completed training run.

`python main.py --task classification` now optionally runs permutation SHAP and LIME
**after** saving the model, scores and submission. No new classifier fit or tuning is
performed for explanations. Enable or disable it within the existing classification
block (do not duplicate or replace that block):

```yaml
explainability:
  enabled: true
  shap: true
  lime: true
  background_samples: 24
  explain_samples_per_fold: 6
  shap_permutations: 5
  lime_samples_per_fold: 3
  lime_background_samples: 512
  lime_num_samples: 1500
  random_state: 42
```

This works with fixed or recent-OOF thresholds and with/without tuning. Regression
and the default shared CV API are unchanged. Only the exact original outer-fold
estimators, not reconstructed models, are used; archived probabilities, thresholds
and binary decisions are checked before explaining. Background rows belong to the
same fold's training period; explained rows are outer validation rows from the
**development set**, never the locked test or test.csv. For ensembles, the full
weighted soft vote is explained in member-specific transformed coordinates;
SVM uses its calibrated probability. Projected trees are explained before their
random projection. Feature names come from the fitted preprocessing/selection
steps when available; unknown transformed coordinates are explicitly labelled.
Perturbations may be synthetic; the results are descriptive rather than causal.

For each enabled run, `results/classification_<model>_<run>/` contains:

- `explainability_models/`: original `fold_1.joblib` … `fold_5.joblib`, `oof.csv`,
  and `development.sha256` (keep these local, as estimators can contain training history).
- `explainability/`: `status.json`, `shap_values.csv`, `shap_importance.csv`,
  `shap_summary.png`, `shap_beeswarm.png`, `lime_profiles.csv`,
  `lime_explanations.csv`, `lime_profiles/*.png`, and a scope/limitations README,
  according to the enabled methods. The contribution plot uses within-feature
  ranks for colour; SHAP importance includes coverage for variable fold features.

For the default five folds, the settings request up to 30 SHAP and 15 LIME
observations. Set `enabled: false` for rapid model sweeps. SHAP/LIME are already
listed in requirements.txt; missing dependencies cause an explicit error and
`status.json` records failure, but previously saved models and predictions remain.
To regenerate explanations without refitting, use the actual run directory:

```bash
python explain_classification.py --run-dir results/classification_<model>_<run>
```

Optional `--shap-only` or `--lime-only` recomputes only that method; status describes
the latest requested methods, and previously generated outputs for the other method
are retained. Replay checks development data identity, fold positions and original
OOF predictions; do not reuse an old archive after preprocessing changes.

The automated step applies to `main.py` classification runs, not `predict.py`
or `finalize_classification.py` (which reads the archive of one chosen run; see the historical holdout section). Notebook 07 shows the final model's OOF diagnostics,
campaign view and SHAP/LIME; the CLI can also explain the saved fold models.
Keep both test_set flags false during all experiments.

## Historical holdout reporting

Keep this step separate from training and prediction. `finalize_classification.py` checks an archived run, reports on the historical holdout and then refits the frozen model on every eligible labelled row (development, gap and locked-test rows), the same rows as `main.py --refit-on-all-rows`. Replace the example run paths below and in the explanation commands with real paths from your run. Check the archive first. Only the second command scores the historical period.

The finalisation reads one archived run: `main.py`'s (`results/classification_<model>_<run>/`) or, with the same layout, the 7 December notebook's (`results/nb07_projection_v2_<run>/`). Nothing about the run (name, threshold, parameters, row counts, scores) is hard-coded; everything comes from its `frozen_config.yaml` and is checked against the archive. Run from the repository root.

```bash
python finalize_classification.py --run-dir results/classification_oblique_random_forest_<run> --check-only
python finalize_classification.py --run-dir results/classification_oblique_random_forest_<run>
```

The check-only command verifies the selected model, the parameters against the best final trial (or, for a run with tuning off, that the model is the configured one with no frozen parameters), the threshold (recomputed from the archived OOF predictions with the run's threshold policy), the comparison against the fold scores, and the development folds, without fitting or scoring the holdout. The final command fits on the development rows and scores the locked rows once, then refits the unchanged pipeline on every eligible labelled row and writes its model and Kaggle file. It never uses the locked score for decisions. An exclusive local marker prevents repeating the locked evaluation for that archive; if interrupted after the marker is created, inspect the saved files rather than deleting the marker or rerunning blindly.

Outputs are under the run's `final_deployment/` directory: `locked_test_metrics.csv`, `final_comparison.csv`, `classification_pipeline.joblib`, `submission.csv`, `config_classification_final.yaml` (a verbatim copy of the archived frozen config), `manifest.json` and `final_report.md`, also written to `docs/experiments/final_classification.md`. The archived 7 December notebook (§12) shows that day's logistic-regression table; it is not rerun.
