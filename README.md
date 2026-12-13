# ETAI 2026/27 | Customer Repurchase & Spend Prediction

Group project for **Everything & Then Some, Ltd.**, a diversified wholesaler. From historical purchase data, the project answers two questions for every customer purchase:

1. **Classification:** will the customer buy again within the next 90 days? (`repeat_purchase_90d`)
2. **Regression:** if they return, how much will they spend in those 90 days? (`spend_next_90d`)

Customers unlikely to return can be targeted with retention incentives; customers expected to spend more can be prioritised for account management.

**Team:** David Carrilho (20231693) · Diogo Padilha (20260620) · Luís Soeiro (20211536) · Maria Inês Santos (20231630)

---

## Results

| Task | Model | Development (temporal CV) | Locked test | Reference |
|---|---|---|---|---|
| Classification | Oblique random forest (sparse random projections + bagged trees, tuned on ROC-AUC) with the 7 calendar columns, fixed threshold **0.5**, seed 42 | nested F1 **0.7528** (mean of 4 seeds, 0.7489–0.7572; seed 42: 0.7572; chosen at 0.7524 before the gap limits of 13 December) vs logistic regression 0.7429 | not used for any decision | always-returns F1 0.7117 |
| Regression | Histogram gradient boosting averaged 50/50 with the business rule (`count_365d × mean purchase value / 4`), target in euros | RMSE **1890.63** (1890.67 before the gap limits; rule alone 1953.46; better on 4/5 folds; MAE 1211 vs 1278; corrected p = 0.57) | historical holdout: rule better on RMSE (2358.61 vs 2389.15), blend better on MAE (1224.67 vs 1266.11) | dummy RMSE 2472 |

F1 on the repurchase class is the **Kaggle metric (confirmed)**. The classifier was chosen on 12 December 2026 from nine algorithms compared on the adopted recipe (target encoding, MinMax, `log1p`) with the same nested temporal protocol, then a 2 × 2 comparison of model × calendar columns over 4 seeds ([review](docs/review_20261212.md), sections 2, 6 and 7). Mean F1 at 0.5: oblique RF + calendar 0.7524, logistic regression + calendar 0.7511, oblique RF 0.7481, logistic regression 0.7429. The oblique RF + calendar is the only configuration whose gain also holds on the three most recent folds (0.7438 vs 0.7382). The advantage is small, no corrected p-value is below 0.05 (0.16–0.51 against logistic regression), and the 2 × 2 comparison was motivated by results already seen, so it is exploratory. A threshold learned on inner validation rows lowers F1 (0.7438 recent 18 months, 0.7442 all inner rows), so the threshold is a fixed 0.5. Reproduce with `python -m classification.model_comparison`, `python -m classification.feature_ablation` and `python -m classification.calendar_study`; [notebook 07](notebooks/07_classification_modelling.ipynb) shows the results and fits the final model.

**Kaggle public leaderboard (sanity check only, 12 December 2026):** the official submission (oblique RF + calendar, threshold 0.5, `main.py --refit-on-all-rows` + `predict.py`; 700 predicted returners of 986) scored **0.80407** public F1. The leaderboard was not used to choose the model or the threshold: it covers only ~70 % of test.csv (the private 30 % is still unseen), and choosing on it would overfit it. For the record, the same model at threshold 0.45 (762 predicted returners) scored 0.78468, consistent with the development finding that a lower threshold does not help.

Development comparison scores are means from 5 expanding-window temporal folds (see [Validation](#validation)); the final locked-test score is reported separately. The locked test set was scored by the 7 December notebook 07 run and is therefore no longer unseen; it must not be used for further tuning.

---

## Quick start

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS or Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Official delivery path** (the models and the Kaggle file the team delivers; about 30–40 minutes on a laptop):

```bash
python main.py --refit-on-all-rows      # evaluate, then train both delivery models on every eligible labelled row
python predict.py data/raw/test.csv results/purchase_predictions.csv --submissions-dir results/replayed
```

The second command reloads the saved models from `models/` and writes `results/replayed/classification.csv`, identical to `results/predictions/submission.csv` from the first. Other commands:

```bash
python main.py                          # both tasks
python main.py --task classification    # or: --task regression
python main.py --refit-on-all-rows      # train the delivery models on all eligible labelled rows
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
python -m unittest tests.test_explain       # permutation importance, SHAP, LIME on a small pipeline
python -m classification.threshold_experiment  # fixed vs learned threshold, nested (development only)
```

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

For each task, `main.py` loads and validates the data, cleans it, sets the locked test set aside, cross-validates the configured pipeline against a dummy baseline, optionally tunes it (Optuna + nested CV; for classification the notebook 07 protocol, archived in `results/classification_<model>_<run>/`, which `finalize_classification.py` can read for the historical-holdout report), refits it, saves it, explains it (classification, `results/explain_<run>/`), and writes the test.csv predictions. `test_set.evaluate: true` reports the chosen models on the historical holdout (already observed by earlier runs); for delivery, `--refit-on-all-rows` refits on every eligible labelled purchase, including gap rows.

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

### Predicting new data (`predict.py`)

```bash
python predict.py <input.csv> [output.csv] [--task classification|regression|both] [--config config.yaml]
```

It loads the pipelines saved by `python main.py` and predicts a CSV with the columns of test.csv (original Portuguese or English names; no target needed). There is no training. Every row goes through the same stateless cleaning as training: placeholder tokens → `NaN`, schema checks, consistency rules and the customer-table join. Then the saved pipeline fills the gaps with what it learned in training (frozen customer history, imputers) and encodes categories never seen in training. **No row is dropped, not even a duplicate.** The output has one row per input row, in the input's order:

| Column | Content |
|---|---|
| `ID` | the purchase id, as in the input |
| `repeat_probability` | probability that the customer buys again within 90 days |
| `repeat_purchase_90d` | that prediction at threshold 0.5 (0/1, as in the Kaggle file) |
| `spend_next_90d` | predicted spend in the next 90 days **if** the customer returns, in euros (the regression only learned from returning customers) |

`data/examples/new_purchases.csv` holds 20 test.csv purchases made messy on purpose: placeholder tokens, a blank value, an unseen and an invalid category label, a customer with no history, the `1000000000` placeholder and the same purchase twice. It gives 20 predictions. `predict.py` stops with a clear message naming every missing column when the input lacks one the model needs. It also warns when the installed library versions differ from the saved ones. Only load `.joblib` files you trust: loading one can run code.

### Configuration

Every rule and modelling choice lives in [`config.yaml`](config.yaml), with comments pointing to the notebook section that justifies it.

| To… | Edit |
|---|---|
| change the model | `<task>.model.type` and `params` (dummy, logistic_regression / ridge, knn, svm, decision_tree, random_forest, extra_trees, gradient_boosting, hist_gradient_boosting, xgboost; classification also supports oblique_tree, oblique_random_forest, blend_lr_et, blend_lr_svm_et) |
| enable tuning | `<task>.tuning.enabled: true` (search spaces in `<task>.tuning.search_spaces`) |
| change the metrics | `<task>.metrics`, `<task>.selection_metric` |
| change the recipe | `<task>.preprocessing` or the shared `preprocessing` section (encoder, scaler, imputation, `exclude_features`, `selection`) |
| change the numeric imputer | `imputation.numeric_strategy`: median \| mean \| constant \| knn \| iterative \| random_forest; `categorical_helpers: true` lets knn / iterative / random_forest also see the categories; `n_imputations: 5` (iterative only) trains 5 pipelines on drawn datasets and averages them. The imputer is shown on the scoreboard |
| deliver the final models | `python main.py --refit-on-all-rows`, then `predict.py` (see Quick start); keep both holdout flags false for normal runs |
| report the historical holdout once | `python finalize_classification.py --run-dir results/classification_oblique_random_forest_<run>` (no model or Kaggle file) |
| report on the historical holdout after selection | `test_set.evaluate: true` |
| train delivery models on all eligible labels | `--refit-on-all-rows` or `test_set.refit_on_all_rows: true` |
| change the explanations | `explain` (rows, background, repeats, LIME seeds, purchases to explain, groups of correlated columns) |

### Classification protocol update — Blocks A and B (2026-12-06)

The classification registry now implements `oblique_tree` as
`SparseRandomProjection → DecisionTreeClassifier`, and `oblique_random_forest`
as `BaggingClassifier` over independently seeded copies of that pipeline.
Both are placed after the unchanged shared preprocessing, so projection matrices
are fitted inside each training fold. This is the classroom-style construction,
not the node-wise SPORF algorithm of [Tomita et al. (2020), *Sparse Projection
Oblique Randomer Forests*, JMLR 21(104), 1–39](https://www.jmlr.org/papers/v21/18-664.html).
No `treeple` dependency is required. Previous treeple scores and submissions are
historical and must not be attributed to these models.

The common development protocol is 5 expanding-window folds, a 90-day gap,
20 Optuna trials per outer fold and 40 final trials. Optuna maximises ROC-AUC
(log-loss is also available), while the selection metric is F1. Brier and
log-loss are reported as positive errors. Balanced class weights have been
removed from the production search spaces; historical notebook ablations remain
as evidence, not as the final configuration. Block B compared learned thresholds (recent inner OOF predictions) with the fixed 0.5; the final configuration uses the fixed 0.5 (see Results).

`results/runs.csv` retains historical rows; new classification rows carry
`protocol=projection_v2_nested_f1` and the printed scoreboard filters to
that protocol. Filter on the protocol for comparisons, and use the archived
config and run identifier to recover the exact model. `submission.csv` always
represents the latest run. Both holdout flags are disabled for experiments.

---

## Repository structure

```text
ETAI_Project/
├── main.py              # entry point: python main.py [--task classification|regression]
├── predict.py           # predicts a CSV of new purchases with the saved models (no training)
├── replay_classification.py  # replays one archived classifier + its run config on test.csv (threshold checked)
├── config.yaml          # every rule and choice, in pipeline order
├── data/                # raw files (never modified), dashboard export, examples/new_purchases.csv for predict.py;
│                        #   data dictionary in data/README.md
├── notebooks/           # evidence for every decision, in workflow order (see below)
├── src/                 # shared code: data loading, cleaning, customer table, customer history,
│                        #   preprocessing recipe, pipeline, evaluation, tuning, results
├── classification/      # task-specific: training rows, model registry, metrics and reports
├── regression/          # task-specific: training rows, model registry, metrics and reports
├── tests/               # test_pipeline.py: 39 checks (leakage, time order, cleaning, schema, save/load, Kaggle format, …)
├── docs/                # detailed decision records and experiment evidence
└── results/, models/    # generated by main.py (git-ignored)
```

Shared logic is implemented once in `src/`; each task package holds only what differs (training rows, models, metrics). The notebooks import the pipeline's own functions, so the evidence and `main.py` always run the same code.

### Notebooks

| Notebook | Content |
|---|---|
| `00_data_exploration` | dataset overview, data quality, targets, customer behaviour (incl. weekend analysis) and conclusions; start here ([review notes](docs/mines_notebook_review.md)) |
| `01_data_cleaning` | diagnosis, schema validation, identity and consistency rules, duplicates, locked test set, temporal folds |
| `02_customer_table` | cleaning and joining `clientes.csv` |
| `03_missing_values` | missingness diagnostics, exact recoveries, customer-history fill, imputer comparison |
| `04_outlier_detection` | data errors vs valid extremes; transformations and row removal tested in temporal CV |
| `05_pipeline_and_models` | preprocessing recipe, encoder × scaler comparison, first model comparison |
| `06_feature_engineering_selection` | redundancy, relevance, permutation importance, engineered features, feature selection |
| `07_classification_modelling` | the final classifier (oblique RF + calendar, threshold 0.5): how it was chosen (saved comparison, re-runnable by code), its final fit, OOF calibration, segments, threshold sweep, campaign and gains, SHAP/LIME. The 7 December protocol (logistic regression) is archived, with its outputs, in [`docs/experiments/07_classification_modelling_20261207.ipynb`](docs/experiments/07_classification_modelling_20261207.ipynb) |
| `08_regression_modelling` | conditional spend: model comparison, business-rule blend, tuning, residuals and spend drivers ([review](docs/regression_notebook_review.md)) |
| `09_missing_values_and_deployment` | imputers as a setting (median … missForest, categorical helpers, multiple imputation), hidden-value test, saving the model and `predict.py` |
| `10_dashboard_export` | cleaned purchases and customers for the dashboard |
| `11_time_dependent_checks` | F1 walk-forward, threshold stability, annual and quarterly results; the historical temporal audit with the earlier leakage experiments is not in this repository |

---

## Methodology

### Data

| File | Rows | Content |
|---|---|---|
| `train.csv` | 6,534 purchases (2015-07 → 2025-02) | predictors and both targets |
| `test.csv` | 986 purchases (2025-05 → 2026-10) | predictors only; Kaggle predictions |
| `clientes.csv` | 1,143 customers | customer master data (used by the regression); a snapshot extracted in 2026, after every train.csv purchase |

Each row is one purchase occasion; every predictor is known at the moment of the purchase. 184 of the 206 test customers also appear in train. Column definitions: [`data/README.md`](data/README.md).

### Validation

- **Temporal, never random:** test.csv lies strictly after train.csv, so validation always predicts the future from the past.
- **Locked test set:** the latest 20 % of purchases (2023-06 → 2025-02), with a 90-day gap before it (classification: 5,024 development / 1,286 test rows; regression: 2,659 / 685).
- **Cross-validation:** 5 expanding-window folds inside the development set, with the same 90-day gap.
- **No leakage:** every fitted step (imputers, encoders, scalers, customer history) is refitted inside each fold. A fit's customer history reaches its last training date + 90 days: the gap rows are history (their predictors are known) but never training rows (their labels are not), so each validation block sees the history known at its start, like test.csv.
- **Retraining cadence (walk-forward):** on the same 1,034 development purchases (2021-10-01–2023-03-18), pre-window-tuned LR with a fixed pre-window threshold of 0.3683 gives pooled F1 0.7216 (monthly), 0.7250 (quarterly), 0.7247 (six-monthly), and **0.7295 (trained once)** versus always-returns F1 0.6710 (the first run, on 8 December, gave 0.7227, 0.7223, 0.7237 and 0.7311). One-off training had the highest observed F1 in both runs of this retrospective experiment, supporting one model for the Kaggle batch; this is not proof that retraining never helps. [Notebook 11](notebooks/11_time_dependent_checks.ipynb) §1 (reproducible run, 13 December 2026); the separate test-environment evidence is historical and not in this repository. This experiment was not repeated for the final oblique random forest.
- **Decision rule (final, 13 December 2026):** on the same temporal folds, one rule for both tasks weighs together the mean of the main metric, the consistency across folds (the most recent included) and seeds, the practical size of the gain, the statistical evidence and the simplicity of the option. The Nadeau–Bengio corrected paired t-test (variance inflated because expanding folds share training rows; approximate for temporal folds) is complementary evidence, not a pass/fail cut-off: with 5 folds it can rarely reach p < 0.05, and p > 0.05 is not proof of equality. Cleaning rules also need mathematical coherence and a good reconstruction of known values. From 9 to 11 December the preprocessing decisions used a stricter rule (better mean **and** p < 0.05, `classification.selection.select_model`, kept to reproduce them); they are kept in their context ([evaluation corrections §9](docs/evaluation_corrections.md)).

### Preprocessing

| Kind of step | Examples | Runs on |
|---|---|---|
| **Stateless rules** (nothing learned) | placeholder tokens → `NaN`, schema validation, invalid values → `NaN`, consistency rules, exact recovery from identities, structural zeros + flags | train.csv, test.csv and any new record |
| **Customer history** | gaps filled from the same customer's strictly earlier purchases; then, for the days since the previous purchase and the mean gap when both are still missing, the middle of the limits the row's own window counts imply | inside the pipeline, frozen per fit at the validation start |
| **Training-row decisions** | 65 almost-empty rows removed (6,534 → 6,469); no duplicates found | training file only |
| **Fitted steps** | row-bounded median imputation, missing indicator, target encoding, scaling | inside the pipeline, training rows only |

Key decisions:

- **Recover before imputing:** 762 values are recomputed exactly from identities (e.g. mean purchase value = total spend / purchase count) instead of being estimated.
- **Structural vs unknown:** history statistics that cannot exist (e.g. gap days on a first purchase) are set to 0 and flagged (`is_first_purchase`, `has_gap_history`).
- **Last purchase gap:** when the days since the previous purchase and the mean gap are both unknown and history can't recover them, the window counts bound the days (a window with no purchase: more than *w* days; *c* purchases in *w* days: at most *w* − *c* + 1); the middle of the limits replaces the median (about 3× closer on hidden values, [notebook 03](notebooks/03_missing_values.ipynb) §17).
- **Impossible values:** 24 consistency rules; inflated values (e.g. a previous maximum above total spend) are set to missing and imputed within the row's own limits.
- **Outliers:** plausible extremes are kept; no statistical deletion, capping or log transform gave a consistent gain.
- **Features:** redundant sums, noise and identifiers removed; columns without signal excluded per task. Final model inputs: classification adds `active_windows` and the 7 calendar columns (purchase month, weekday, quarter, month sine and cosine, month end, holiday season); regression uses the purchase-time recipe of notebook 08 (date parts, years as customer), without customer-table geography or `active_windows`.

Full details, with counts and evidence for every rule: [preprocessing reference](docs/preprocessing_reference.md). Rationale and evidence status of each choice: [decision register](docs/preprocessing_decisions.md). Protocol corrections of 2026-11-15 and 2026-12-02: [evaluation corrections](docs/evaluation_corrections.md). Controlled experiments: [recipe comparisons](docs/recipe_comparisons.md), [preprocessing experiments](docs/preprocessing_experiments.md).

### Classification modelling

**Final choice (12 December 2026).** `classification/model_comparison.py` compares nine algorithms (logistic regression, SVM, oblique tree, random forest, extra trees, histogram gradient boosting, XGBoost, oblique random forest, LR + SVM + ET blend) on the adopted recipe, with the protocol below and three threshold policies. At the fixed 0.5: oblique RF 0.7502, blend 0.7468, RF 0.7462, ET 0.7455, LR 0.7429, HGB 0.7407, XGBoost 0.7384, SVM 0.7305, oblique tree 0.7158 ([results](docs/experiments/model_comparison_20261212/)). The oblique RF's 0.7502 was its best seed: over 4 seeds it averages 0.7481, and its gain over LR came from the two earliest folds. A feature ablation on LR then found the calendar columns the only promising group (+0.008, 4/5 folds; `python -m classification.feature_ablation`, [19 variants](docs/experiments/feature_ablation_20261212/README.md)). `classification/calendar_study.py` crosses both choices: oblique RF + calendar has the highest mean (0.7524), wins all 5 folds against LR for 3 of 4 seeds, and keeps its gain on the three most recent folds. It is the final model, with seed 42 (fixed beforehand) and threshold 0.5. Its edge over LR + calendar (0.7511) is small. The comparison is exploratory and without statistical significance; report the 4-seed mean, not the best seed.

**Earlier protocol (7 December, logistic regression selected; historical).** The [archived notebook 07](docs/experiments/07_classification_modelling_20261207.ipynb) holds the development-only protocol of that day: seven candidates (LR, SVM, oblique tree, RF, ET, oblique RF and LR+SVM+ET), identical preprocessing, nested temporal ROC-AUC tuning (20 per outer fold), and F1 thresholds selected on the latest 18 months of inner OOF predictions. It reports fold dates, always-returns F1, Brier, calibration and segment diagnostics; comparison uses an approximate corrected paired t-test and a predeclared one-SE simplicity order. The selected candidate receives 40 final trials; its deployment threshold is selected from recent outer OOF rows. The completed run selected logistic regression, with the highest mean F1 (0.7392) and the simplest model within the one-SE band (cutoff 0.7276). Corrected p-values do not establish superiority of another candidate. The earlier accuracy/F1 experiments are not in this repository. Balanced class weights are excluded because the historical marginal gain did not justify underpredicting returners; thresholds control the operating point. Campaign curves, threshold sweeps and gains use saved outer development OOF predictions. SHAP uses permutation explanations for LR, SVM and both oblique estimators on fold-local transformed features; LIME uses the selected model with fold-training backgrounds. The SVM callable retains its fitted sigmoid calibration. Explanations and business scenarios are descriptive, not causal. Sections 8–10 completed in AC2: the selected LR models reproduce their archived OOF probabilities, and LIME explains 15 profiles with variable local fidelity. The reconstructed SVM folds 3 and 5 changed no decisions; reconstructed oblique-tree fold 3 differed by up to 0.419206 probability and changed 77/837 decisions. Its SHAP values explain that refit, not the original OOF estimator. No archived comparison scores were replaced. No locked-test charts are produced. F1 is the Kaggle metric (confirmed). The 7 December selection used the one-SE rule; under the current decision rule the choice is the same, because logistic regression had the highest mean F1 (the smallest corrected p against it was 0.21). Its learned threshold was later replaced by a fixed 0.5 (see Results).

Run `python main.py --task classification` for one configured candidate. It saves fold-specific decisions and `frozen_config.yaml` in the run folder. The latter fixes the exact model parameters and threshold; keep both holdout flags false during experimentation. The CLI refuses locked-test evaluation while tuning or threshold optimization is enabled. `untuned` in the CLI scoreboard is the original configured-threshold baseline, not a threshold-matched estimate of the tuning gain. For this completed run use the dedicated finalisation command below, not another experimental `main.py` run. It does not repeat CV or Optuna. The locked test was examined historically and is not an untouched independent check. `predict.py` uses the saved model and matching frozen config (no retraining).

### Automated classification explainability — Block E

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
or `finalize_classification.py` (which reads the archive of one chosen run; see Block D). Notebook 07 shows the final model's OOF diagnostics,
campaign view and SHAP/LIME; Block E is the one-model CLI counterpart.
Keep both test_set flags false during all experiments.

### Final classification deployment — Block D

**Not the delivery path.** The delivered model is the one `python main.py --refit-on-all-rows` saves in `models/`, which `predict.py` uses (see Quick start). This command is kept only to report the frozen model once on the historical holdout; its `final_deployment/` model and submission are not the ones delivered.

The finalisation reads one archived run: `main.py`'s (`results/classification_<model>_<run>/`) or, with the same layout, the 7 December notebook's (`results/nb07_projection_v2_<run>/`). Nothing about the run (name, threshold, parameters, row counts, scores) is hard-coded; everything comes from its `frozen_config.yaml` and is checked against the archive. From the project root:

```bash
python finalize_classification.py --run-dir results/classification_oblique_random_forest_<run> --check-only
python finalize_classification.py --run-dir results/classification_oblique_random_forest_<run>
```

The check-only command verifies the selected model, the parameters against the best final trial, the threshold (recomputed from the archived OOF predictions with the run's threshold policy), the comparison against the fold scores, and the development folds, without fitting or scoring the holdout. The final command fits on the development rows and scores the locked rows once. It never uses the locked score for decisions, and it makes no delivery model or Kaggle file. An exclusive local marker prevents repeating the locked evaluation for that archive; if interrupted after the marker is created, inspect the saved files rather than deleting the marker or rerunning blindly.

Outputs are under the run's `final_deployment/` directory: `locked_test_metrics.csv`, `final_comparison.csv`, `config_classification_final.yaml` (a verbatim copy of the archived frozen config), `manifest.json` and `final_report.md`, also written to `docs/experiments/final_classification.md`. The archived 7 December notebook (§12) shows that day's logistic-regression table; it is not rerun.

### Explanations of the final model (week 14)

`main.py` explains the classifier refit on all 5,024 development rows, the oblique random forest + calendar (`src/explain.py`, settings in `config.yaml → explain`, outputs in `results/explain_<run>/`); `classification/automated_explainability.py` also explains the five outer-fold models (diagnostic). Explanations describe what the model uses, not causes. Numbers below: run `20261212_200008_200663` (clean clone, 12 December 2026).

- **Permutation importance** (drop in F1 when one original column is shuffled in the validation rows of each temporal fold; the pipeline is refit on each fold's training rows): single columns matter little and their fold-to-fold spread is larger than their mean, because the forest finds the same information in correlated columns. Shuffled together, **the recent purchase counts cost −0.022 F1 and the recent spend −0.012**, the largest effects; the purchase-history size costs −0.003. The calendar columns are each small (weekday −0.002, month sine −0.002).
- **SHAP** (probability units, 1,000 rows, 100 background rows; additivity error 2e-15): **top 3 by mean |SHAP|: `purchase_count_365d`, `spend_90d`, `line_discount_total`.**
- The message is the same as with the earlier logistic regression: **a customer who bought often and recently is likely to buy again**; the calendar adds a smaller seasonal effect.
- **Spend model** ([notebook 08](notebooks/08_regression_modelling.ipynb) §4): exact SHAP in euros on the 443 purchases of the last fold. The largest terms are the blended business rule (mean |SHAP| €886), last-year spend (€371), the purchase month (€109) and the number of earlier purchases (€100): how much a customer spent before predicts how much they will spend.

Two purchases, in plain words (SHAP starts from the average probability, 0.57; LIME checks it with a local linear model):

- **Purchase 10001386 → 89 % chance of a repurchase (predicted yes).** 14 purchases in the last year, 6 in the last 90 days and 9 in the last 180, active in all four recent windows: each raises the probability (the year's count alone +7 points). LIME names the same three purchase counts with every seed (fidelity R² 0.40–0.42).
- **Purchase 10006326 → 28 % (predicted no).** One purchase in the last year, no spend in the last 90 days and no line discount: each lowers the probability by 3–4 points. LIME agrees on the first two drivers; its third changes with the seed (fidelity R² 0.31), so treat that local explanation as rough.

### Does `random_noise` carry information?

The brief asks whether `random_noise` is useful. Its correlations with the targets are close to zero (−0.012 with a return, 0.002 with the spend of returners, on train.csv), and inside both final models (`python noise_control.py`; [notebook 00](notebooks/00_data_exploration.ipynb) §6.7.1, same temporal folds and per-fold hyperparameters) it behaves like a column of random numbers:

| Development metric | Without | With `random_noise` | Folds better, corrected p | Pure-noise columns at least as good (of 50) |
|---|---:|---:|---|---:|
| Classification F1 (ORF + calendar, 0.5, 4 seeds) | 0.7528 | 0.7521 | 3/5, p = 0.68 | 29 (seed 42) |
| Classification ROC-AUC | 0.7881 | 0.7874 | 2/5, p = 0.64 | 29 (seed 42) |
| Spend RMSE (€, HGB + business rule) | 1,890.63 | 1,892.22 | 2/5, p = 0.66 | 36 |

It stays dropped (`data.drop_columns`).

### What the predictions mean for the business

The two scores answer different questions, so they support different decisions.

- **Who to contact for retention: a low probability of returning.** Ordering the 4,186 development out-of-fold purchase occasions (oblique random forest + calendar, seed 42) from the lowest to the highest probability, **the lowest 20 % hold 34.1 % of the occasions that were not followed by a purchase within 90 days: 1.70 times a random list of the same size** ([notebook 07](notebooks/07_classification_modelling.ipynb) §5). The explanations above say what drives a low probability: few purchases and little spend in the recent windows.
- **Whom to prioritise: the expected spend.** `predict.py` writes `expected_spend_eur` = P(return) × predicted spend if the customer returns, combining both models. Its largest drivers in the spend model are the customer's own spending level (the business-rule term and last-year spend), then the purchase month and the number of earlier purchases (SHAP in euros, [notebook 08](notebooks/08_regression_modelling.ipynb) §4).
- **Is a campaign worth it? A retrospective scenario.** Notebook 07 §5 turns the classifier into money with three assumptions: a returning customer is worth about **€1,058** (mean 90-day spend of returners × gross margin 0.576), each contact costs **€50**, and **10 %** of the contacted customers who would not have returned come back because of the contact. The last two are assumptions, not measurements.

| Contact policy (development OOF, per 1,000 purchase occasions) | Share contacted | Estimated net gain |
|---|---:|---:|
| No contacts | 0 % | €0 |
| Contact everyone | 100 % | −€2,689 |
| Recency rule: first purchase or ≥ 90 days since the previous one | 45 % | €7,307 |
| Model: contact when P(return) < 0.5 | 41 % | **€10,159** |
| Perfect foresight (upper limit) | 45 % | €24,963 |

The model policy contacts 1,711 occasions, 1,210 of them not followed by a return. Under the same cost and value it **breaks even if about 6.7 % of those 1,210 return because of the contact**; the scenario assumes 10 %. Caveats: the data cannot show that a contact causes a return (a low probability does not mean a customer responds to an incentive), so a controlled trial would be needed before budgeting a campaign; the unit is a purchase occasion, not a unique customer, so a customer with several purchases appears several times, and a contact list needs one scoring date per customer (adding `expected_spend_eur` over overlapping 90-day windows counts the same spending more than once). The campaign cut-off (0.5 here) comes from costs and value; it equals the classification threshold only by coincidence.

### Time-dependent data

Every split, fill, feature and label is checked with one question: **at the moment of the prediction, could we have known this?** ([notebook 11](notebooks/11_time_dependent_checks.ipynb)).

**Red-flag rule:** a sudden jump in score after a new feature or fix is not kept until it passes that question. For example, adding a customer's purchase count over the *whole* file (later purchases included) gains +0.022 ROC-AUC. That is more than any honest change tried, and it is a leak. Its honest version, `prior_purchase_count`, is already in the model.

| Checklist | Where |
|---|---|
| Time-ordered folds, never shuffled; 90-day gap counted in **days** | `temporal_folds`, `walk_forward_folds`, `test_set.gap_days` |
| The gap rows are history for features, not training rows | `customer_history.lookahead_days` |
| Validation blocks as long as the retraining interval when the cadence matters | `walk_forward` |
| Every learned step inside the `Pipeline`; no internal split that leaks validation labels | `build_pipeline` (target-encoder cross-fitting audited: not a time leak) |
| Fills and per-customer features look only backwards | `CustomerHistoryFiller`, `prior_*` columns |
| Past labels only once known (purchase date + 90 days before the row) | `PastLabelFeatures` (off: no gain) |
| Master data is a snapshot: each field must be knowable on the purchase date | registration year consistent; profile completeness unrelated to future activity; geography assumed stable |
| A leak can also *lower* a score (train/serve mismatch) | historical audit §7 (not in this repository) |

**Limitation:** the feature exclusions were chosen in notebook 06 with statistics over the whole development set. For classification, selection learned inside the CV reproduces their gain. For regression it does not: the fixed lists are €3.3 RMSE better than no exclusions, and in-CV selectors are not. Read that small gain as an upper bound; the locked test set has already been examined (7 December notebook 07 run) and is not an independent unbiased check; use development-only temporal validation for further decisions.

---

## Open items

- Classification and regression models are fixed (12 December 2026). Before delivery: run the official delivery path on a clean clone on macOS as well (checked on Windows), and select the Kaggle file it produces.
- Regression: histogram gradient boosting blended 50/50 with the business rule. Its gain over the rule alone is not significant (corrected p = 0.57) and the rule was better on the historical holdout RMSE; the seasonal adjustments of `conditional_spend.py` (notebook 08) remain an exploratory challenger. The error pattern (low spend over-predicted, top band under-predicted) remains open.
- `finalize_classification.py` is kept for the single historical-holdout report only; the delivered model comes from `main.py --refit-on-all-rows`.
