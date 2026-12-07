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
| Classification | Logistic regression (tuned: `C = 0.0135`, balanced class weights) | accuracy **0.712**, ROC-AUC 0.778 (nested CV) | accuracy **0.705**, ROC-AUC 0.782 | recency rule 0.668; majority class 0.553 |
| Regression | Random forest (target in euros) | RMSE **1937** ± 161 | — | dummy RMSE 2472 |

The table is historical, not a selection under the current F1 protocol. The older tuned settings come from notebook 07. After the time-dependent corrections of 2026-12-02 (gap rows used as customer history, development rows kept in date order) the configured pipelines score CV accuracy **0.711** (ROC-AUC 0.775) and RMSE **€1935**. The table above predates those corrections and awaits a rerun ([details](docs/evaluation_corrections.md#time-dependent-data-corrections--2026-12-02)).

**Integration update (2026-12-04):** `active_windows` is now in both task recipes, following the feature ablations in notebook 06 §§13–14. All earlier modelling additions are retained. The saved performance numbers predate this feature integration; rerun development CV before interpreting them as current scores. Historical ablations use the archived configuration in `docs/experiments/pre_adoption_config.yaml`.

All scores come from 5 expanding-window temporal folds on the development set (see [Validation](#validation)). The locked test set has been scored by notebook 07 and is therefore no longer unseen; it must not be used for further tuning.

---

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate                  # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

```bash
python main.py                          # both tasks
python main.py --task classification    # or: --task regression
python tests/test_pipeline.py           # automated pipeline checks
python tests/test_classification_config.py  # config, oblique models, calibration and export
python tests/test_nested_selection.py       # nested threshold and leakage checks
```

For each task, `main.py` loads and validates the data, cleans it, sets the locked test set aside, cross-validates the configured pipeline against a dummy baseline, optionally tunes it (Optuna + nested CV), refits it, saves it, and writes the test.csv predictions.

| Output (git-ignored) | Content |
|---|---|
| `results/runs.csv` | scoreboard: one row per run and task |
| `results/<task>_<model>_<run>.txt` | full run report (per-fold scores, tuning, out-of-fold diagnostics) |
| `results/predictions/classification.csv` | Kaggle submission (`ID`, `repeat_purchase_90d`), checked against `sample_submission.csv` |
| `results/predictions/regression.csv` | test.csv spend predictions (`ID`, `spend_next_90d`) |
| `models/<task>_pipeline.joblib` | fitted pipeline, usable with `src/pipeline.py` → `load_pipeline()` / `predict_new_records()` |

### Configuration

Every rule and modelling choice lives in [`config.yaml`](config.yaml), with comments pointing to the notebook section that justifies it.

| To… | Edit |
|---|---|
| change the model | `<task>.model.type` and `params` (dummy, logistic_regression / ridge, knn, svm, decision_tree, random_forest, extra_trees, gradient_boosting, hist_gradient_boosting, xgboost; classification also supports oblique_tree, oblique_random_forest, blend_lr_et, blend_lr_svm_et) |
| enable tuning | `<task>.tuning.enabled: true` (search spaces in `<task>.tuning.search_spaces`) |
| change the metrics | `<task>.metrics`, `<task>.selection_metric` |
| change the recipe | `<task>.preprocessing` or the shared `preprocessing` section (encoder, scaler, imputation, `exclude_features`, `selection`) |
| final evaluation | `test_set.evaluate: true`, then `refit_on_all_rows: true` to refit on development + locked test (embargoed rows excluded) |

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
as evidence, not as the final configuration. Block B selects fold-specific thresholds on recent inner OOF predictions and a separate deployment threshold on recent outer OOF predictions. The root threshold 0.5 is provisional; the frozen run configuration contains the actual chosen value.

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
├── config.yaml          # every rule and choice, in pipeline order
├── data/                # raw files (never modified), dashboard export; data dictionary in data/README.md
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
| `01_data_cleaning` | diagnosis, schema validation, identity and consistency rules, duplicates, locked test set, temporal folds |
| `02_customer_table` | cleaning and joining `clientes.csv` |
| `03_missing_values` | missingness diagnostics, exact recoveries, customer-history fill, imputer comparison |
| `04_outlier_detection` | data errors vs valid extremes; transformations and row removal tested in temporal CV |
| `05_pipeline_and_models` | preprocessing recipe, encoder × scaler comparison, first model comparison |
| `06_feature_engineering_selection` | redundancy, relevance, permutation importance, engineered features, feature selection |
| `07_classification_modelling` | nested F1 comparison, thresholds, calibration, segments and ablations (explainability pending Block C) |
| `07_dashboard_export` | cleaned purchases and customers for the dashboard |
| `11_time_dependent_checks` | "could we have known this at prediction time?": walk-forward retraining cadence, customer-history policy, hidden shuffles, past-label and calendar features, feature lists learned in CV, customer-table snapshot audit, what each leak was worth |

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
- **Retraining cadence (walk-forward):** the last 18 development months predicted with monthly, quarterly, half-yearly and one-off retraining give the same accuracy (0.719–0.723), so one model for the 18 months of test.csv is not penalised ([notebook 11](notebooks/11_time_dependent_checks.ipynb) §1).
- **Comparisons are descriptive:** options are compared fold by fold (mean difference, spread, folds won). The folds overlap, so these are not significance tests; `consistent_gain` (better on every fold) is used as a conservative screening rule.

### Preprocessing

| Kind of step | Examples | Runs on |
|---|---|---|
| **Stateless rules** (nothing learned) | placeholder tokens → `NaN`, schema validation, invalid values → `NaN`, consistency rules, exact recovery from identities, structural zeros + flags | train.csv, test.csv and any new record |
| **Customer history** | gaps filled from the same customer's strictly earlier purchases | inside the pipeline, frozen per fit at the validation start |
| **Training-row decisions** | 65 almost-empty rows removed (6,534 → 6,469); no duplicates found | training file only |
| **Fitted steps** | row-bounded median imputation, missing indicator, target encoding, scaling | inside the pipeline, training rows only |

Key decisions:

- **Recover before imputing:** 762 values are recomputed exactly from identities (e.g. mean purchase value = total spend / purchase count) instead of being estimated.
- **Structural vs unknown:** history statistics that cannot exist (e.g. gap days on a first purchase) are set to 0 and flagged (`is_first_purchase`, `has_gap_history`).
- **Impossible values:** 24 consistency rules; inflated values (e.g. a previous maximum above total spend) are set to missing and imputed within the row's own limits.
- **Outliers:** plausible extremes are kept; no statistical deletion, capping or log transform gave a consistent gain.
- **Features:** redundant sums, noise and identifiers removed; columns without signal excluded per task. Final model inputs: **30 columns** for classification, **39** for regression (adds date parts and customer-table geography), including `active_windows` in both tasks.

Full details, with counts and evidence for every rule: [preprocessing reference](docs/preprocessing_reference.md). Rationale and evidence status of each choice: [decision register](docs/preprocessing_decisions.md). Protocol corrections of 2026-11-15 and 2026-12-02: [evaluation corrections](docs/evaluation_corrections.md). Controlled experiments: [recipe comparisons](docs/recipe_comparisons.md), [preprocessing experiments](docs/preprocessing_experiments.md).

### Classification modelling

[Notebook 07](notebooks/07_classification_modelling.ipynb) is the current development-only protocol: seven candidates (LR, SVM, oblique tree, RF, ET, oblique RF and LR+SVM+ET), identical preprocessing, nested temporal ROC-AUC tuning (20 per outer fold), and F1 thresholds selected on the latest 18 months of inner OOF predictions. It reports fold dates, always-returns F1, Brier, calibration and segment diagnostics; comparison uses an approximate corrected paired t-test and a predeclared one-SE simplicity order. The selected candidate receives 40 final trials; its deployment threshold is selected from recent outer OOF rows. No final scores are claimed until the notebook is rerun. The historical accuracy/F1 experiments are archived in [historical notebook](docs/experiments/07_classification_modelling_historical.ipynb); do not rerun its holdout analyses. Balanced class weights are excluded because the historical marginal gain did not justify underpredicting returners; thresholds control the operating point. Campaign, SHAP and LIME will use fold-local development predictions in Block C. F1 is the project selection metric; the official Kaggle metric must be confirmed separately.

Run `python main.py --task classification` for one configured candidate. It saves fold-specific decisions and `frozen_config.yaml` in the run folder. The latter fixes the exact model parameters and threshold; keep both holdout flags false during experimentation. The CLI refuses locked-test evaluation while tuning or threshold optimization is enabled. `untuned` in the CLI scoreboard is the original configured-threshold baseline, not a threshold-matched estimate of the tuning gain. Once decisions are final, use `python main.py --task classification --config path/to/frozen_config.yaml` with the holdout flags deliberately enabled in that file. Do not compare the frozen model's retrospective CV against nested scores. The locked test was examined historically and is not an untouched independent check. `predict.py` uses the saved model and matching frozen config (no retraining).

### Time-dependent data

Every split, fill, feature and label is checked with one question: **at the moment of the prediction, could we have known this?** ([notebook 11](notebooks/11_time_dependent_checks.ipynb), after the course notebook *13 · Time-dependent data*).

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
| A leak can also *lower* a score (train/serve mismatch) | nb11 §7 |

**Limitation:** the feature exclusions were chosen in notebook 06 with statistics over the whole development set. For classification, selection learned inside the CV reproduces their gain. For regression it does not: the fixed lists are €3.3 RMSE better than no exclusions, and in-CV selectors are not. Read that small gain as an upper bound; the locked test set has already been examined in notebook 07 and is not an independent unbiased check; use development-only temporal validation for further decisions.

---

## Open items

- Put the final classification model and threshold into `config.yaml` (currently the untuned logistic regression).
- Finalise the regression model (tuning has not beaten the untuned random forest).
- Agree on notebook numbering and merge the branches into `main` (see [`TODO.md`](TODO.md)).
- Final run: `test_set.evaluate: true`, `refit_on_all_rows: true`, then generate and submit the Kaggle file.
