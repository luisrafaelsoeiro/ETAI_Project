# Evaluation and modelling evidence

[Project home](../README.md) · [Decision guide](README.md) · [Methods](methods.md) · [Commands](running.md) · [Interpretation](interpretation.md)

The tables and commands below describe several stages of the analysis. Reproduce earlier comparisons using their archived settings. Running a study with today's defaults can change both its training data preparation and scores. The [decision guide](README.md) links the evidence for each stage.

## Data

| File | Rows | Content |
|---|---|---|
| `train.csv` | 6,534 purchases (2015-07 → 2025-02) | predictors and both targets |
| `test.csv` | 986 purchases (2025-05 → 2026-10) | predictors only; Kaggle predictions |
| `clientes.csv` | 1,143 customers | customer master data (used by the regression); a snapshot extracted in 2026, after every train.csv purchase |

Each row is one purchase occasion; every predictor is known at the moment of the purchase. 184 of the 206 test customers also appear in train. Column definitions: [`data/README.md`](../data/README.md).

## Validation

- **Temporal, never random:** test.csv lies strictly after train.csv, so validation always predicts the future from the past.
- **Historical holdout:** the latest 20 % of purchases (2023-06 → 2025-02), with a 90-day gap before it (classification: 5,024 development / 1,286 test rows; regression: 2,659 / 685).
- **Cross-validation:** 5 expanding-window folds inside the development set, with the same 90-day gap.
- **Fold boundaries.** every fitted step (imputers, encoders, scalers, customer history) is refitted inside each fold. A fit's customer history reaches its last training date + 90 days: the gap rows are history (their predictors are known) but never training rows (their labels are not), so each validation block sees the history known at its start, like test.csv.
- **Retraining cadence (walk-forward):** on the same 1,034 development purchases (2021-10-01–2023-03-18), pre-window-tuned LR with a fixed pre-window threshold of 0.3683 gives pooled F1 0.7216 (monthly), 0.7250 (quarterly), 0.7247 (six-monthly), and **0.7295 (trained once)** versus always-returns F1 0.6710 (the first run, on 8 December, gave 0.7227, 0.7223, 0.7237 and 0.7311). One-off training had the highest observed F1 in both runs of this retrospective experiment, supporting one model for the Kaggle batch; this is not proof that retraining never helps. [Notebook 11](../notebooks/11_time_dependent_checks.ipynb) §1 (reproducible run, 13 December 2026); the separate test-environment evidence is historical and not in this repository. This experiment was not repeated for the final oblique random forest.
- **Decision rule (final, 13 December 2026):** on the same temporal folds, one rule for both tasks weighs together the mean of the main metric, the consistency across folds (the most recent included) and seeds, the practical size of the gain, the statistical evidence and the simplicity of the option. The Nadeau–Bengio corrected paired t-test (variance inflated because expanding folds share training rows; approximate for temporal folds) is complementary evidence, not a pass/fail cut-off: with 5 folds it can rarely reach p < 0.05, and p > 0.05 is not proof of equality. Cleaning rules also need mathematical coherence and a good reconstruction of known values. From 9 to 11 December the preprocessing decisions used a stricter rule (better mean **and** p < 0.05, `classification.selection.select_model`, kept to reproduce them); they are kept in their context ([evaluation corrections §9](../docs/evaluation_corrections.md)).

## Preprocessing

| Kind of step | Examples | Runs on |
|---|---|---|
| **Stateless rules** (nothing learned) | placeholder tokens → `NaN`, schema validation, invalid values → `NaN`, consistency rules, exact recovery from identities, structural zeros + flags | train.csv, test.csv and any new record |
| **Customer history** | gaps filled from the same customer's strictly earlier purchases; then, for the days since the previous purchase and the mean gap when both are still missing, the middle of the limits the row's own window counts imply | inside the pipeline, frozen per fit at the validation start |
| **Training-row decisions** | 65 almost-empty rows removed (6,534 → 6,469); no duplicates found | training file only |
| **Fitted steps** | row-bounded median imputation, missing indicator, target encoding, scaling | inside the pipeline, training rows only |

Key decisions:

- **Recover before imputing:** 762 values are recomputed exactly from identities (e.g. mean purchase value = total spend / purchase count) instead of being estimated.
- **Structural vs unknown:** history statistics that cannot exist (e.g. gap days on a first purchase) are set to 0 and flagged (`is_first_purchase`, `has_gap_history`).
- **Last purchase gap:** when the days since the previous purchase and the mean gap are both unknown and history can't recover them, the window counts bound the days (a window with no purchase: more than *w* days; *c* purchases in *w* days: at most *w* − *c* + 1); the middle of the limits replaces the median (about 3× closer on hidden values, [notebook 03](../notebooks/03_missing_values.ipynb) §17).
- **Impossible values:** 24 consistency rules; inflated values (e.g. a previous maximum above total spend) are set to missing and imputed within the row's own limits.
- **Outliers:** keep plausible extremes. The classifier uses signed `log1p` on skewed columns followed by MinMax scaling. The spend model uses MinMax scaling without this transform.
- **Features:** redundant sums, noise and identifiers removed; columns without signal excluded per task. Final model inputs: classification adds `active_windows` and the 7 calendar columns (purchase month, weekday, quarter, month sine and cosine, month end, holiday season); regression uses the purchase-time recipe of notebook 08 (date parts, years as customer), without customer-table geography or `active_windows`.

Full details, with counts and evidence for every rule: [preprocessing reference](../docs/preprocessing_reference.md). Rationale and evidence status of each choice: [decision register](../docs/preprocessing_decisions.md). Protocol corrections of 2026-11-15 and 2026-12-02: [evaluation corrections](../docs/evaluation_corrections.md). Controlled experiments: [recipe comparisons](../docs/recipe_comparisons.md), [preprocessing experiments](../docs/preprocessing_experiments.md).

## Model selection on 12 December

1. **Screen nine candidates.** [Fold results](experiments/model_comparison_20261212/) compare three threshold policies on the same inputs without calendar terms. At 0.50, the oblique forest scored 0.7502, the LR/SVM/Extra Trees blend 0.7468, random forest 0.7462, Extra Trees 0.7455, logistic regression (LR) 0.7429, histogram gradient boosting 0.7407, XGBoost 0.7384, SVM 0.7305 and the oblique tree 0.7158. The oblique forest averaged 0.7481 across four seeds. Its largest gains were in the first two folds.
2. **Check the features.** The [19-variant ablation](experiments/feature_ablation_20261212/README.md) used LR. Adding the calendar gained 0.008 F1 and won four folds. This finding motivated the following exploratory comparison.
3. **Compare model and calendar together.** The [seed results](experiments/model_comparison_20261212/calendar_study/by_seed.csv) put the calendar forest at 0.7524 versus 0.7511 for LR with calendar terms. Three of the four forest seeds beat plain LR in all five folds. On the last three folds, the calendar forest averaged 0.7438 against 0.7382 for plain LR. Corrected p-values against plain LR ranged from 0.16 to 0.51. The evidence supports a small, uncertain advantage.
4. **Freeze the threshold.** On the calendar forest, recent inner predictions gave 0.7438 and all inner predictions 0.7442, below 0.7524 at 0.50. We fixed the threshold at 0.50 and retained the preselected seed 42. The [13 December check](experiments/gap_bounds_20261213/README.md) reports the effect of adding gap limits afterwards.

The study entry points are `classification.model_comparison`, `classification.feature_ablation` and `classification.calendar_study` (run with `python -m`). Use the [review](review_20261212.md) and [notebook 07](../notebooks/07_classification_modelling.ipynb) for their original assumptions, options and recorded results. The historical holdout was examined on 7 December and cannot serve as a fresh model-selection sample.

## Public score recorded on 12 December

The version with threshold 0.50 predicted 700 returns among 986 rows and scored 0.80407 public F1. The exploratory 0.45 version predicted 762 returns and scored 0.78468. These submissions predate the gap limits. The public portion covers 70% of the competition test set. The team chose the threshold on development data.

## Earlier classification protocol and implementation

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

**Earlier protocol (7 December, logistic regression selected; historical).** The [archived notebook 07](../docs/experiments/07_classification_modelling_20261207.ipynb) holds the development-only protocol of that day: seven candidates (LR, SVM, oblique tree, RF, ET, oblique RF and LR+SVM+ET), identical preprocessing, nested temporal ROC-AUC tuning (20 per outer fold), and F1 thresholds selected on the latest 18 months of inner OOF predictions. It reports fold dates, always-returns F1, Brier, calibration and segment diagnostics; comparison uses an approximate corrected paired t-test and a predeclared one-SE simplicity order. The selected candidate receives 40 final trials; its deployment threshold is selected from recent outer OOF rows. The completed run selected logistic regression, with the highest mean F1 (0.7392) and the simplest model within the one-SE band (cutoff 0.7276). Corrected p-values do not establish superiority of another candidate. The earlier accuracy/F1 experiments are not in this repository. Balanced class weights are excluded because the historical marginal gain did not justify underpredicting returners; thresholds control the operating point. Campaign curves, threshold sweeps and gains use saved outer development OOF predictions. SHAP uses permutation explanations for LR, SVM and both oblique estimators on fold-local transformed features; LIME uses the selected model with fold-training backgrounds. The SVM callable retains its fitted sigmoid calibration. Explanations and business scenarios are descriptive, not causal. Sections 8–10 completed in AC2: the selected LR models reproduce their archived OOF probabilities, and LIME explains 15 profiles with variable local fidelity. The reconstructed SVM folds 3 and 5 changed no decisions; reconstructed oblique-tree fold 3 differed by up to 0.419206 probability and changed 77/837 decisions. Its SHAP values explain that refit, not the original OOF estimator. No archived comparison scores were replaced. No locked-test charts are produced. F1 is the Kaggle metric (confirmed). The 7 December selection used the one-SE rule; under the current decision rule the choice is the same, because logistic regression had the highest mean F1 (the smallest corrected p against it was 0.21). Its learned threshold was later replaced by a fixed 0.5 (see Results).

## Time-dependent data

Every split, fill, feature and label is checked with one question: **at the moment of the prediction, could we have known this?** ([notebook 11](../notebooks/11_time_dependent_checks.ipynb)).

**Red-flag rule:** a sudden jump in score after a new feature or fix is not kept until it passes that question. For example, adding a customer's purchase count over the *whole* file (later purchases included) gains +0.022 ROC-AUC. That is more than any honest change tried, and it is a leak. Its honest version, `prior_purchase_count`, is already in the model.

| Checklist | Where |
|---|---|
| Time-ordered folds, never shuffled; 90-day gap counted in **days** | `temporal_folds`, `walk_forward_folds`, `test_set.gap_days` |
| The gap rows are history for features, not training rows | `customer_history.lookahead_days` |
| Validation blocks as long as the retraining interval when the cadence matters | `walk_forward` |
| Every learned step inside the `Pipeline`; no internal split that leaks validation labels | `build_pipeline` (target-encoder cross-fitting audited: not a time leak) |
| Fills and per-customer features look only backwards | `CustomerHistoryFiller`, `prior_*` columns |
| Past labels only once known (purchase date + 90 days before the row) | `PastLabelFeatures` (off: no gain) |
| Master data is a snapshot: each field must be knowable on the purchase date | registration year supplies customer tenure in regression. Both models exclude mutable profile and geographic fields |
| A leak can also *lower* a score (train/serve mismatch) | historical audit §7 (not in this repository) |

**Limitation:** the feature exclusions were chosen in notebook 06 with statistics over the whole development set. For classification, selection learned inside the CV reproduces their gain. For regression it does not: the fixed lists are €3.3 RMSE better than no exclusions, and in-CV selectors are not. Read that small gain as an upper bound; the locked test set has already been examined (7 December notebook 07 run) and is not an independent unbiased check; use development-only temporal validation for further decisions.

## Repository layout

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
├── tests/               # pipeline checks (leakage, time order, cleaning, schema, save/load, Kaggle format, …)
├── docs/                # detailed decision records and experiment evidence
└── results/, models/    # generated by main.py (git-ignored)
```

Shared logic is implemented once in `src/`; each task package holds only what differs (training rows, models, metrics). Several notebooks use archived settings to reproduce earlier experiments.

## Notebook provenance

The [project guide](../README.md#notebooks) links the current notebooks. Older reviews record decisions at the time of each experiment.

| Notebook | Content |
|---|---|
| `00_data_exploration` | dataset overview, data quality, targets, customer behaviour (incl. weekend analysis) and conclusions; start here ([review notes](../docs/mines_notebook_review.md)) |
| `01_data_cleaning` | diagnosis, schema validation, identity and consistency rules, duplicates, locked test set, temporal folds |
| `02_customer_table` | cleaning and joining `clientes.csv` |
| `03_missing_values` | missingness diagnostics, exact recoveries, customer-history fill, imputer comparison |
| `04_outlier_detection` | data errors vs valid extremes; transformations and row removal tested in temporal CV |
| `05_pipeline_and_models` | preprocessing recipe, encoder × scaler comparison, first model comparison |
| `06_feature_engineering_selection` | redundancy, relevance, permutation importance, engineered features, feature selection |
| `07_classification_modelling` | the final classifier (oblique RF + calendar, threshold 0.5): how it was chosen (saved comparison, re-runnable by code), its final fit, OOF calibration, segments, threshold sweep, campaign and gains, SHAP/LIME. The 7 December protocol (logistic regression) is archived, with its outputs, in [`docs/experiments/07_classification_modelling_20261207.ipynb`](../docs/experiments/07_classification_modelling_20261207.ipynb) |
| `08_regression_modelling` | conditional spend: model comparison, business-rule blend, tuning, residuals and spend drivers ([review](../docs/regression_notebook_review.md)) |
| `09_missing_values_and_deployment` | imputers as a setting (median … missForest, categorical helpers, multiple imputation), hidden-value test, saving the model and `predict.py` |
| `10_dashboard_export` | cleaned purchases and customers for the dashboard |
| `11_time_dependent_checks` | F1 walk-forward, threshold stability, historical logistic regression results; the earlier audit is outside this repository |
