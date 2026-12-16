# Evaluation and modelling evidence

[Project home](../README.md) · [Decision guide](README.md) · [Methods](methods.md) · [Commands](running.md) · [Interpretation](interpretation.md)

This page explains how we evaluated the models and why we made each choice. The [decision guide](README.md) links the evidence for each step.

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
- **Retraining cadence (walk-forward):** on the same 1,034 development purchases, logistic regression trained once scored F1 **0.7295**, against 0.7216 (monthly), 0.7250 (quarterly) and 0.7247 (six-monthly); always predicting a return gives 0.6710. Training once was best, so we fit one model for the Kaggle batch. This does not prove that retraining never helps, and we did not repeat it for the final forest ([notebook 11](../notebooks/11_time_dependent_checks.ipynb)).
- **Decision rule:** on the same temporal folds, we weigh the mean of the main metric, the consistency across folds and seeds, the size of the gain, the statistical evidence and simplicity. The Nadeau–Bengio corrected paired t-test (it accounts for folds sharing training rows) supports the decision but is not a cut-off: with 5 folds it rarely reaches p < 0.05, and p > 0.05 does not mean the options are equal. For cleaning rules we also check that the values respect the column definitions. At first the preprocessing choices used a stricter rule (better mean **and** p < 0.05); none of them changes under the final rule ([how our evaluation changed](evaluation_corrections.md)).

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
- **Impossible values:** 25 consistency rules; inflated values (e.g. a previous maximum above total spend) are set to missing and imputed within the row's own limits.
- **Outliers:** keep plausible extremes. The classifier uses signed `log1p` on skewed columns followed by MinMax scaling. The spend model uses MinMax scaling without this transform.
- **Features:** redundant sums, noise and identifiers removed; columns without signal excluded per task. Final model inputs: classification adds `active_windows` and the 7 calendar columns (purchase month, weekday, quarter, month sine and cosine, month end, holiday season); regression uses the purchase-time recipe of notebook 08 (date parts, years as customer), without customer-table geography or `active_windows`.

The details of each step are in notebooks [01](../notebooks/01_data_cleaning.ipynb), [03](../notebooks/03_missing_values.ipynb), [04](../notebooks/04_outlier_detection.ipynb), [05](../notebooks/05_pipeline_and_models.ipynb) and [06](../notebooks/06_feature_engineering_selection.ipynb). [How our evaluation changed](evaluation_corrections.md) lists the evaluation problems we found and fixed.

## Model selection

1. **Screen nine candidates.** [Fold results](experiments/model_comparison_20261212/) compare three threshold policies on the same inputs without calendar terms. At 0.50, the oblique forest scored 0.7502, the LR/SVM/Extra Trees blend 0.7468, random forest 0.7462, Extra Trees 0.7455, logistic regression (LR) 0.7429, histogram gradient boosting 0.7407, XGBoost 0.7384, SVM 0.7305 and the oblique tree 0.7158. The oblique forest averaged 0.7481 across four seeds. Its largest gains were in the first two folds.
2. **Check the features.** The [19-variant ablation](experiments/feature_ablation_20261212/README.md) used LR. Adding the calendar gained 0.008 F1 and won four folds. This finding motivated the following exploratory comparison.
3. **Compare model and calendar together.** The [seed results](experiments/model_comparison_20261212/calendar_study/by_seed.csv) put the calendar forest at 0.7524 versus 0.7511 for LR with calendar terms. Three of the four forest seeds beat plain LR in all five folds. On the last three folds, the calendar forest averaged 0.7438 against 0.7382 for plain LR. Corrected p-values against plain LR ranged from 0.16 to 0.51. The evidence supports a small, uncertain advantage.
4. **Freeze the threshold.** On the calendar forest, recent inner predictions gave 0.7438 and all inner predictions 0.7442, below 0.7524 at 0.50. We fixed the threshold at 0.50 and retained the preselected seed 42. Adding the [gap limits](experiments/gap_bounds_20261213/README.md) afterwards moved the mean to 0.7528.

The study entry points are `classification.model_comparison`, `classification.feature_ablation` and `classification.calendar_study` (run with `python -m`). [Notebook 07](../notebooks/07_classification_modelling.ipynb) describes these studies and the options for repeating them. We had already looked at the historical holdout with the first model, so we did not use it to choose models.

## Spend model selection

1. **Initial choice.** On the five development folds, the business rule beat every standalone model on RMSE (€1,953.46). A 50/50 average of squared-error boosting (depth 3) and the rule reached €1,890.67 and won four folds ([challengers](experiments/regression_20261209/challenger_summary.csv)). These December studies ran before the gap limits; the same depth-3 blend gives €1,890.63 with the current pipeline.
2. **Rule weight.** The archived nested Optuna check chose 0.65 in all five folds, but its ten trials drew only the weights 0, 0.2, 0.65 and 1, so 0.5 was never compared. An exhaustive check of all seven weights on the current pipeline favoured 0.5 in four of the five outer training sets.
3. **Regularisation.** The blend's R² gap (0.117) led us to test a rule weight of 0.65 (gap 0.030, RMSE €1,891.46) and depth 2 (gap 0.044, RMSE €1,886.50, MAE €1,206.05, two of five folds, corrected p = 0.75).
4. **Nested grid search.** 729 combinations of depth, iterations, leaf size, learning rate, L2 and rule weight, selected by inner RMSE with three inner splits (2 valid in the first fold) and a 90-day gap. The selection scored €1,934.98 and lost all five folds to the depth-3 blend ([records](experiments/nested_grid/README.md)).
5. **Final choice: depth 2.** Against depth 3, depth 2 had slightly better mean RMSE, MAE and validation R², a smaller R² gap in every fold and, inside the nested search, a lower inner RMSE in all five outer folds. It won only two of the five outer folds, most of its mean gain came from the first fold, which has the fewest training rows, and the corrected p-value was 0.75. We chose it for simplicity and the smaller gap, not as a better forecaster.

Steps 3 to 5 were motivated by results on the same folds, so they are exploratory and the advantage of depth 2 is likely optimistic. Depth 2 does not meet the stricter rule we had stated for these checks (better on average with corrected p < 0.05); we chose it under the general decision rule above. The historical holdout was not used to choose among these options. After the choice we scored depth 2 once on it, committed in advance to keep it: RMSE €2,427.69 against €2,389.15 for depth 3 and €2,358.61 for the rule ([notebook 08](../notebooks/08_regression_modelling.ipynb#decision)).

## Public Kaggle score

The version with threshold 0.50 predicted 700 returns among 986 rows and scored 0.80407 public F1. The exploratory 0.45 version predicted 762 returns and scored 0.78468. The gap limits we added later change none of the 986 test purchases, so the current pipeline still produces the 0.50 file. The public portion covers 70% of the competition test set. The team chose the threshold on development data.

## Oblique models and tuning

We build `oblique_tree` as `SparseRandomProjection → DecisionTreeClassifier`, and `oblique_random_forest` as a `BaggingClassifier` over independently seeded copies of that pipeline. Both come after the shared preprocessing, so the projections are fitted inside each training fold. This follows the construction from class, not the node-wise SPORF algorithm of [Tomita et al. (2020), *Sparse Projection Oblique Randomer Forests*, JMLR 21(104), 1–39](https://www.jmlr.org/papers/v21/18-664.html).

Tuning uses the same 5 expanding-window folds and 90-day gap, with 20 Optuna trials per outer fold and 40 final trials. Optuna maximises ROC-AUC, and the models are compared on F1. We tried balanced class weights but removed them: the gain was small and the model predicted too few returners. `results/runs.csv` keeps every run; the printed scoreboard shows the rows with `protocol=projection_v2_nested_f1`.

**First version.** Our first comparison had seven candidates (LR, SVM, oblique tree, RF, ET, oblique RF and an LR+SVM+ET blend) with the same preprocessing, nested temporal tuning and a threshold learned from recent predictions. Logistic regression had the highest mean F1 (0.7392), so it was our first choice. The calendar comparison above later replaced it with the oblique forest, and the learned threshold with a fixed 0.5. The [first notebook](https://github.com/luisrafaelsoeiro/ETAI_Project/blob/2c3685aa7bfa85ab4250c6079df4e942454ce2a4/docs/experiments/07_classification_modelling_20261207.ipynb) is in the Git history.

## Time-dependent data

Every split, fill, feature and label is checked with one question: **at the moment of the prediction, could we have known this?** ([notebook 11](../notebooks/11_time_dependent_checks.ipynb)).

**Red-flag rule:** a sudden jump in score after a new feature or fix is not kept until it passes that question. For example, adding a customer's purchase count over the *whole* file (later purchases included) gains +0.022 ROC-AUC. That is more than any genuine change tried, and it is a leak. Its leak-free version, `prior_purchase_count`, is already in the model.

| Checklist | Where |
|---|---|
| Time-ordered folds, never shuffled; 90-day gap counted in **days** | `temporal_folds`, `walk_forward_folds`, `test_set.gap_days` |
| The gap rows are history for features, not training rows | `customer_history.lookahead_days` |
| Validation blocks as long as the retraining interval when the cadence matters | `walk_forward` |
| Every learned step inside the `Pipeline`; no internal split that leaks validation labels | `build_pipeline` (target-encoder cross-fitting audited: not a time leak) |
| Fills and per-customer features look only backwards | `CustomerHistoryFiller`, `prior_*` columns |
| Past labels only once known (purchase date + 90 days before the row) | `PastLabelFeatures` (off: no gain) |
| Master data is a snapshot: each field must be knowable on the purchase date | registration year supplies customer tenure in regression. Both models exclude mutable profile and geographic fields |
| A leak can also *lower* a score (train/serve mismatch) | an earlier check (not in this repository) |

**Limitation:** the feature exclusions were chosen in notebook 06 with statistics over the whole development set. For classification, selection learned inside the CV reproduces their gain. For regression it does not: the fixed lists are €3.3 RMSE better than no exclusions, and in-CV selectors are not. Read that small gain as an upper bound; we had already looked at the historical holdout with the first model, so it is not an independent check.

## Repository layout

```text
ETAI_Project/
├── main.py              # entry point: python main.py [--task classification|regression]
├── predict.py           # predicts a CSV of new purchases with the saved models (no training)
├── config.yaml          # every rule and choice, in pipeline order
├── data/                # raw files (never modified), dashboard export, examples/new_purchases.csv for predict.py;
│                        #   data dictionary in data/README.md
├── notebooks/           # evidence for every decision, in workflow order (see below)
├── src/                 # shared code: data loading, cleaning, customer table, customer history,
│                        #   preprocessing recipe, pipeline, evaluation, tuning, results
├── classification/      # task-specific: training rows, model registry, metrics and reports
├── regression/          # task-specific: training rows, model registry, metrics and reports
├── scripts/             # utilities: finalize, replay and explain an archived classification run
├── experiments/         # development-only studies (python -m experiments.<name>)
├── tests/               # pipeline checks (leakage, time order, cleaning, schema, save/load, Kaggle format, …)
├── docs/                # detailed decision records and experiment evidence
└── results/, models/    # generated by main.py (git-ignored)
```

Shared logic is implemented once in `src/`; each task package holds only what differs (training rows, models, metrics).

## Notebooks

The [project guide](../README.md#notebooks) links the notebooks.

| Notebook | Content |
|---|---|
| `00_data_exploration` | dataset overview, data quality, targets, customer behaviour (incl. weekend analysis) and conclusions; [start here](../notebooks/00_data_exploration.ipynb) |
| `01_data_cleaning` | diagnosis, schema validation, identity and consistency rules, duplicates, locked test set, temporal folds |
| `02_customer_table` | cleaning and joining `clientes.csv` |
| `03_missing_values` | missingness diagnostics, exact recoveries, customer-history fill, imputer comparison |
| `04_outlier_detection` | data errors vs valid extremes; transformations and row removal tested in temporal CV |
| `05_pipeline_and_models` | preprocessing recipe, encoder × scaler comparison, first model comparison |
| `06_feature_engineering_selection` | redundancy, relevance, permutation importance, engineered features, feature selection |
| `07_classification_modelling` | the final classifier (oblique RF + calendar, threshold 0.5): how it was chosen (saved comparison), its final fit, OOF calibration, segments, threshold sweep, campaign and gains, SHAP/LIME. See [model selection](#model-selection) for the calendar comparison. |
| `08_regression_modelling` | conditional spend: model comparison, business-rule blend, tuning, residuals and spend drivers |
| `09_missing_values_and_deployment` | imputers as a setting (median … missForest, categorical helpers, multiple imputation), hidden-value test, saving the model and `predict.py` |
| `10_dashboard_export` | cleaned purchases and customers for the dashboard |
| `11_time_dependent_checks` | F1 walk-forward, threshold stability, logistic regression results |
