# ETAI 2026/27 · Customer repurchase and spend

For each purchase at **Everything & Then Some, Ltd.**, we estimate whether the customer will buy again within 90 days and how much they will spend if they return. A sales team can use the probability to prioritise retention calls and the expected amount to plan account coverage.

**Team:** David Carrilho (20231693) · Diogo Padilha (20260620) · Luís Soeiro (20211536) · Maria Inês Santos (20231630)

[Run the pipeline](#quick-start) · [Results](#results) · [Notebooks](#notebooks) · [Decision guide](docs/README.md) · [Technical reference](docs/running.md)

## Results

| Question | Delivered model | Five-fold temporal validation |
|---|---|---|
| Will the customer return? | Oblique random forest with seven calendar terms, threshold 0.50 | **F1 0.7528** across four seeds. The always-return baseline scores 0.7117. |
| How much will they spend if they return? | Equal weights for histogram gradient boosting and a purchase-history rule | **RMSE €1,890.63** among actual returners with observed spend. The rule alone scored €1,953.46 in the selection study. |

**Classification.** We fixed seed 42 for delivery. It scored 0.7572 F1 in validation. The forest led logistic regression with calendar terms by 0.0013 before the gap rule changed. The evidence for that difference is weak. [Selection and seed results](docs/methods.md#model-selection-on-12-december)

**Spend.** The rule uses purchases in the past year × historical mean purchase value ÷ 4. The blend won four development folds on RMSE. On the [historical holdout](notebooks/08_regression_modelling.ipynb), the rule had lower RMSE (€2,358.61 versus €2,389.15) and the blend had lower MAE (€1,224.67 versus €1,266.11).

**Kaggle.** The 12 December submission scored **0.80407 public F1**. It predates the [gap limits](docs/experiments/gap_bounds_20261213/README.md) added on 13 December. That score belongs to the earlier file. The public leaderboard covers 70% of the test set. We selected the model and threshold on development data.

## Quick start

Run from the repository root with Python 3.12. The four input files are under [data/raw](data/raw/). Keep the original file names and column names. The commands below use the supplied [settings](config.yaml).

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### macOS or Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Python 3.12 is the tested version (`main.py` warns on another one). `requirements.txt` pins the direct dependencies to the tested versions. For an exact rebuild of the tested environment, every transitive package included, install `requirements-lock.txt` instead (a freeze made on Windows).

### Train both models and predict the test batch

```bash
python main.py --refit-on-all-rows
python predict.py data/raw/test.csv results/purchase_predictions.csv --submissions-dir results/replayed
```

The first command evaluates on development folds, fixes the settings and refits on all eligible labelled purchases. It writes fitted pipelines and library versions to `models/`. The second loads these pipelines without retraining. Allow extra time for the nested search and the 1,000-row SHAP analysis. A full Windows run with notebooks running in parallel took about two hours.

| Output | Contents |
|---|---|
| `results/purchase_predictions.csv` | All input rows in order, with probability, decision, conditional spend and expected spend |
| `results/replayed/classification.csv` | Kaggle columns `ID` and `repeat_purchase_90d`, checked against the sample submission |
| `results/replayed/regression.csv` | `ID`, `repeat_purchase_90d` and `spend_next_90d` for predicted returners only |

### Predict one purchase

Use a CSV with the test schema and exactly one row. The first command makes a reproducible example from the supplied data.

```bash
python -c "import pandas as pd; pd.read_csv('data/raw/test.csv', nrows=1).to_csv('results/one_purchase.csv', index=False)"
python predict.py results/one_purchase.csv results/one_prediction.csv --single
```

`repeat_probability` gives the chance of returning. The decision is `repeat_purchase_90d`. A probability of 0.60 and a conditional `spend_next_90d` of €500 imply **€300 expected spend** (`expected_spend_eur`), allowing for zero spend if the customer does not return.

[Additional commands, tests and model files](docs/running.md) · [Input definitions](data/README.md)

## Validation

- Five expanding temporal folds leave 90 days between training and validation. Imputers and encoders learn inside each fold. Customer history stays fixed across each prediction batch.
- We tune classification hyperparameters on inner ROC-AUC and compare decisions on outer F1. For spend, RMSE gives larger errors more weight. MAE and R² complement it.
- We weigh mean performance, consistency, practical gain, uncertainty and complexity. The corrected paired test supports the decision. For cleaning, we also check mathematical constraints and reconstruction of hidden values.
- The historical holdout has already been examined. Some feature screens used the full development sample and the calendar comparison followed earlier results. Read small improvements with caution.

[Full methods](docs/methods.md) · [Decision table and experiment records](docs/README.md) · [Explanations and business scenarios](docs/interpretation.md)

## Notebooks

For a short review, start with **07** and **08**. Use **00–06** to trace the decisions. Earlier experiments retain their own configurations and metrics. Run cells from top to bottom with the project environment selected as the kernel.

| Notebook | Question |
|---|---|
| [00 · Exploration](notebooks/00_data_exploration.ipynb) | Which data problems, time patterns and noise checks affected the models? |
| [01 · Cleaning](notebooks/01_data_cleaning.ipynb) | Which identities and limits support a correction? |
| [02 · Customer table](notebooks/02_customer_table.ipynb) | Which fields were available at purchase time? |
| [03 · Missing values](notebooks/03_missing_values.ipynb) | When can we recover a value and when must we estimate it? |
| [04 · Outliers](notebooks/04_outlier_detection.ipynb) | Which extremes are valid purchases? |
| [05 · Preprocessing](notebooks/05_pipeline_and_models.ipynb) | How do encoding, scaling and transformations interact? |
| [06 · Features](notebooks/06_feature_engineering_selection.ipynb) | Which candidates survived the comparisons for each task? |
| [07 · Classification](notebooks/07_classification_modelling.ipynb) | How did we compare nine candidates, explain predictions and generate the Kaggle file? |
| [08 · Regression](notebooks/08_regression_modelling.ipynb) | When does the blend improve on the rule and where does it fail? |
| [09 · Deployment](notebooks/09_missing_values_and_deployment.ipynb) | How do the saved models handle incomplete or unfamiliar purchases? |
| [10 · Dashboard](notebooks/10_dashboard_export.ipynb) | Which cleaned files feed Power BI? |
| [11 · Retraining](notebooks/11_time_dependent_checks.ipynb) | What did the historical logistic regression study find? |

## Repository structure

Shared data preparation, validation, tuning and persistence live in [src](src/). [Classification](classification/) and [regression](regression/) hold task-specific logic. [Tests](tests/) cover the pipeline and prediction interface. [Experiments](experiments/) and [supporting records](docs/README.md) preserve additional comparisons. Generated results and fitted models stay local.

## Delivery checklist

1. Reproduce the two quick-start commands in a clean environment on each platform. The macOS run is still pending.
2. Compare IDs and predictions in `results/replayed/classification.csv` with `results/predictions/submission.csv` and notebook 07, section 7.
3. Select one matching competition entry. Keep the historical holdout report separate from the delivery files.
