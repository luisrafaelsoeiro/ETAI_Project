# ETAI 2026/27 · Customer repurchase and spend

For each purchase at **Everything & Then Some, Ltd.**, we estimate whether the customer will buy again within 90 days and how much they will spend if they return. A sales team can use the probability to prioritise retention calls and the expected amount to plan account coverage.

**Team:** David Carrilho (20231693) · Diogo Padilha (20260620) · Luís Soeiro (20211536) · Maria Inês Santos (20231630)

[Run the pipeline](#quick-start) · [Results](#results) · [Notebooks](#notebooks) · [Decision guide](docs/README.md) · [Technical reference](docs/running.md)

## Results

| Question | Delivered model | Five-fold temporal validation | Overfitting check (training vs validation) | Historical holdout (latest 20%) |
|---|---|---|---|---|
| Will the customer return? | Oblique random forest with seven calendar terms, threshold 0.50 | **F1 0.7528** across four seeds. The always-return baseline scores 0.7117. | F1 0.7817 on training rows against 0.7528 on validation: **gap +0.029** (four seeds). | Not used to score the final classifier: we had already looked at this period with our first model. |
| How much will they spend if they return? | Equal weights for histogram gradient boosting (depth 2) and a purchase-history rule | **RMSE €1,886.50** among actual returners with observed spend. The rule alone scored €1,953.46 and the initial depth-3 blend €1,890.63. | RMSE €1,477.14 on training rows against €1,886.50 on validation: **gap €409**. R² 0.416 against 0.371: **gap 0.04**. Depth-3 blend: gaps €505 and 0.12. | Depth 2, scored once after the choice was fixed: RMSE €2,427.69, MAE €1,231.38, R² 0.451. Depth 3: RMSE €2,389.15, MAE €1,224.67, R² 0.469. Rule alone: RMSE €2,358.61, MAE €1,266.11, R² 0.482 (685 returns). |

**Classification.** We kept seed 42 for delivery (0.7572 F1 in validation). The forest beat logistic regression with the same calendar terms by only 0.0013, so the choice is close; we kept it because three of its four seeds beat plain logistic regression on all five folds. [Selection and seed results](docs/methods.md#model-selection)

**Spend.** The rule uses purchases in the past year × historical mean purchase value ÷ 4. We chose the blend, first with depth-3 boosting, because it won four of the five development folds on RMSE against the rule. On the [historical holdout](notebooks/08_regression_modelling.ipynb) the depth-3 blend had higher RMSE than the rule alone (€2,389.15 versus €2,358.61) and lower R² (0.469 versus 0.482), but lower MAE (€1,224.67 versus €1,266.11). The holdout is a single period. The later change to depth 2 used development folds only. We then scored depth 2 once on the holdout to report the delivered model: RMSE €2,427.69, MAE €1,231.38 and R² 0.451, slightly worse than depth 3 on this period, with the difference again in the 45 largest purchases.

**Training and validation.** [The classifier](notebooks/07_classification_modelling.ipynb#overfitting-check) lost 0.029 F1 on average across four seeds. [For regression](notebooks/08_regression_modelling.ipynb#overfitting-check), the depth-3 blend had an R² gap of 0.117. Raising the rule weight from 50% to 65% narrowed it to 0.030 mainly by lowering training R², while validation RMSE rose by €0.83. A [nested grid search](notebooks/08_regression_modelling.ipynb#nested-grid) over 729 boosting settings and rule weights was worse than the depth-3 blend in all five folds (RMSE €1,934.98). Depth 2 narrowed the gap to 0.044 and lowered RMSE by €4.13 and MAE by €5.10, so we [adopted it](notebooks/08_regression_modelling.ipynb#decision) as the simpler model. It won only two of five folds (corrected p = 0.75) and was chosen after seeing these exploratory results, so we do not claim that it forecasts better. The differences are too small to claim a business saving.

**Where forecasts are less reliable.** [Across validation periods](notebooks/08_regression_modelling.ipynb#history-errors), the blend reduced MAE from €1,117 to €935 on 77 first purchases followed by a return with observed spend. R² was still negative (−0.093). Among purchases with at least three prior purchases and usable history, MAE was €1,505 when past purchase values had a standard deviation at least as large as their mean, compared with €1,117 otherwise.

**Campaign scenario.** At €50 per contact and assuming 10% of contacted non-returners would come back, targeting purchases with a return probability below 0.50 yielded a [simulated net gain](docs/interpretation.md#campaign-decisions-and-expected-spend) of €10,159 per 1,000 purchase occasions, compared with €7,307 for the recency rule. A controlled trial would be needed to measure the actual effect.

**Kaggle.** `ATI_Group_07_Version09.csv` scored **0.80407 public F1** on 70% of the test set. We reproduced the file exactly on Windows. On macOS, 2 of the 986 predictions differed near the threshold. We selected the model and threshold (0.50) on development data.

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
- We compare average scores, consistency across folds and model complexity. Corrected paired tests help us assess uncertainty. For cleaning, we also check mathematical constraints and reconstruction of hidden values.
- Limitations: we had already looked at the historical holdout before the final choice, some feature checks used the whole development set, we tried the calendar features after seeing earlier results, and we chose depth 2 for the spend model after exploratory checks on the same folds. Small differences should be read with care.

[Full methods](docs/methods.md) · [Decision table and experiment records](docs/README.md) · [Explanations and business scenarios](docs/interpretation.md)

## Notebooks

For a short review, start with **07** and **08**. Use **00–06** to trace the decisions. Run cells from top to bottom with the project environment selected as the kernel.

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

## Dashboard for the commercial team

[Open the dashboard (ETAI_dashboard.pbix)](dashboard/ETAI_dashboard.pbix) in Power BI Desktop. It reads `data/dashboard/purchases_clean.csv` and `data/dashboard/customers_clean.csv`, both written by notebook 10. The first six pages analyse training purchases (6,469 purchases, 607 customers, July 2015 to February 2025). The Predictions page reads `data/dashboard/customer_outlook.csv`, with one row per customer's latest test purchase. Every page can be filtered by year, salesperson, commercial zone and payment type. Screenshots are in [dashboard/screenshots](dashboard/screenshots/).

| Page | What it shows | What it means for the business |
|---|---|---|
| Overview | 56.0% of purchases are followed by another within 90 days. The yearly rate moves between 48.1% (2022) and 63.3% (2017). Returning customers spend €1,921.53 on average in those 90 days. | After almost half of all purchases the customer does not come back within 90 days, so there is room for retention actions. The rate has risen each year since 2022 (2025 covers only January and February). |
| Recency & Frequency | 72.6% return when the previous purchase was at most 30 days earlier, against 28.9% after more than a year. With no purchase in the previous 90 days the rate is 37.9%; with five or more it is above 94%. | We would test a reminder after 90 days without a purchase. |
| Commercial Profile | The repeat rate varies by salesperson, from 36.7% (VLOOKUP Master 3, 30 purchases) to 62.4% (VLOOKUP Master 1); VLOOKUP Master 4 handled 1,461 purchases with a repeat rate of 39.4%. It also varies by zone (56.5% in zone 4 against 41% and 36% in zones 2 and 3). Groups with fewer than 30 purchases are hidden. | Compare follow-up practices among salespeople serving similar customers. Differences in customer mix may affect the rates. |
| Customers | 629 of the 1,143 customers have purchases on record. Customers who joined in 2015–2017 return 57–67% of the time, against 25–49% for those who joined in 2018–2022. The most active customers return after 80–100% of their purchases. | Compare cohorts at the same customer tenure before targeting newer accounts. |
| Key Drivers | The Power BI key influencers visual, run on the same data, ranks the factors and segments linked to a return. | It gives the commercial team a quick view, independent of our models, of which customer profiles return least, to compare with the SHAP explanations of the classifier. |
| Calendar | Q2 has the highest rate (58.6%) and Q1 the lowest (53.9%). December reaches 58.8% against 55.7% for the rest of the year. The last 7 days of the month differ by only one point (56.7% against 55.7%). | Return rates vary less by quarter than by time since the previous purchase. |
| Predictions | For 206 customers, we multiply the probability of returning by predicted spend if they return. The average expected spend is €809.50. | We flagged 22 customers with a return probability below 50% and conditional spend at or above the median (€594.28). The 90-day windows start on different dates, so we would update the scores before contacting customers. |

**First-time buyers.** Only 33.3% of first purchases (603) are followed by another within 90 days, and the classifier is weakest on this group (F1 0.30). We would compare a welcome offer with a control group to measure its effect on 90-day returns.

![Dashboard overview](dashboard/screenshots/01_overview.jpg)

To refresh the dashboard on another computer, point the three CSV sources to `data/dashboard/` in your copy of the repository. **Transform data → Data source settings → Change source**, then **Refresh**.

## Repository structure

```
.
├── main.py                      # entry point: evaluate, tune and save both models
├── predict.py                   # entry point: predict a CSV (batch or one purchase) without retraining
├── config.yaml                  # every setting that can change without editing code
├── requirements.txt             # pinned direct dependencies (requirements-lock.txt: full freeze)
├── src/                         # shared by both tasks: loading, cleaning, history, preprocessing,
│                                #   pipeline, evaluation, tuning, results, explanations
├── classification/              # task 1 (return within 90 days?): model, evaluation, selection studies
├── regression/                  # task 2 (spend if the customer returns): model, evaluation, challengers
├── scripts/                     # utilities, run with python -m scripts.<name>:
│                                #   finalize_classification (check a frozen run, report the holdout once),
│                                #   replay_classification (predict test.csv with a saved classifier),
│                                #   explain_classification (regenerate explanations without training)
├── experiments/                 # development-only studies, run with python -m experiments.<name>
│                                #   (e.g. conditional_spend for notebook 08, noise_control for notebook 00)
├── tests/                       # checks for the pipeline, leakage and prediction interface (docs/running.md)
├── notebooks/                   # 00–11, the reasoning behind each decision (see Notebooks)
├── docs/                        # methods, decision records and experiment results (docs/experiments/)
├── dashboard/                   # Power BI dashboard and screenshots
├── data/
│   ├── raw/                     # train.csv, test.csv, clientes.csv, sample_submission.csv
│   ├── dashboard/               # cleaned tables and customer predictions for Power BI
│   ├── examples/                # new purchases for trying predict.py
│   └── README.md                # input definitions
├── results/                     # created by main.py / predict.py: reports, predictions (not tracked)
└── models/                      # created by main.py: fitted pipelines (not tracked)
```

Shared data preparation, validation, tuning and persistence live in [src](src/). [Classification](classification/) and [regression](regression/) hold task-specific logic. [Tests](tests/) cover the pipeline and prediction interface. [Experiments](experiments/) and [supporting records](docs/README.md) preserve additional comparisons. Generated results and fitted models stay local.

## References

- Nadeau, C. & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52(3), 239–281. (Corrected resampled t-test used to compare options on the same folds.)
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70. (Adjustment when several options are compared at once.)
- Tomita, T. M. et al. (2020). Sparse projection oblique randomer forests. *Journal of Machine Learning Research*, 21(104), 1–39. (Idea behind the oblique random forest.)
- Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32. (Base of the oblique random forest used for classification.)
- Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232. (Gradient boosting used in the spend model.)
- Breunig, M. M., Kriegel, H.-P., Ng, R. T. & Sander, J. (2000). LOF: identifying density-based local outliers. *Proceedings of ACM SIGMOD*, 93–104.
- Liu, F. T., Ting, K. M. & Zhou, Z.-H. (2008). Isolation forest. *Proceedings of IEEE ICDM*, 413–422.
- Lundberg, S. M. & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, 30. (SHAP.)
- Ribeiro, M. T., Singh, S. & Guestrin, C. (2016). "Why should I trust you?": explaining the predictions of any classifier. *Proceedings of ACM SIGKDD*, 1135–1144. (LIME.)
- Akiba, T., Sano, S., Yanase, T., Ohta, T. & Koyama, M. (2019). Optuna: a next-generation hyperparameter optimization framework. *Proceedings of ACM SIGKDD*, 2623–2631.
- Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
