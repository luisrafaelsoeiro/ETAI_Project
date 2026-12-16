# How to interpret the predictions

[Project home](../README.md) · [Decision guide](README.md) · [Methods](methods.md) · [Commands](running.md) · [Interpretation](interpretation.md)

Start with [classification](../notebooks/07_classification_modelling.ipynb) for return probabilities and campaign targeting, then [regression](../notebooks/08_regression_modelling.ipynb) for spend errors and individual examples. The classifier explanations below were computed before we added the gap limits. The campaign figures depend on assumptions about how customers respond.

## Campaign decisions and expected spend

The two scores answer different questions, so they support different decisions.

- **Who to contact for retention: a low probability of returning.** Ordering the 4,186 development out-of-fold purchase occasions (oblique random forest + calendar, seed 42) from the lowest to the highest probability, **the lowest 20 % hold 34.1 % of the occasions that were not followed by a purchase within 90 days: 1.70 times a random list of the same size** ([notebook 07](../notebooks/07_classification_modelling.ipynb) §5). The explanations above say what drives a low probability: few purchases and little spend in the recent windows.
- **Whom to prioritise: the expected spend.** `predict.py` writes `expected_spend_eur` = P(return) × predicted spend if the customer returns, combining both models. Its largest drivers in the spend model are the customer's own spending level (the business-rule term and last-year spend), then the number of earlier purchases and the purchase month (SHAP in euros, [notebook 08](../notebooks/08_regression_modelling.ipynb) §4).
- **Is a campaign worth it? A retrospective scenario.** Notebook 07 §5 turns the classifier into money with three assumptions: a returning customer is worth about **€1,058** (mean 90-day spend of returners × gross margin 0.576), each contact costs **€50**, and **10 %** of the contacted customers who would not have returned come back because of the contact. The last two are assumptions, not measurements.

| Contact policy (development OOF, per 1,000 purchase occasions) | Share contacted | Estimated net gain |
|---|---:|---:|
| No contacts | 0 % | €0 |
| Contact everyone | 100 % | −€2,689 |
| Recency rule: first purchase or ≥ 90 days since the previous one | 45 % | €7,307 |
| Model: contact when P(return) < 0.5 | 41 % | **€10,159** |
| Perfect foresight (upper limit) | 45 % | €24,963 |

The model policy contacts 1,711 occasions, 1,210 of them not followed by a return. Under the same cost and value it **breaks even if about 6.7 % of those 1,210 return because of the contact**; the scenario assumes 10 %. Caveats: the data cannot show that a contact causes a return (a low probability does not mean a customer responds to an incentive), so a controlled trial would be needed before budgeting a campaign; the unit is a purchase occasion, not a unique customer, so a customer with several purchases appears several times, and a contact list needs one scoring date per customer (adding `expected_spend_eur` over overlapping 90-day windows counts the same spending more than once). The campaign cut-off (0.5 here) comes from costs and value; it equals the classification threshold only by coincidence.

## Explanations of the final classifier

`main.py` explains the classifier refit on all 5,024 development rows, the oblique random forest + calendar (`src/explain.py`, settings in `config.yaml → explain`, outputs in `results/explain_<run>/`); `classification/automated_explainability.py` also explains the five outer-fold models (diagnostic). Explanations describe what the model uses, not causes. Numbers below: run `20261212_200008_200663`.

- **Permutation importance** (drop in F1 when one original column is shuffled in the validation rows of each temporal fold; the pipeline is refit on each fold's training rows): single columns matter little and their fold-to-fold spread is larger than their mean, because the forest finds the same information in correlated columns. Shuffled together, **the recent purchase counts cost −0.022 F1 and the recent spend −0.012**, the largest effects; the purchase-history size costs −0.003. The calendar columns are each small (weekday −0.002, month sine −0.002).
- **SHAP** (probability units, 1,000 rows, 100 background rows; additivity error 2e-15): **top 3 by mean |SHAP|: `purchase_count_365d`, `spend_90d`, `line_discount_total`.**
- The message is the same as with the earlier logistic regression: **a customer who bought often and recently is likely to buy again**; the calendar adds a smaller seasonal effect.
- **Spend model** ([notebook 08](../notebooks/08_regression_modelling.ipynb) §4): exact SHAP in euros for the delivered depth-2 blend on the 443 purchases of the last fold. The largest terms are the blended business rule (mean |SHAP| €886), last-year spend (€368), the number of earlier purchases (€113) and the purchase month (€96): how much a customer spent before predicts how much they will spend.

Two purchases, in plain words (SHAP starts from the average probability, 0.57; LIME checks it with a local linear model):

- **Purchase 10001386 → 89 % chance of a repurchase (predicted yes).** 14 purchases in the last year, 6 in the last 90 days and 9 in the last 180, active in all four recent windows: each raises the probability (the year's count alone +7 points). LIME names the same three purchase counts with every seed (fidelity R² 0.40–0.42).
- **Purchase 10006326 → 28 % (predicted no).** One purchase in the last year, no spend in the last 90 days and no line discount: each lowers the probability by 3–4 points. LIME agrees on the first two drivers; its third changes with the seed (fidelity R² 0.31), so treat that local explanation as rough.

## Does `random_noise` carry information?

The brief asks whether `random_noise` is useful. Its correlations with the targets are close to zero (−0.012 with a return, 0.002 with the spend of returners, on train.csv), and inside both final models (`python -m experiments.noise_control`; [notebook 00](../notebooks/00_data_exploration.ipynb) §6.7.1, same temporal folds and per-fold hyperparameters) it behaves like a column of random numbers:

| Development metric | Without | With `random_noise` | Folds better, corrected p | Pure-noise columns at least as good (of 50) |
|---|---:|---:|---|---:|
| Classification F1 (ORF + calendar, 0.5, 4 seeds) | 0.7528 | 0.7521 | 3/5, p = 0.68 | 29 (seed 42) |
| Classification ROC-AUC | 0.7881 | 0.7874 | 2/5, p = 0.64 | 29 (seed 42) |
| Spend RMSE (€, HGB depth 2 + business rule, delivered) | 1,886.50 | 1,889.24 | 1/5, p = 0.47 | 28 |
| Spend RMSE (€, HGB depth 3 + business rule, earlier) | 1,890.63 | 1,892.22 | 2/5, p = 0.66 | 36 |

It stays dropped (`data.drop_columns`).
