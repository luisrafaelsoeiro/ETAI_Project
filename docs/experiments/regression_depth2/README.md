# Final spend model: errors and SHAP

Produced by `python -m regression.explain --output docs/experiments/regression_depth2 --score-holdout` with the delivered configuration (50/50 blend of histogram gradient boosting with depth 2 and the business rule). The errors and SHAP values use development rows only; the historical holdout was scored once, after depth 2 had been chosen, only to report it. Shown in [notebook 08](../../../notebooks/08_regression_modelling.ipynb), section 4.

| File | Content |
|---|---|
| `errors_by_spend_band.csv`, `errors_by_year.csv` | RMSE, MAE and bias of the blend and the rule on the out-of-fold predictions of the five development folds (2,215 purchases) |
| `shap_global.csv`, `shap_global.png` | Mean absolute SHAP contribution in euros on the 443 purchases of the last fold, explained by the model fitted on the 2,096 earlier training purchases |
| `shap_local.csv`, `shap_cases.csv` | Contributions for three purchases of that fold: the typical error, the largest error and a first purchase |
| `development_explanations.json` | Model settings, pooled out-of-fold metrics of the blend and the rule, SHAP scope, method and additivity check |
| `historical_holdout.json` | The one-time holdout report of depth 2 (685 returns): metrics of the blend and the rule, and errors above and below the development 95th percentile |

The values are exact: TreeSHAP for the boosting part, halved, plus one term for half the rule minus its average. The terms add up to each prediction within €10⁻¹¹.

The [December records](../regression_20261209/) hold the same tables for the depth-3 blend before the gap limits, and its one-time holdout report (`historical_holdout.json`).
