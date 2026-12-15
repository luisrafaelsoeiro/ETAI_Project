# Seasonal adjustment for conditional spend

Run `python -m experiments.conditional_spend` from the repository root with the project requirements. Tested on Windows with Python 3.11.2, scikit-learn 1.7.2, pandas 3.1.2, NumPy 2.4.6 and SciPy 1.17.1. OMP_NUM_THREADS was 2, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS were 1. No deployment configuration changes are needed.

## Question and design

Can a model predict spend among actual returners more accurately than the annual-frequency rule and the existing 50/50 blend? We used the 2,659 development purchases and five expanding folds with a 90-day gap, scoring 2,215 held-forward purchases. Each fold refits the configured pipeline and compares its predictions and the rule with the archived values. The historical holdout was not scored. All reported metrics are means of the five fold metrics.

The study is exploratory. We looked at development errors by frequency and calendar month before designing the adjustments. We first tried low-frequency corrections, a conditional Poisson forecast and two residual models. We then studied annual seasonality and pooled ticket estimates, followed by four combinations with the existing blend. Only nested_gate selects a frequency cutoff inside each training set, using three expanding splits. The other designs have fixed settings. The 14 alternatives share the same validation periods, so selecting the best observed RMSE introduces optimism.

## Results in euros

| Forecast | RMSE | MAE | R² | RMSE wins vs rule | RMSE wins vs blend |
|---|---:|---:|---:|---:|---:|
| Original rule | 1953.46 | 1278.25 | 0.319 | — | 1 |
| Existing blend | 1890.67 | 1211.21 | 0.367 | 4 | — |
| replace_season_pool | 1863.47 | 1207.44 | 0.384 | 4 | 5 |
| average_season_pool | 1866.27 | 1217.38 | 0.379 | 5 | 3 |

The best observed variant averages the original rule with one quarter of recorded annual spend, falling back to the rule when annual spend is missing. A ridge regression fitted on training errors adds a yearly sine and cosine adjustment scaled by (1 + rule / 2000) / 2. The scale of EUR 2,000 is a heuristic. The seasonal forecast is clipped at zero. The final adjustment adds half the difference between this forecast and the rule to the existing clipped blend, with a final floor of zero. The alternative average_season_pool simply averages the seasonal forecast and existing blend.

The best variant lost to the rule by EUR 93.51 RMSE in fold 4. Corrected two-sided paired p-values were 0.391 versus the rule and 0.142 versus the blend. The five overlapping training windows make the correction approximate. Holm adjustment covers the 14 new comparisons separately for each reference. No result established a gain at 5%, even before Holm adjustment. These tests do not account for earlier project experiments or adaptive design.

Removing one customer at a time from scoring while holding forecasts fixed retained an advantage over the blend in all 234 cases (EUR 10.15 to 30.56 lower mean RMSE). This checks sensitivity to individual customers. It does not evaluate unseen customers or future periods.

Keep this as a challenger. The development evidence alone does not justify replacing the deployed configuration under a significance-based rule. See summary.csv for all alternatives, folds.csv for fold metrics, oof.csv for forecasts and sensitivity.csv for customer exclusions.
