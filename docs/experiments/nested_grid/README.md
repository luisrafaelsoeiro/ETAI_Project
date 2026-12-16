# Nested temporal grid search for the spend blend

Run from the repository root with the project requirements (Python 3.12, scikit-learn 1.7.2). The main search takes a few minutes on a laptop:

    python -m experiments.nested_grid
    python -m experiments.nested_grid --learning-rates 0.03 0.05 --output docs/experiments/nested_grid/preliminary_486
    python -m experiments.nested_grid_compare

Development rows only (2,659 returns with observed spend). The historical holdout and test.csv were not scored. The search itself changed no delivery setting. The later change of the delivered blend to depth 2 is explained in [notebook 08](../../../notebooks/08_regression_modelling.ipynb#decision); the script keeps the depth-3 blend as its reference (`INITIAL_MAX_DEPTH`), so it reproduces these records with the current configuration.

## Question and design

After the training–validation gaps in [notebook 08](../../../notebooks/08_regression_modelling.ipynb#overfitting-check), we asked whether stronger regularisation, chosen inside each training set, would generalise better than the depth-3 blend delivered at the time. Earlier tuning checks had searched the rule weight and four boosting settings separately, with ten Optuna trials each.

- **Grid.** `max_depth` 1, 2, 3; `max_iter` 150, 300, 450; `min_samples_leaf` 20, 40, 80; `learning_rate` 0.03, 0.04, 0.05; `l2_regularization` 1, 5, 10; rule weight 0.35, 0.5, 0.65. That gives 729 combinations per outer fold, including the blend delivered at the time (depth 3, 300 iterations, leaf 40, learning rate 0.04, L2 1, weight 0.5) and the same blend with depth 2.
- **Folds.** The five expanding outer folds with a 90-day gap. Each outer training set is cut into three expanding inner splits with the same gap. In outer fold 1 the first inner split has no training rows left after the gap, so the valid inner splits are 2, 3, 3, 3 and 3. All candidates in an outer fold use the same splits.
- **Fitting.** Preprocessing is fitted on the training rows of each split. Boosting is fitted once per split and setting, and the three weights are applied to its predictions before clipping at zero, as `SpendPipeline.predict` does. Every split checks this shortcut against the full pipeline.
- **Selection.** Lowest mean inner RMSE. Candidates within €0.005 of the best go to the simplest: smaller depth, fewer iterations, larger leaves, more L2, smaller learning rate, then larger rule weight. This order was fixed before the run. The gap is not a criterion.
- **Outer evaluation.** The selected configuration, the depth-3 blend, the depth-2 blend and the rule alone are refitted with the full pipeline on each outer training set and scored on its validation block.

The study is exploratory: the gaps that motivated it were measured on the same outer folds.

## Results

| Outer fold | Depth | Iterations | Leaf | Learning rate | L2 | Rule weight | Inner RMSE |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 150 | 40 | 0.03 | 10 | 0.35 | 1,469.57 |
| 2 | 1 | 150 | 20 | 0.04 | 1 | 0.35 | 1,769.47 |
| 3 | 1 | 300 | 20 | 0.04 | 5 | 0.35 | 1,728.42 |
| 4 | 2 | 450 | 40 | 0.05 | 5 | 0.35 | 1,906.72 |
| 5 | 2 | 450 | 80 | 0.05 | 1 | 0.50 | 1,891.59 |

| Outer validation (mean of 5 folds) | RMSE | MAE | R² train | R² validation | R² gap | Folds with lower RMSE than depth 3 |
|---|---:|---:|---:|---:|---:|---:|
| Nested grid search | 1,934.98 | 1,237.21 | 0.388 | 0.340 | 0.048 | 0 |
| Blend with depth 3 (initial) | 1,890.63 | 1,211.15 | 0.485 | 0.367 | 0.117 | — |
| Blend with depth 2 (now delivered) | 1,886.50 | 1,206.05 | 0.416 | 0.371 | 0.044 | 2 |
| Rule alone | 1,953.46 | 1,278.25 | 0.125 | 0.319 | −0.194 | 1 |

Inside the folds, the winners beat the depth-3 blend by €14 to €77 of inner RMSE, and the runner-up is always less than €1 behind the winner. Outside, the selection is worse than the depth-3 blend in all five folds (corrected p = 0.24) and worse than depth 2 in all five (p = 0.18). Depth 2 against depth 3: −€4.13 RMSE, two of five folds, p = 0.75. Inside the folds, depth 2 had the lower inner RMSE in all five outer folds (by €1.11 to €5.28).

## Preliminary run

`preliminary_486/` holds the first run, without learning rate 0.04 (486 combinations, so the depth-3 blend was not in the grid). The 2,430 candidates shared by the two runs have identical inner scores. Adding 0.04 changed the winner only in folds 2 and 3, by less than €0.20 of inner RMSE. The outer mean moved from €1,933.57 to €1,934.98. The `compare_*.csv` files hold the before-and-after tables.

## Files

`inner_grid_scores.csv` (every candidate, outer fold and inner split), `inner_reference_scores.csv`, `selected_per_fold.csv` (choice, ties, runner-up margin, distance and rank of the two fixed models), `outer_fold_scores.csv`, `outer_summary.csv`, `paired_comparisons.csv`, `run_info.json` and `run.log`.
