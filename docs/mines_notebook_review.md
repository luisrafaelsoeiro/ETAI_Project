# Mines notebook review — 2026-11-17

Branch: `data-exploration`, based on `93c3975154b98656b51bae21113154f584240d89`.

## Exploration

Filled the 19 conclusion placeholders with short interpretations and next steps. Re-read the surrounding text and corrected unsupported missingness mechanisms, past-versus-future target interpretations, ABC share denominators, and claims of out-of-time RFM validation. Calendar, geographical and campaign interpretations now distinguish observed associations from predictive or causal evidence.

The notebook preserves both original targets. Conditional spend remains unknown for non-returners and for 229 labelled returners with no observed amount. A retrospective coverage diagnostic describes the dated subset without changing labels or adding future-derived predictors. Predictor correlation screens exclude targets, IDs and dates. Missing recency is no longer automatically labelled a first purchase.

All **91 code cells** executed successfully from a clean kernel after the final changes. End-of-notebook assertions check unchanged targets, retained rows and predictor-screen exclusions. Diagnostic plots were inspected. This is exploratory analysis, not a new model-selection experiment.

## Reproducing exploration

Run [notebook 00](../notebooks/00_data_exploration.ipynb) with a clean kernel from either the repository root or `notebooks/`.

Relocation validation (2026-11-18): all 91 exploration code cells executed successfully with `notebooks/` as the working directory; setup/data loading also passed from the repository root. Only the data-loading cell source changed; analytical code and conclusions were preserved. Final integrity assertions passed.

The [regression notebook review and evidence](https://github.com/luisrafaelsoeiro/ETAI_Project/blob/regression-modelling/docs/regression_notebook_review.md) are maintained in the `regression-modelling` branch.
