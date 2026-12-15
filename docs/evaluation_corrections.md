# How our evaluation changed

While building the project we found some problems in the way we were evaluating, and fixed them. This page lists them in the order we found them, with what we changed and why.

## 1. Transform after imputing

At first, notebook 04 applied `log1p` or clipping to the raw data before the imputer. The row rules (for example purchase count × mean value) then mixed logged and original units. Now every numeric pipeline imputes first, then transforms, then scales (`RowBoundedImputer → optional numeric_transform → scale`), all fitted on the training fold only.

## 2. Customer history inside each fold

At first we filled gaps from the customer's history before splitting the data, so an earlier validation purchase could fill a later one. Now `CustomerHistoryFiller` is the first step of the pipeline. It only uses predictors (never targets) of the same customer, from purchases dated strictly before the row and available at the fold's training cutoff. Saved models keep this history, so `predict.py` needs no extra file.

## 3. Comparing folds

Our first rule (a difference larger than 2 × the standard error) treated the folds as independent, but expanding folds share training rows. We dropped it and reported the mean advantage, the folds won and the range instead.

## 4. Time checks

For every step we asked: at the moment of the prediction, could we have known this? ([notebook 11](../notebooks/11_time_dependent_checks.ipynb))

- The target encoder shuffles its internal folds, but only to encode training rows, so it does not leak. A blocked version was worse (−0.006 accuracy, €52 higher RMSE), so we kept `target`.
- The 90-day gap before each validation block is used as history (its predictors are known) but not for training (its labels are not). The effect on the scores was at most 0.0005 accuracy and €0.51 RMSE.
- Past-label features did not help the logistic regression we had then (−0.005 accuracy), so they stayed off. The calendar features did not help it either; later they did help the oblique forest ([notebook 07](../notebooks/07_classification_modelling.ipynb)).

## 5. One decision rule

By then different notebooks used different rules. We first moved to one strict rule: adopt an option only if it is better on average **and** the Nadeau–Bengio corrected t-test gives p < 0.05 (the correction accounts for folds that share training rows). With five folds this test rarely reaches 0.05, so for the final choices we weigh the mean, the consistency across folds and seeds, the size of the gain, the p-value and simplicity. For cleaning rules we also check that the values respect the column definitions. None of the earlier decisions changes under the final rule. `classification.selection.select_model` implements the strict rule.

## 6. F1 instead of accuracy

Kaggle scores F1 on the repurchase class, so classification comparisons moved from accuracy to F1 (notebooks 05–07).

## 7. Decision threshold

Notebook 07 first learned a threshold from the last 18 months of out-of-fold predictions (0.3677). Learning the threshold inside each fold gave no gain over a fixed 0.5 (mean F1 0.7401 at 0.5 against 0.7395, p = 0.96), and the best threshold in hindsight moved between periods (0.37–0.55). So we fixed it at 0.5 ([threshold policies](experiments/threshold_policies/README.md)).

## 8. Explanations and final run

`main.py` explains the saved model (permutation importance per fold, SHAP and LIME; notebook 07, section 6) and saves each run in the format that `scripts/finalize_classification.py` reads, so the final submission can be regenerated from code.
