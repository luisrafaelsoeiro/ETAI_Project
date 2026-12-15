# Does a learned decision threshold raise F1?

F1 on the repurchase class (`repeat_purchase_90d = 1`) is the Kaggle metric. A threshold below 0.5 can raise F1 when the positive class is the majority, so notebook 07 learned one: the threshold with the best F1 on the most recent 18 months of out-of-fold predictions (0.3677 in the 7 December run). This experiment checks whether learning it helps on data the threshold has not seen.

**Command** (development set only; the locked test is never read):

```bash
python -m classification.threshold_experiment
```

**Design** (`classification.selection.compare_threshold_policies`): the 5 expanding-window temporal folds with the 90-day gap. In each outer fold, logistic regression is tuned once (20 Optuna trials on ROC-AUC, 3 inner temporal folds), the inner out-of-fold probabilities are computed once, and each policy takes its threshold from those inner rows only. Every policy then decides on the same outer validation probabilities, so the only difference is the threshold. `hindsight` is the best threshold on the validation block itself: an upper bound, not a usable policy. The recipe and model are the ones in [`settings.yaml`](settings.yaml) (the classification branch on 2026-12-09).

| Policy | Mean F1 | Pooled F1 | Mean threshold | Mean accuracy | Gain vs fixed 0.5 | Folds better / worse | Corrected p |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed 0.5 | **0.7401** | **0.7411** | 0.500 | **0.705** | — | — | — |
| Recent 18 months of OOF rows | 0.7395 | 0.7398 | 0.446 | 0.675 | −0.0006 | 2 / 3 | 0.96 |
| All OOF rows | 0.7389 | 0.7392 | 0.456 | 0.678 | −0.0012 | 3 / 2 | 0.89 |
| Hindsight (upper bound) | 0.7566 | 0.7564 | 0.460 | 0.705 | +0.0165 | 5 / 0 | 0.06 |

Always predicting a repurchase scores F1 0.7117 on the same folds. Per-fold rows: [`per_fold.csv`](per_fold.csv); summary: [`summary.csv`](summary.csv).

**Reading.**

- Neither learned policy beats the fixed 0.5. Both are within noise of it (p ≥ 0.89, wins split between folds), and both lower accuracy by about 3 points because they predict "repurchase" more often (recall up, precision down).
- The best threshold in hindsight moves from fold to fold: 0.50, 0.55, 0.46, 0.41 and 0.37. The repurchase rate moves too (0.59, 0.54, 0.58, 0.55, 0.51 by validation block), and the F1-best threshold follows the base rate. A threshold learned on earlier periods does not anticipate the next one, so its theoretical gain (+0.017 in hindsight) is not reachable from past data.
- Under the decision rule of that date (an option is adopted only with a real gain: a higher mean **and** a Nadeau–Bengio corrected p < 0.05), the simpler fixed 0.5 stays. The final rule (13 December; mean, consistency, gain size, corrected test as evidence, simplicity) gives the same answer: the learned thresholds are lower on average, not only not significant. `config.yaml` sets `classification.threshold_policy: {mode: fixed}` with `threshold: 0.5`.

**When to rerun.** After any change to the recipe or the model, because the conclusion is for this pipeline. The candidate policies are listed in `config.yaml → classification.threshold_policy_candidates`.
