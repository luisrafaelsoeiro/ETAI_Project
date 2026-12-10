"""
Evaluation shared by both tasks, on the development set only (the locked test set never
enters any function here):

  - temporal cross-validation folds (expanding window, with a gap);
  - cross-validated scoring of a full Pipeline on several metrics, with out-of-fold
    predictions for the reports;
  - the encoder x scaler comparison and other preprocessing comparisons on the same folds;
  - the paired comparison of two options, fold by fold, and the project's decision rule on
    it (`corrected_ttest`: Nadeau-Bengio corrected resampled t-test).

Metrics are passed in as `scoring`: {name: sklearn scoring string}, chosen per task in
config.yaml (`<task>.metrics`) from the task's `evaluate.SCORING`. Scores are reported
"natural side up": errors such as RMSE come out positive.
"""
import itertools
import warnings

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import cross_validate

from src.pipeline import build_pipeline


def select_scoring(available: dict, metrics: list) -> dict:
    """{name: sklearn scoring string} for the metrics listed in config.yaml, checked
    against the ones a task supports (`<task>.evaluate.SCORING`)."""
    unknown = [m for m in metrics if m not in available]
    if unknown:
        raise ValueError(f"Unknown metrics {unknown}. Options: {list(available)}")
    return {m: available[m] for m in metrics}


def greater_is_better(scoring: str) -> bool:
    """sklearn error scorers are negated ("neg_..."): lower is better for the metric itself."""
    return not scoring.startswith("neg_")


def temporal_folds(dates: pd.Series, n_splits: int, gap_days: int = 0):
    """
    Expanding-window folds: the development rows are ordered by date and cut into
    `n_splits + 1` consecutive blocks; fold k trains on blocks 0..k and validates on block
    k + 1 -- always predicting the future from the past, like test.csv.

    `gap_days` drops training rows from the last days before each validation block: their
    90-day labels are measured inside the validation period, so keeping them would let the
    label of a training row "see" the period being scored. A fold left without training rows
    is skipped.

    Returns a list of (train_positions, validation_positions), usable as `cv=` in sklearn.
    """
    order = np.argsort(dates.to_numpy(), kind="stable")
    blocks = np.array_split(order, n_splits + 1)
    values = dates.to_numpy()
    folds = []
    for k in range(1, n_splits + 1):
        validation = blocks[k]
        start = values[validation].min()
        train = np.concatenate(blocks[:k])
        train = train[values[train] < start - np.timedelta64(gap_days, "D")]
        if len(train):
            folds.append((np.sort(train), np.sort(validation)))
    return folds


def cross_validate_with_oof(pipeline, X, y, folds, scoring: dict, predict=None):
    """
    Fits a fresh copy of `pipeline` (preprocessing included) on each fold's training rows and
    scores it on that fold's validation rows, on every metric in `scoring`.

    Returns (fold_scores, oof):
      - fold_scores: one row per fold, `train_<metric>` and `validation_<metric>` columns
        (errors reported positive);
      - oof: out-of-fold predictions (`predict(model, X)`, e.g. a probability) for every
        validated row, from the fold model that did not train on it. Temporal folds never
        validate the first block, so those rows stay NaN. None when `predict` is None.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        result = cross_validate(pipeline, X, y, cv=folds, scoring=scoring, return_train_score=True,
                                return_estimator=predict is not None)
    rows = {}
    for metric, scorer in scoring.items():
        sign = 1 if greater_is_better(scorer) else -1
        rows[f"train_{metric}"] = sign * result[f"train_{metric}"]
        rows[f"validation_{metric}"] = sign * result[f"test_{metric}"]
    fold_scores = pd.DataFrame(rows).rename_axis("fold")

    if predict is None:
        return fold_scores, None
    oof = pd.Series(np.nan, index=X.index, dtype=float)
    for model, (_, validation) in zip(result["estimator"], folds):
        oof.iloc[validation] = predict(model, X.iloc[validation])
    return fold_scores, oof


def cross_validate_pipeline(pipeline, X, y, folds, scoring: dict) -> pd.DataFrame:
    """`cross_validate_with_oof` without the out-of-fold predictions: one row per fold."""
    return cross_validate_with_oof(pipeline, X, y, folds, scoring)[0]


def summarize(fold_scores: pd.DataFrame) -> pd.Series:
    """Mean and std over folds of every column."""
    return pd.concat([fold_scores.mean().add_suffix("_mean"), fold_scores.std(ddof=1).add_suffix("_std")])


def cv_report(fold_scores: pd.DataFrame, metrics: list, selection_metric: str, title: str,
              higher_is_better: bool = True) -> str:
    """Per-fold validation table, mean and std of every metric, and the overfitting gap of the
    selection metric (how much better the training score is than the validation score), as text."""
    validation = fold_scores[[f"validation_{m}" for m in metrics]].rename(columns=lambda c: c.replace("validation_", ""))
    gap = fold_scores[f"train_{selection_metric}"] - fold_scores[f"validation_{selection_metric}"]
    gap = gap if higher_is_better else -gap
    return "\n".join([
        f"{title} ({len(fold_scores)} temporal folds, selection metric: {selection_metric})",
        "",
        validation.to_string(float_format=lambda v: f"{v:.4f}"),
        "",
        validation.agg(["mean", "std"]).T.to_string(float_format=lambda v: f"{v:.4f}"),
        "",
        f"{selection_metric}: train mean = {fold_scores[f'train_{selection_metric}'].mean():.4f}, "
        f"overfitting gap (train better than validation by) = {gap.mean():+.4f}",
    ])


def compare_encoders_scalers(preprocessing_config, model_factory, X, y, folds, scoring: dict, metric: str,
                             encoders, scalers, transforms=None) -> tuple:
    """
    Scores every encoder x scaler pair on the SAME folds. Returns
    (ranking table, {(encoder, scaler): per-fold validation scores}) -- the per-fold scores
    make a paired comparison possible. With `transforms` (`numeric_transform` values such as
    "none" / "log1p"), every encoder x scaler x transform triple is scored instead, keyed
    (encoder, scaler, transform), and the table gains a `transform` column.
    """
    if transforms is None:
        variants = {(encoder, scaler): {**preprocessing_config, "encoder": encoder, "scaler": scaler}
                    for encoder, scaler in itertools.product(encoders, scalers)}
    else:
        variants = {(encoder, scaler, transform): {**preprocessing_config, "encoder": encoder, "scaler": scaler,
                                                   "numeric_transform": transform}
                    for encoder, scaler, transform in itertools.product(encoders, scalers, transforms)}
    table, per_fold = compare_preprocessing_variants(variants, model_factory, X, y, folds, scoring, metric)
    keys = table.pop("variant")
    for position, name in enumerate(["encoder", "scaler", "transform"][:len(keys.iloc[0])]):
        table.insert(position, name, [key[position] for key in keys])
    return table, per_fold


def compare_preprocessing_variants(variants: dict, model_factory, X, y, folds, scoring: dict, metric: str) -> tuple:
    """
    Scores several preprocessing configurations (name -> preprocessing config) with the same
    model on the SAME folds. Returns (table, {name: per-fold validation scores}) for paired
    comparisons -- used for ablations (with vs without a feature group) and imputers.
    """
    per_fold, rows = {}, []
    for name, config in variants.items():
        scores = cross_validate_pipeline(build_pipeline(config, model_factory()), X, y, folds, scoring)
        per_fold[name] = scores[f"validation_{metric}"].to_numpy()
        rows.append({"variant": name, f"mean_{metric}": per_fold[name].mean(), f"std_{metric}": per_fold[name].std(ddof=1)})
    ascending = not greater_is_better(scoring[metric])
    table = pd.DataFrame(rows).sort_values(f"mean_{metric}", ascending=ascending).reset_index(drop=True)
    return table, per_fold


def paired_comparison(scores_a, scores_b, higher_is_better: bool = True) -> dict:
    """
    Descriptive paired differences, positive when A is better. Overlapping temporal
    training windows are dependent: no standard error, confidence interval or significance
    claim is inferred. `consistent_gain` means strictly better on EVERY available fold
    (at least two); it is a conservative selection heuristic, not a statistical test.
    Practical relevance and complexity still require judgement.
    """
    a, b = np.asarray(scores_a, dtype=float), np.asarray(scores_b, dtype=float)
    if a.ndim != 1 or a.shape != b.shape or len(a) == 0:
        raise ValueError("Paired scores must be non-empty, one-dimensional and equally sized.")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Paired scores must be finite; inspect failed folds before comparing.")
    diffs = a - b
    if not higher_is_better:
        diffs = -diffs                      # positive = A is better, for every metric
    wins = int((diffs > 0).sum())
    return {"mean_advantage": float(diffs.mean()),
            "std_difference": float(diffs.std(ddof=1)) if len(diffs) > 1 else np.nan,
            "min_advantage": float(diffs.min()), "max_advantage": float(diffs.max()),
            "folds_a_better": wins, "folds_tied": int((diffs == 0).sum()), "n_folds": len(diffs),
            "consistent_gain": bool(len(diffs) >= 2 and wins == len(diffs))}


def corrected_ttest(scores_a, scores_b, folds, higher_is_better: bool = True, alpha: float = 0.05) -> dict:
    """
    The project's decision rule for two options scored on the same folds: the corrected
    resampled t-test of Nadeau & Bengio (2003). The folds share training rows, so a plain
    paired t-test is over-confident; the variance of the fold differences is inflated by
    1/k + n_validation/n_train (mean ratio over the `folds`, which are the
    (train_positions, validation_positions) pairs the scores came from).

    Returns `paired_comparison`'s summary (positive = A better, for every metric) plus
    `t_statistic`, `p_value` (two-sided) and `adopt`: True only for a real gain -- A better on
    average AND p < `alpha`. Otherwise the simpler / current option stays. A p-value above
    `alpha` is not proof that the options are equal. Undefined p (identical non-zero gains on
    every fold, or fewer than two folds) gives `adopt` False.
    """
    summary = paired_comparison(scores_a, scores_b, higher_is_better)
    folds = list(folds)
    if len(folds) != summary["n_folds"]:
        raise ValueError(f"{summary['n_folds']} paired scores but {len(folds)} folds.")
    k = summary["n_folds"]
    ratio = np.mean([len(validation) / len(train) for train, validation in folds])
    variance = summary["std_difference"] ** 2 if k > 1 else np.nan
    if k < 2:
        t_statistic, p_value = np.nan, np.nan
    elif variance <= 1e-24:
        t_statistic, p_value = (0.0, 1.0) if np.isclose(summary["mean_advantage"], 0) else (np.nan, np.nan)
    else:
        t_statistic = summary["mean_advantage"] / np.sqrt((1 / k + ratio) * variance)
        p_value = float(2 * student_t.sf(abs(t_statistic), k - 1))
    adopt = bool(summary["mean_advantage"] > 0 and np.isfinite(p_value) and p_value < alpha)
    return {**summary, "t_statistic": float(t_statistic), "p_value": float(p_value), "alpha": alpha, "adopt": adopt}
