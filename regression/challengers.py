"""Try to beat the spend rule: new spend features, boosting losses and a log target.

Run from the root with python -m regression.challengers. Every candidate is scored on the
same five temporal development folds as notebook 08; the historical holdout is not used.
The rule is the one in regression/checks.py: purchases in the last year times the
customer's average purchase, divided by four.
"""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from regression.evaluate import predict_for_report, regression_metrics
from regression.experiment import settings_sha256
from regression.model import build_model
from src.evaluate import temporal_folds, walk_forward_predictions
from src.pipeline import build_pipeline, prepare_task_data

# Purchase-time features built from columns of the same row (see config.yaml,
# diagnostics.derived_features). None of them reads a target.
SPEND_FEATURES = {
    # the business rule itself, so a model can start from it and correct it
    "rule_spend_90d": "purchase_count_365d * prior_mean_purchase_value / 4",
    # last-year spend as a quarter: the same idea with the observed amount
    "spend_365d_quarter": "spend_365d / 4",
    # 90-day vs 365-day trend: >1 means the last quarter was busier than the yearly average
    "trend_90_vs_365": "4 * spend_90d / spend_365d",
    # recent average purchase vs the customer's lifetime average (value trend)
    "value_trend": "(spend_365d / purchase_count_365d) / prior_mean_purchase_value",
}
# current purchase vs the customer's mean already exists as ticket_vs_usual
NEW_NUMERIC = [*SPEND_FEATURES, "ticket_vs_usual"]

BOOSTING = {"max_iter": 300, "learning_rate": 0.04, "max_depth": 3, "min_samples_leaf": 40,
            "l2_regularization": 1.0, "random_state": 42}
XGB = {"n_estimators": 400, "learning_rate": 0.03, "max_depth": 3, "min_child_weight": 10,
       "subsample": 0.8, "colsample_bytree": 0.8, "n_jobs": -1, "random_state": 42}
FOREST = {"n_estimators": 300, "min_samples_leaf": 5, "n_jobs": -1, "random_state": 42}


def with_features(config, *, spend=False, past_spend=False):
    """A copy of the configuration with the new spend features and/or the customer's
    past spend (mean of their own earlier, already closed 90-day windows)."""
    cfg = deepcopy(config)
    cfg["diagnostics"]["derived_features"] = {**cfg["diagnostics"].get("derived_features", {}),
                                              **SPEND_FEATURES}
    prep = cfg["regression"]["preprocessing"]
    if spend:
        prep["extra_numeric_features"] = [*prep["extra_numeric_features"],
                                          *[f for f in NEW_NUMERIC if f not in prep["extra_numeric_features"]]]
    cfg["regression"]["past_labels"] = {"use": bool(past_spend), "horizon_days": 90}
    return cfg


CANDIDATES = {
    # label: (feature set, model config)
    "random_forest": ("base", {"type": "random_forest", "params": FOREST}),
    "random_forest_new": ("spend", {"type": "random_forest", "params": FOREST}),
    "hgb_squared": ("base", {"type": "hist_gradient_boosting", "params": BOOSTING}),
    "hgb_squared_new": ("spend", {"type": "hist_gradient_boosting", "params": BOOSTING}),
    "hgb_poisson_new": ("spend", {"type": "hist_gradient_boosting", "params": {**BOOSTING, "loss": "poisson"}}),
    "hgb_gamma_new": ("spend", {"type": "hist_gradient_boosting", "params": {**BOOSTING, "loss": "gamma"}}),
    "xgb_tweedie_new": ("spend", {"type": "xgboost", "params": {**XGB, "objective": "reg:tweedie",
                                                                 "tweedie_variance_power": 1.5}}),
    "xgb_squared_new": ("spend", {"type": "xgboost", "params": {**XGB, "objective": "reg:squarederror"}}),
    "hgb_log_smearing_new": ("spend", {"type": "hist_gradient_boosting", "params": BOOSTING,
                                       "target_transform": "log1p_smearing"}),
    "hgb_log_plain_new": ("spend", {"type": "hist_gradient_boosting", "params": BOOSTING,
                                    "target_transform": "log1p"}),
    "hgb_poisson_new_past": ("spend_past", {"type": "hist_gradient_boosting",
                                            "params": {**BOOSTING, "loss": "poisson"}}),
    "hgb_squared_new_past": ("spend_past", {"type": "hist_gradient_boosting", "params": BOOSTING}),
}
# Forecast combination: the same models averaged 50/50 with the rule inside the pipeline
HALF = {"weight": 0.5}
BLENDS = {
    "blend_random_forest": ("base", {"type": "random_forest", "params": FOREST, "rule_blend": HALF}),
    "blend_hgb_squared": ("base", {"type": "hist_gradient_boosting", "params": BOOSTING, "rule_blend": HALF}),
    "blend_hgb_squared_new": ("spend", {"type": "hist_gradient_boosting", "params": BOOSTING, "rule_blend": HALF}),
    "blend_hgb_squared_new_past": ("spend_past", {"type": "hist_gradient_boosting", "params": BOOSTING,
                                                  "rule_blend": HALF}),
    "blend_xgb_squared_new": ("spend", {"type": "xgboost", "params": {**XGB, "objective": "reg:squarederror"},
                                        "rule_blend": HALF}),
    "blend_hgb_poisson_new": ("spend", {"type": "hist_gradient_boosting", "params": {**BOOSTING, "loss": "poisson"},
                                        "rule_blend": HALF}),
    "blend_hgb_log_smearing_new": ("spend", {"type": "hist_gradient_boosting", "params": BOOSTING,
                                             "target_transform": "log1p_smearing", "rule_blend": HALF}),
}
CANDIDATES.update(BLENDS)


def rule_predictions(X, y, folds):
    rule = X["prior_mean_purchase_value"] * X["purchase_count_365d"] / 4
    parts = [rule.iloc[v].fillna(y.iloc[t].mean()) for t, v in folds]
    return pd.concat(parts)


def score(predictions, y, dates, folds_index):
    """Fold-by-fold metrics for every column of `predictions`."""
    rows = []
    for name in predictions:
        for fold, index in folds_index.items():
            rows.append({"model": name, "fold": fold, "rows": len(index),
                         **regression_metrics(y.loc[index], predictions.loc[index, name])})
    return pd.DataFrame(rows)


def run(config, output, only=None):
    feature_sets = {"base": with_features(config),
                    "spend": with_features(config, spend=True),
                    "spend_past": with_features(config, spend=True, past_spend=True)}
    data = {name: prepare_task_data(cfg, "regression") for name, cfg in feature_sets.items()}
    base = data["base"]
    X, y = base["X_dev"], base["y_dev"]
    dates = base["extras_dev"][config["data"]["date_column"]]
    folds = temporal_folds(dates, config["cv"]["n_splits"], config["cv"]["gap_days"])
    for d in data.values():                      # same rows, same order in every feature set
        assert d["X_dev"].index.equals(X.index)

    predictions = pd.DataFrame({"business_rule": rule_predictions(X, y, folds)})
    for label, (features, model) in CANDIDATES.items():
        if only and label not in only:
            continue
        d = data[features]
        pipeline = build_pipeline(d["preprocessing_config"], build_model(model))
        forecasts = walk_forward_predictions(pipeline, d["X_dev"], d["y_dev"], folds, predict_for_report)
        predictions[label] = forecasts.prediction
        print(f"{label}: RMSE {regression_metrics(y.loc[forecasts.index], forecasts.prediction)['rmse']:,.2f}",
              flush=True)

    folds_index = {i + 1: X.index[v] for i, (_, v) in enumerate(folds)}
    fold_scores = score(predictions, y, dates, folds_index)
    rmse = fold_scores.pivot(index="fold", columns="model", values="rmse")
    summary = fold_scores.groupby("model")[["rmse", "mae", "r2", "bias"]].mean()
    summary["folds_beating_rule"] = (rmse.lt(rmse["business_rule"], axis=0)).sum()
    summary["rmse_gain_vs_rule"] = rmse["business_rule"].mean() - summary["rmse"]
    summary = summary.sort_values("rmse")

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    fold_scores.to_csv(output / "challenger_fold_scores.csv", index=False)
    if not only:
        paired_tests(fold_scores, PAIRS, folds).to_csv(output / "paired_tests.csv", index=False)
    summary.to_csv(output / "challenger_summary.csv")
    predictions.assign(spend=y.loc[predictions.index], date=dates.loc[predictions.index],
                       fold=[next(f for f, i in folds_index.items() if r in i) for r in predictions.index]
                       ).to_csv(output / "challenger_predictions.csv")
    record = {"settings_sha256": settings_sha256(config),
              "data_sha256": {key: sha256(Path(config["data"][key]).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                              for key in ("train_path", "clientes_path")},
              "validation_rows": len(predictions), "spend_features": SPEND_FEATURES,
              "candidates": {k: {"features": f, "model": m} for k, (f, m) in CANDIDATES.items()}}
    (output / "challengers.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(summary.round(2).to_string())
    return summary


NESTED = {
    # is 50/50 what the training rows themselves would pick?
    "weight": {"model__weight": {"type": "categorical", "choices": [0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0]}},
    # feature selection inside the pipeline: 0*mean keeps every column
    "selection": {"select__threshold": {"type": "categorical",
                                        "choices": ["0*mean", "0.25*mean", "0.5*mean", "mean", "median"]}},
    # boosting hyperparameters, blend fixed at 50/50
    "boosting": {"model__max_iter": {"type": "int", "low": 100, "high": 600, "log": True},
                 "model__learning_rate": {"type": "float", "low": 0.01, "high": 0.1, "log": True},
                 "model__max_depth": {"type": "int", "low": 2, "high": 5},
                 "model__min_samples_leaf": {"type": "int", "low": 20, "high": 150, "log": True}},
}


def nested_checks(config, output, label="blend_hgb_squared", trials=10, inner_splits=3):
    """Nested temporal CV: each outer fold tunes on its own training rows only."""
    from src.tuning import nested_cross_validate
    from regression.evaluate import SCORING

    features, model = CANDIDATES[label]
    cfg = with_features(config, spend=features != "base", past_spend=features == "spend_past")
    rows = {}
    for name, space in NESTED.items():
        if name == "selection":
            cfg_sel = deepcopy(cfg)
            cfg_sel["regression"]["preprocessing"]["selection"] = {"method": "forest", "threshold": "mean"}
            d = prepare_task_data(cfg_sel, "regression")
        else:
            d = prepare_task_data(cfg, "regression")
        dates = d["extras_dev"][config["data"]["date_column"]]
        folds = temporal_folds(dates, config["cv"]["n_splits"], config["cv"]["gap_days"])
        pipeline = build_pipeline(d["preprocessing_config"], build_model(model))
        scores, _ = nested_cross_validate(
            pipeline, d["X_dev"], d["y_dev"], dates, folds, inner_splits, config["cv"]["gap_days"],
            {m: SCORING[m] for m in ("rmse", "mae", "r2")}, "rmse", space, trials, 42)
        scores.insert(0, "check", name)
        rows[name] = scores
        print(f"nested {name}: RMSE {scores.validation_rmse.mean():,.2f}", flush=True)
        print(scores.drop(columns=[c for c in scores if c.startswith("train_")]).round(3).to_string(), flush=True)
    table = pd.concat(rows.values()).rename_axis("fold").reset_index()
    table["fold"] += 1
    Path(output).mkdir(parents=True, exist_ok=True)
    table.to_csv(Path(output) / "nested_checks.csv", index=False)
    return table


PAIRS = [("blend_hgb_squared", "business_rule"), ("random_forest", "business_rule"),
         ("blend_hgb_squared", "random_forest"), ("blend_hgb_squared_new", "blend_hgb_squared"),
         ("blend_hgb_squared_new_past", "blend_hgb_squared"), ("blend_random_forest", "blend_hgb_squared"),
         ("hgb_log_smearing_new", "hgb_log_plain_new"), ("hgb_poisson_new", "hgb_squared_new")]


def lof_test(fold_scores_path, folds=None, test_train_ratio=None):
    """Corrected t-test (`src.evaluate.corrected_ttest`) of the December LOF variant against the
    purchase-time recipe, per model, with a Holm-adjusted p-value across the models. The CSV
    has no fold sizes: give the `folds` the scores came from, or their `test_train_ratio`."""
    from src.evaluate import corrected_ttest, holm_adjust
    scores = pd.read_csv(fold_scores_path)
    rows = []
    for model, part in scores.groupby("model"):
        rmse = part.pivot(index="fold", columns="variant", values="validation_rmse")
        if {"lof", "purchase_time"} <= set(rmse):
            diff = rmse["lof"] - rmse["purchase_time"]
            test = corrected_ttest(rmse["lof"], rmse["purchase_time"], folds, higher_is_better=False,
                                   test_train_ratio=test_train_ratio)
            rows.append({"model": model, "mean_rmse_difference": diff.mean(), "folds_lof_better": int((diff < 0).sum()),
                         "p_value": test["p_value"], "test_train_ratio": test["test_train_ratio"]})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_value_holm"] = holm_adjust(out["p_value"])
    return out


def paired_tests(fold_scores, pairs, folds=None, test_train_ratio=None):
    """Corrected t-test (`src.evaluate.corrected_ttest`) on the fold RMSEs of each pair, with a
    Holm-adjusted p-value across the pairs. `t` is positive when the model beats its reference
    (lower RMSE). Fold sizes: the `folds` the scores came from, or their `test_train_ratio`."""
    from src.evaluate import corrected_ttest, holm_adjust
    rmse = fold_scores.pivot(index="fold", columns="model", values="rmse")
    out = []
    for a, b in pairs:
        diff = rmse[a] - rmse[b]
        test = corrected_ttest(rmse[a], rmse[b], folds, higher_is_better=False, test_train_ratio=test_train_ratio)
        out.append({"model": a, "reference": b, "mean_rmse_difference": diff.mean(),
                    "folds_model_better": int((diff < 0).sum()), "t": test["t_statistic"], "p_value": test["p_value"],
                    "test_train_ratio": test["test_train_ratio"]})
    out = pd.DataFrame(out)
    if not out.empty:
        out["p_value_holm"] = holm_adjust(out["p_value"])
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output", default="results/regression_challengers")
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--nested", action="store_true", help="run the nested checks instead")
    args = parser.parse_args()
    settings = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.nested:
        nested_checks(settings, args.output)
    else:
        run(settings, args.output, args.only)
