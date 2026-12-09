"""Compare the spend rule and two model variants on development folds.

Run from the root with python -m regression.checks. The configured classifier
is also checked for missed returners, using its own development folds.
"""
import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd
import yaml

from classification.evaluate import predict_for_report as repeat_probability
from classification.model import build_model as build_classifier
from regression.evaluate import regression_metrics
from regression.experiment import REFERENCE_MODELS, settings_sha256
from regression.model import build_model
from src.cleaning import drop_training_rows
from src.evaluate import temporal_folds, walk_forward_predictions
from src.pipeline import build_pipeline, prepare_task_data


def regression_predictions(config, data):
    X, y = data["X_dev"], data["y_dev"]
    dates = data["extras_dev"][config["data"]["date_column"]]
    folds = temporal_folds(dates, config["cv"]["n_splits"], config["cv"]["gap_days"])

    # A missing input falls back to the mean spend in that fold's training period.
    rule = X["prior_mean_purchase_value"] * X["purchase_count_365d"] / 4
    blocks = []
    for i, (train, validation) in enumerate(folds):
        estimates = rule.iloc[validation]
        blocks.append(pd.DataFrame({"block": i, "date": dates.iloc[validation],
                                    "spend": y.iloc[validation], "rule_used_mean": estimates.isna(),
                                    "business_rule": estimates.fillna(y.iloc[train].mean())}))
    predictions = pd.concat(blocks)

    recipe = data["preprocessing_config"]
    selected_recipe = deepcopy(recipe)
    selected_recipe["selection"] = {"method": "forest", "threshold": "mean"}
    forest, hist = "random_forest", "hist_gradient_boosting"
    candidates = {
        "random_forest": (forest, REFERENCE_MODELS[forest], recipe),
        "hist_gradient_boosting": (hist, REFERENCE_MODELS[hist], recipe),
        "hist_gamma": (hist, {**REFERENCE_MODELS[hist], "loss": "gamma"}, recipe),
        "forest_selected": (forest, REFERENCE_MODELS[forest], selected_recipe),
    }
    selected_features = []

    def predict_selected(model, rows):
        selected_features.append(model[:-1].get_feature_names_out().tolist())
        return model.predict(rows)

    for label, (model, params, prep) in candidates.items():
        pipeline = build_pipeline(prep, build_model({"type": model, "params": params}))
        predict = predict_selected if label == "forest_selected" else lambda m, rows: m.predict(rows)
        forecasts = walk_forward_predictions(pipeline, X, y, folds, predict)
        if not forecasts.index.equals(predictions.index) or forecasts.prediction.isna().any():
            raise ValueError(f"Incomplete validation predictions for {label}.")
        predictions[label] = forecasts.prediction
        print(f"Scored {label} on {len(forecasts):,} development rows.", flush=True)
    return predictions, ["business_rule", *candidates], selected_features


def compare_errors(predictions, models):
    folds = pd.DataFrame([
        {"model": name, "fold": int(block) + 1, "rows": len(rows),
         **regression_metrics(rows.spend, rows[name])}
        for block, rows in predictions.groupby("block") for name in models
    ])
    rmse = folds.pivot(index="fold", columns="model", values="rmse")
    biggest_gap = int((rmse.random_forest - rmse.business_rule).idxmax())

    # Descriptive groups on already-scored purchases. Their actual spend is not an input.
    upper_quartile = predictions.spend.quantile(.75)
    upper_tail = predictions.spend.quantile(.95)
    weak_fold = predictions.loc[predictions.block.eq(biggest_gap - 1)]
    groups = {
        "first purchase": predictions.loc[predictions.prior_purchases.eq(0)],
        "1 to 5 prior purchases": predictions.loc[predictions.prior_purchases.between(1, 5)],
        "6 or more prior purchases": predictions.loc[predictions.prior_purchases.ge(6)],
        "highest spend quartile": predictions.loc[predictions.spend.gt(upper_quartile)],
        f"fold {biggest_gap}: above development 95th percentile": weak_fold.loc[weak_fold.spend.gt(upper_tail)],
        f"fold {biggest_gap}: up to development 95th percentile": weak_fold.loc[weak_fold.spend.le(upper_tail)],
    }
    cohorts = []
    for name, rows in groups.items():
        if rows.empty:
            continue
        for model in models:
            error = rows[model] - rows.spend
            mse = (error ** 2).mean()
            cohorts.append({"group": name, "model": model, "rows": len(rows),
                            "rmse": mse ** .5, "mae": error.abs().mean(), "bias": error.mean()})
    return folds, pd.DataFrame(cohorts), biggest_gap, float(upper_tail)


def target_coverage(config, history):
    data = config["data"]
    returned, spend = config["classification"]["target"], config["regression"]["target"]
    date, customer = data["date_column"], data["group_column"]
    clean, _ = drop_training_rows(history, config["diagnostics"], data["id_column"], config.get("customers"))
    raw_returns = history.loc[history[returned].eq(1)]
    returns = clean.loc[clean[returned].eq(1)].copy()
    missing = returns[spend].isna()
    last_purchase = clean.groupby(customer, observed=True)[date].max()
    days_from_end = (returns[customer].map(last_purchase) - returns[date]).dt.days
    by_year = returns.assign(year=returns[date].dt.year, missing=missing).groupby("year").missing

    counts = {
        "raw_returners": len(raw_returns),
        "raw_missing_spend": int(raw_returns[spend].isna().sum()),
        "cleaned_returners": len(returns),
        "cleaned_missing_spend": int(missing.sum()),
        "missing_within_90_days_of_customer_last_purchase": int((missing & days_from_end.between(0, 90)).sum()),
    }
    return counts, by_year.agg(returners="size", missing_spend="sum", fraction_missing="mean")


def classifier_coverage(config, data):
    X, y = data["X_dev"], data["y_dev"]
    dates = data["extras_dev"][config["data"]["date_column"]]
    folds = temporal_folds(dates, config["cv"]["n_splits"], config["cv"]["gap_days"])
    model_config = config["classification"]["model"]
    model = build_pipeline(data["preprocessing_config"], build_classifier(model_config))
    agrees_with_report = []

    def decide(fitted, rows):
        labels = fitted.predict(rows)
        agrees_with_report.append(bool((labels == (repeat_probability(fitted, rows) >= .5)).all()))
        return labels

    decisions = walk_forward_predictions(model, X, y, folds, decide).prediction
    returned = y.loc[decisions.index].eq(1)
    missed = int((returned & decisions.eq(0)).sum())
    actual_returns = int(returned.sum())
    return {"scope": "Configured classifier, development predictions made outside each training fold",
            "model": model_config, "validated_rows": len(decisions), "actual_returners": actual_returns,
            "returners_without_spend_estimate": missed,
            "fraction_missed": missed / actual_returns if actual_returns else None,
            "decisions_match_default_report_threshold": all(agrees_with_report)}


def run(config, output):
    data = prepare_task_data(config, "regression")
    predictions, models, selected = regression_predictions(config, data)
    predictions["prior_purchases"] = data["X_dev"]["prior_purchase_count"]
    folds, cohorts, biggest_gap, upper_tail = compare_errors(predictions, models)
    coverage, target_by_year = target_coverage(config, data["history"])
    classifier = classifier_coverage(config, prepare_task_data(config, "classification"))
    features = Counter(feature for fold in selected for feature in fold)
    record = {
        "settings_sha256": settings_sha256(config),
        "data_sha256": {key: sha256(Path(config["data"][key]).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                        for key in ("train_path", "clientes_path")},
        "regression_validation_rows": len(predictions),
        "business_rule_mean_fallback_rows": int(predictions.rule_used_mean.sum()),
        "fold_with_largest_rule_advantage": biggest_gap,
        "development_95th_percentile_eur": upper_tail,
        "selector_features_per_fold": [len(fold) for fold in selected],
        "selector_feature_frequency": dict(features.most_common()),
        "target_coverage": coverage,
        "classifier_coverage": classifier,
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    folds.to_csv(output / "fold_scores.csv", index=False)
    cohorts.to_csv(output / "cohorts.csv", index=False)
    target_by_year.to_csv(output / "target_by_year.csv")
    (output / "checks.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(folds.groupby("model")[["rmse", "mae", "r2"]].mean().sort_values("rmse").round(2))
    print(f"Configured classifier missed {classifier['returners_without_spend_estimate']:,} "
          f"of {classifier['actual_returners']:,} observed returners.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output", default="results/regression_checks")
    args = parser.parse_args()
    run(yaml.safe_load(Path(args.config).read_text(encoding="utf-8")), args.output)
