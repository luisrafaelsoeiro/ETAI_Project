"""Reproduce the regression comparison on development data.

Run from the root with python -m regression.experiment.
"""
import argparse
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import sklearn
import yaml

from regression.evaluate import SCORING, regression_metrics
from regression.model import build_model
from src.evaluate import cross_validate_with_oof, temporal_folds
from src.pipeline import build_pipeline, prepare_task_data
from src.preprocessing import task_preprocessing_config
from src.tuning import nested_cross_validate, tune_pipeline


REFERENCE_MODELS = {
    "dummy": {"strategy": "mean"},
    "ridge": {"alpha": 1.0},
    "decision_tree": {"max_depth": 5, "random_state": 42},
    "random_forest": {"n_estimators": 300, "min_samples_leaf": 5, "n_jobs": -1, "random_state": 42},
    "gradient_boosting": {"n_estimators": 200, "max_depth": 2, "learning_rate": 0.05, "random_state": 42},
    "hist_gradient_boosting": {"max_iter": 200, "max_depth": 2, "learning_rate": 0.05, "l2_regularization": 1.0, "random_state": 42},
    "xgboost": {"n_estimators": 300, "max_depth": 2, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "n_jobs": -1, "random_state": 42, "objective": "reg:squarederror"},
}
MIN_RELATIVE_GAIN = 0.005
N_TRIALS = 8
INNER_SPLITS = 2
SEED = 42


def variant(recipe, *, active=False, lof=False):
    """Keep the other components fixed while changing a specified feature block."""
    out = deepcopy(recipe)
    if active:
        out["numeric_features"].append("active_windows")
    out["anomaly"] = {"method": "lof", "n_neighbors": 20} if lof else {"method": "none"}
    return out


def settings_sha256(config):
    keys = ("data", "schema", "dtypes", "diagnostics", "customers", "preprocessing", "regression", "cv")
    settings = {key: config[key] for key in keys}
    settings["test_set"] = {key: value for key, value in config["test_set"].items()
                            if key not in ("evaluate", "refit_on_all_rows")}
    return sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()


def baseline_config(config):
    """Restore the reference feature list independently of the final deployment switches."""
    cfg = deepcopy(config)
    prep = cfg["regression"]["preprocessing"]
    prep["extra_numeric_features"] = [
        "purchase_month", "purchase_weekday", "years_as_customer",
        "profile_completeness", "customer_since_before_records",
    ]
    prep["extra_categorical_features"] = ["country_or_region", "commercial_region", "island", "municipality"]
    prep["exclude_features"] = ["cost", "country_or_region", "customer_since_before_records"]
    prep["anomaly"] = {"method": "none"}
    return cfg


def run(config, output):
    data = prepare_task_data(baseline_config(config), "regression")
    X, y = data["X_dev"], data["y_dev"]
    recipe = data["preprocessing_config"]
    date = config["data"]["date_column"]
    dates = data["extras_dev"][date]
    gap = config["cv"]["gap_days"]
    folds = temporal_folds(dates, config["cv"]["n_splits"], gap)
    fold_dates = [
        {"fold": i, "train_rows": len(t), "validation_rows": len(v),
         "train_end": str(dates.iloc[t].max().date()), "validation_start": str(dates.iloc[v].min().date()),
         "validation_end": str(dates.iloc[v].max().date())}
        for i, (t, v) in enumerate(folds, 1)
    ]
    assert len(folds) == config["cv"]["n_splits"]
    scoring = {name: SCORING[name] for name in ("rmse", "mae", "r2")}
    scores, forecasts, clipping = {}, {}, []
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    def has_gain(model, candidate, reference):
        base = scores[(model, reference)]["validation_rmse"]
        differences = base - scores[(model, candidate)]["validation_rmse"]
        return differences.mean() / base.mean() >= MIN_RELATIVE_GAIN and (differences > 0).sum() >= 3

    with TemporaryDirectory(prefix="etai_regression_cache_") as cache:
        def estimator(name, features):
            pipeline = build_pipeline(features, build_model({"type": name, "params": REFERENCE_MODELS[name]}))
            pipeline.memory = cache
            return pipeline

        def compare(name, label, features):
            fold_scores, raw = cross_validate_with_oof(
                estimator(name, features), X, y, folds, scoring, lambda model, x: model.predict_unbounded(x)
            )
            scores[(name, label)] = fold_scores
            forecasts[(name, label)] = raw.clip(lower=0)
            if label == "reference":
                seen = raw.notna()
                before = regression_metrics(y.loc[seen], raw.loc[seen])
                after = regression_metrics(y.loc[seen], forecasts[(name, label)].loc[seen])
                clipping.append({"model": name, "rows": int(seen.sum()), "negative": int(raw.lt(0).sum()),
                                 "raw_rmse": before["rmse"], "clipped_rmse": after["rmse"]})
            print(f"{name} / {label}: {fold_scores.validation_rmse.mean():.2f} EUR", flush=True)

        # Compare every model using the actual delivery feature lists before shortlisting.
        # same cleaning as `data` (only the feature lists differ): reuse its prepared history source
        purchase_time = task_preprocessing_config(config, "regression", data["history"])
        for name in REFERENCE_MODELS:
            compare(name, "purchase_time", purchase_time)
        search_spaces = config["regression"]["tuning"]["search_spaces"]
        challengers = sorted(
            (name for name in REFERENCE_MODELS if name != "random_forest" and name in search_spaces),
            key=lambda name: scores[(name, "purchase_time")].validation_rmse.mean(),
        )
        shortlist = ("random_forest", *challengers[:2])
        print(f"Shortlist: {', '.join(shortlist)}", flush=True)

        for name in REFERENCE_MODELS:
            compare(name, "reference", recipe)

        feature_recipes = {
            "purchase_time": purchase_time,
            "active_windows": variant(purchase_time, active=True),
            "lof": variant(purchase_time, lof=True),
        }
        for label in ("active_windows", "lof"):
            for name in shortlist:
                compare(name, label, feature_recipes[label])
        accepted = [label for label in ("active_windows", "lof")
                    if all(has_gain(name, label, "purchase_time") for name in shortlist)]
        if len(accepted) == 2:
            feature_recipes["both"] = variant(purchase_time, active=True, lof=True)
            for name in shortlist:
                compare(name, "both", feature_recipes["both"])
            accepted = ["both"] if all(has_gain(name, "both", "purchase_time") for name in shortlist) else []
        recipe_name = accepted[0] if accepted else "purchase_time"
        features = feature_recipes[recipe_name]
        for name in REFERENCE_MODELS:
            if (name, recipe_name) not in scores:
                compare(name, recipe_name, features)

        median = deepcopy(purchase_time)
        column_imputers = median["imputation"].get("column_imputers", {})
        if column_imputers.pop("spend_365d", None) is not None:
            compare("random_forest", "median_spend_365d", median)

        params = {}
        for name in shortlist:
            base = estimator(name, features)
            space = search_spaces[name]
            nested, oof = nested_cross_validate(
                base, X, y, dates, folds, INNER_SPLITS, gap, scoring, "rmse", space, N_TRIALS, SEED,
                lambda model, rows: model.predict(rows),
            )
            scores[(name, "tuned")] = nested
            forecasts[(name, "tuned")] = oof
            _, study = tune_pipeline(
                base, X, y, temporal_folds(dates, INNER_SPLITS, gap), "neg_root_mean_squared_error",
                space, N_TRIALS, SEED,
            )
            params[name] = {k.removeprefix("model__"): v for k, v in study.best_params.items()}
            print(f"{name} / nested tuning: {nested.validation_rmse.mean():.2f} EUR", flush=True)

    winner = ("random_forest", recipe_name)
    options = [(name, recipe_name) for name in REFERENCE_MODELS if name != "dummy"]
    options.extend((name, "tuned") for name in shortlist)
    for candidate in sorted(options, key=lambda pair: scores[pair].validation_rmse.mean()):
        differences = scores[winner].validation_rmse - scores[candidate].validation_rmse
        if differences.mean() / scores[winner].validation_rmse.mean() >= MIN_RELATIVE_GAIN and (differences > 0).sum() >= 3:
            winner = candidate
            break
    win_model, win_label = winner
    final_params = {**REFERENCE_MODELS[win_model], **(params[win_model] if win_label == "tuned" else {})}
    pred = forecasts[winner]
    seen = pred.notna()
    diagnostics = pd.DataFrame({"date": dates[seen], "actual": y[seen], "predicted": pred[seen]})
    diagnostics["bias"] = diagnostics.predicted - diagnostics.actual
    diagnostics["absolute_error"] = diagnostics.bias.abs()
    diagnostics["spend_band"] = pd.qcut(diagnostics.actual, 4)
    diagnostics["year"] = diagnostics.date.dt.year
    diagnostics.groupby("spend_band", observed=True).agg(
        rows=("bias", "size"), mae=("absolute_error", "mean"), bias=("bias", "mean")
    ).to_csv(output / "errors_by_band.csv")
    diagnostics.groupby("year").agg(rows=("bias", "size"), mae=("absolute_error", "mean"),
                                     bias=("bias", "mean")).to_csv(output / "errors_by_year.csv")
    summary = pd.DataFrame([
        {"model": model, "variant": label, **{m: float(s[f"validation_{m}"].mean()) for m in scoring}}
        for (model, label), s in scores.items()
    ])
    summary.to_csv(output / "summary.csv", index=False)
    pd.concat(scores, names=["model", "variant"]).to_csv(output / "fold_scores.csv")
    pd.DataFrame(clipping).to_csv(output / "clipping.csv", index=False)
    decision = {
        "model": win_model, "variant": win_label, "feature_recipe": recipe_name, "params": final_params,
        "tuned_params": params, "inner_splits": INNER_SPLITS, "trials": N_TRIALS, "seed": SEED,
        "shortlist": list(shortlist),
        "development_rows": len(X), "folds": fold_dates, "gap_days": gap, "holdout_scored": False,
        "settings_sha256": settings_sha256(config),
        "versions": {"pandas": pd.__version__, "numpy": np.__version__, "scikit-learn": sklearn.__version__,
                     "xgboost": version("xgboost"), "optuna": version("optuna")},
        "data_sha256": {key: sha256(Path(config["data"][key]).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                        for key in ("train_path", "clientes_path")},
    }
    (output / "decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(f"Selected {win_model} / {win_label}, recipe {recipe_name}", flush=True)
    return decision


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output", default="results/regression_experiment")
    args = parser.parse_args()
    run(yaml.safe_load(Path(args.config).read_text(encoding="utf-8")), args.output)
