"""Explain the fixed spend model on development rows it did not train on, describe its
errors, and, only on request, report it once on the historical holdout.

Run after selecting the configuration:

    python -m regression.explain --output docs/experiments/regression_depth2

By default the historical holdout is neither fitted on nor scored, and the development results go
to development_explanations.json. --score-holdout adds the one-time holdout report
(historical_holdout.json); it produced docs/experiments/regression_20261209 for the depth-3 blend and
docs/experiments/regression_depth2 for the delivered depth-2 blend, after that choice was fixed.

- SHAP: the model fitted on the training rows of the last development fold explains that
  fold's validation rows (out of fold), so the holdout plays no part in the explanation.
- Errors by spend band and by year: out-of-fold predictions of all five folds.
- Holdout: the model refitted on every development row, scored once, next to the rule.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import yaml
from sklearn.base import clone

from regression.evaluate import predict_for_report, regression_metrics
from regression.model import RuleBlend, build_model
from src.evaluate import temporal_folds, walk_forward_predictions
from src.pipeline import build_pipeline, prepare_task_data


def tail_error_comparison(development, observed, holdout_spend, holdout_predictions):
    """Use one development-defined spend cutoff for both prediction sets."""
    cutoff = float(np.quantile(observed, .95))

    def describe(spend, predicted):
        high = spend > cutoff
        squared = (predicted - spend) ** 2
        within = squared[~high]
        total = squared.sum()
        return {"rows": len(spend), "above_cutoff_rows": int(high.sum()),
                "above_cutoff_squared_error_share": float(squared[high].sum() / total) if total else None,
                "pooled_rmse_eur": float(np.sqrt(squared.mean())),
                "rmse_at_or_below_cutoff_eur": float(np.sqrt(within.mean())) if len(within) else None}

    return {"development_95th_percentile_eur": cutoff,
            "development_oof": describe(observed, development),
            "historical_holdout": describe(holdout_spend, holdout_predictions)}


def rule_for(pipeline, X):
    """The business rule as the fitted pipeline computes it (training-mean fallback)."""
    if isinstance(pipeline.named_steps["model"], RuleBlend):
        return pipeline.rule(X)
    values = X["prior_mean_purchase_value"] * X["purchase_count_365d"] / 4
    return values.to_numpy(dtype=float)


def error_tables(frame):
    """MAE, RMSE and bias by true-spend quartile and by year, model next to rule."""
    tables = {}
    bands = pd.qcut(frame.actual, 4)
    names = {band: f"Q{i}: {band.left:,.0f} to {band.right:,.0f} EUR"
             for i, band in enumerate(bands.cat.categories, start=1)}
    for key, groups in {"spend_band": bands.map(names), "year": frame.date.dt.year}.items():
        rows = []
        for value, part in frame.groupby(groups, observed=True):
            for name in ("model", "rule"):
                error = part[name] - part.actual
                rows.append({key: str(value), "predictor": name, "rows": len(part),
                             "rmse": float(np.sqrt((error ** 2).mean())), "mae": float(error.abs().mean()),
                             "bias": float(error.mean())})
        tables[key] = pd.DataFrame(rows)
    return tables


def shap_explanation(pipeline, X_rows, background):
    """Exact additive contributions in EUR. With a rule blend the learned part is weighted by
    (1 - weight) and the rule adds one more term, so the terms still add up to the prediction."""
    transforms = pipeline[:-1]
    feature_names = [name.split("__", 1)[-1] for name in transforms.get_feature_names_out()]
    transformed = transforms.transform(X_rows)
    step = pipeline.named_steps["model"]
    blend = isinstance(step, RuleBlend)
    model = step.regressor_ if blend else step
    try:
        explanation = shap.TreeExplainer(model, feature_names=feature_names)(transformed)
        method = "TreeSHAP of the learned model (values in EUR)"
    except Exception:  # models TreeSHAP cannot read
        explainer = shap.Explainer(model.predict, transforms.transform(background), feature_names=feature_names,
                                   algorithm="permutation", seed=42)
        explanation = explainer(transformed)
        method = "Permutation SHAP of the learned model (values in EUR)"
    values = pd.DataFrame(explanation.values, columns=feature_names, index=X_rows.index)
    base = np.asarray(explanation.base_values, dtype=float).ravel() * np.ones(len(X_rows))
    if blend:
        rule = rule_for(pipeline, X_rows)
        w = step.weight
        values = values * (1 - w)
        values["business_rule (blended)"] = w * (rule - rule.mean())
        base = (1 - w) * base + w * rule.mean()
        method += f", times {1 - w:g}, plus the rule term ({w:g} x rule)"
    return values, base, method


def explain(config, output, score_holdout=False):
    data = prepare_task_data(config, "regression")
    model_config = config["regression"]["model"]
    pipeline = build_pipeline(data["preprocessing_config"], build_model(model_config))
    X_dev, y_dev = data["X_dev"], data["y_dev"]
    dates = data["extras_dev"][config["data"]["date_column"]]
    folds = temporal_folds(dates, config["cv"]["n_splits"], config["cv"]["gap_days"])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    # 1. Out-of-fold predictions of all development folds: errors by band and year
    rules = {}

    def predict_with_rule(fitted, rows):
        rules.update(zip(rows.index, rule_for(fitted, rows)))
        return predict_for_report(fitted, rows)

    development = walk_forward_predictions(pipeline, X_dev, y_dev, folds, predict_with_rule)
    oof = pd.DataFrame({"date": dates.loc[development.index], "actual": y_dev.loc[development.index],
                        "model": development.prediction, "rule": pd.Series(rules)})
    for key, table in error_tables(oof).items():
        table.to_csv(output / f"errors_by_{key}.csv", index=False)

    # 2. SHAP on the last development fold, explained by the model that did not see it
    train, validation = folds[-1]
    fold_model = clone(pipeline).fit(X_dev.iloc[train], y_dev.iloc[train])
    X_fold, y_fold = X_dev.iloc[validation], y_dev.iloc[validation].to_numpy(dtype=float)
    predictions = predict_for_report(fold_model, X_fold)
    values, base, method = shap_explanation(fold_model, X_fold, X_dev.iloc[train].sample(n=64, random_state=42))
    unbounded = fold_model.predict_unbounded(X_fold)
    additivity = float(np.abs(base + values.sum(axis=1).to_numpy() - unbounded).max())
    error = np.abs(predictions - y_fold)
    cases = {"typical_error": int(np.argmin(np.abs(error - np.median(error)))),
             "largest_error": int(np.argmax(error))}
    first_purchases = np.flatnonzero(X_fold["prior_purchase_count"].eq(0).fillna(False).to_numpy(dtype=bool))
    candidates = np.setdiff1d(first_purchases, list(cases.values()))
    if len(candidates):
        median_spend = np.median(y_fold[first_purchases])
        cases["first_purchase"] = int(candidates[np.argmin(np.abs(y_fold[candidates] - median_spend))])
    global_values = values.abs().mean().rename("mean_absolute_shap_eur").sort_values(ascending=False)
    global_values.to_csv(output / "shap_global.csv")
    local_values, local_cases = [], []
    for label, position in cases.items():
        prior_count = X_fold["prior_purchase_count"].iloc[position]
        local_cases.append({"case": label, "prior_purchases": int(prior_count) if pd.notna(prior_count) else None,
                            "actual_eur": float(y_fold[position]), "predicted_eur": float(predictions[position]),
                            "base_eur": float(base[position]), "absolute_error_eur": float(error[position])})
        local_values.extend({"case": label, "feature": feature, "shap_eur": float(value)}
                            for feature, value in values.iloc[position].items())
    pd.DataFrame(local_values).to_csv(output / "shap_local.csv", index=False)
    pd.DataFrame(local_cases).to_csv(output / "shap_cases.csv", index=False)

    development_report = {
        "scope": "Development rows only: out-of-fold predictions and SHAP on the last fold",
        "model": model_config,
        "development_oof": {"model": regression_metrics(oof.actual, oof.model),
                            "business_rule": regression_metrics(oof.actual, oof.rule), "rows": len(oof)},
        "shap": {"scope": f"Out-of-fold: last development fold ({len(X_fold)} purchases, model fitted on "
                          f"the {len(train)} earlier training purchases)",
                 "method": method, "max_additivity_error_eur": additivity, "shap_version": shap.__version__},
    }
    save_global_plot(global_values, output)
    if not score_holdout:
        (output / "development_explanations.json").write_text(json.dumps(development_report, indent=2) + "\n",
                                                             encoding="utf-8")
        print(json.dumps(development_report, indent=2))
        return

    # 3. Historical holdout, scored once with the model refitted on all development rows
    final = clone(pipeline).fit(X_dev, y_dev)
    X_test, y_test = data["X_test"], data["y_test"].to_numpy(dtype=float)
    holdout = predict_for_report(final, X_test)
    holdout_rule = rule_for(final, X_test)
    holdout_rule = np.where(np.isfinite(holdout_rule), holdout_rule, float(y_dev.mean()))
    report = {
        "scope": "Historical holdout: actual returners with observed spend, scored once",
        "model": model_config, "n_rows": len(X_test),
        **regression_metrics(y_test, holdout),
        "business_rule": regression_metrics(y_test, holdout_rule),
        "development_oof": development_report["development_oof"],
        "shap": development_report["shap"],
        "tail_errors": tail_error_comparison(oof.model.to_numpy(), oof.actual.to_numpy(), y_test, holdout),
    }
    (output / "historical_holdout.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def save_global_plot(global_values, output):
    fig, ax = plt.subplots(figsize=(8, 4))
    global_values.head(10).sort_values().plot.barh(ax=ax)
    ax.set(title="What the spend prediction relies on (out-of-fold)", xlabel="Mean absolute SHAP contribution (EUR)")
    fig.tight_layout()
    fig.savefig(output / "shap_global.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output", default="results/regression_experiment")
    parser.add_argument("--score-holdout", action="store_true",
                        help="Also refit on all development rows and score the historical holdout once.")
    args = parser.parse_args()
    explain(yaml.safe_load(Path(args.config).read_text(encoding="utf-8")), args.output,
            score_holdout=args.score_holdout)
