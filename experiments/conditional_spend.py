"""Exploratory regression study. Development rows only.

The study compares alternatives with the blend first chosen in notebook 08 (max_depth 3), so the
blend is rebuilt with INITIAL_MAX_DEPTH and must reproduce its archived predictions.
"""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from classification.selection import corrected_pvalue
from main import load_config
from regression.evaluate import regression_metrics
from regression.model import build_model
from src.evaluate import temporal_folds
from src.pipeline import build_pipeline, prepare_task_data

OUT = Path("docs/experiments/conditional_spend")
CUTOFFS = (0, 1, 3, 7, 15)
INITIAL_MAX_DEPTH = 3


def rule(x):
    return x.purchase_count_365d * x.prior_mean_purchase_value / 4


def gate(a, y, b, cutoff):
    mask = a.purchase_count_365d <= cutoff
    level = y[mask].mean() if mask.any() else y.mean()
    return rule(b).where(b.purchase_count_365d > cutoff, level)


def features(x):
    cols = [
        "purchase_count_30d",
        "purchase_count_90d",
        "purchase_count_180d",
        "purchase_count_365d",
        "spend_90d",
        "spend_180d",
        "spend_365d",
        "prior_purchase_count",
        "customer_tenure_days",
        "net_total",
        "prior_mean_purchase_value",
        "prior_std_purchase_value",
        "days_since_previous_purchase",
        "prior_mean_gap_days",
        "prior_std_gap_days",
    ]
    return x[cols].assign(
        rule=rule(x),
        quarter=x.spend_365d / 4,
        low=(x.purchase_count_365d < 4).astype(float),
    )


def seasonal(a, y, b):
    # Regress rule errors on annual harmonics. No intercept so a sustained
    # level shift in the training years is not applied to the next period.
    result = {}

    def basis(x, mode):
        theta = 2 * np.pi * (x.purchase_date.dt.day_of_year.to_numpy() - 1) / 365.25
        z = np.column_stack([np.sin(theta), np.cos(theta)])
        if mode == "add":
            return z
        if mode == "relative":
            return z * rule(x).to_numpy()[:, None] / 2000
        if mode == "mixed":
            return z * (1 + rule(x).to_numpy()[:, None] / 2000) / 2

    for mode in ["add", "relative", "mixed"]:
        model = Ridge(alpha=len(a) / 4, fit_intercept=False).fit(
            basis(a, mode), y - rule(a)
        )
        result["season_" + mode] = (rule(b) + model.predict(basis(b, mode))).clip(
            lower=0
        )

    # Pool a quarter of recorded annual spend with the lifetime ticket estimate.
    def pooled(x):
        return (rule(x) + x.spend_365d.fillna(4 * rule(x)) / 4) / 2

    result["annual_pool"] = pooled(b)
    model = Ridge(alpha=len(a) / 4, fit_intercept=False).fit(
        basis(a, "mixed"), y - pooled(a)
    )
    result["season_pool"] = (pooled(b) + model.predict(basis(b, "mixed"))).clip(lower=0)
    return result


def alternatives(a, y, b, gap):
    base = rule(b)
    result = {"rule": base, "low_frequency": gate(a, y, b, 3)}
    # Under a Poisson count model, E[N | N>0] = lambda / (1 - exp(-lambda)).
    # Use one purchase in the zero-rate limit and shrink tickets with 3 prior observations.
    rate = b.purchase_count_365d / 4
    expected = rate.div(-np.expm1(-rate)).where(rate > 0, 1.0)
    ticket = a.loc[a.prior_purchase_count > 0, "prior_mean_purchase_value"].median()
    shrunk = (b.prior_purchase_count * b.prior_mean_purchase_value + 3 * ticket) / (
        b.prior_purchase_count + 3
    )
    result["conditional_poisson"] = expected * shrunk
    inner = list(temporal_folds(a.purchase_date, 3, gap))
    losses = {}
    for cutoff in CUTOFFS:
        losses[cutoff] = np.mean(
            [
                root_mean_squared_error(
                    y.iloc[j], gate(a.iloc[i], y.iloc[i], a.iloc[j], cutoff)
                )
                for i, j in inner
            ]
        )
    selected = min(losses, key=losses.get)
    result["nested_gate"] = gate(a, y, b, selected)
    for name, model in [
        (
            "ridge_residual",
            make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=len(a) / 4)),
        ),
        (
            "boost_residual",
            HistGradientBoostingRegressor(
                max_iter=100,
                max_depth=2,
                learning_rate=0.03,
                min_samples_leaf=40,
                early_stopping=False,
                random_state=42,
            ),
        ),
    ]:
        model.fit(features(a), y - rule(a))
        result[name] = (base + model.predict(features(b))).clip(lower=0)
    result.update(seasonal(a, y, b))
    return pd.DataFrame(result), selected


def run():
    config = load_config()
    blend_config = deepcopy(config["regression"]["model"])
    blend_config["params"]["max_depth"] = INITIAL_MAX_DEPTH
    d = prepare_task_data(config, "regression")
    x, y = d["X_dev"], d["y_dev"]
    assert x.index.equals(y.index) and rule(x).notna().all()
    archived = pd.read_csv(
        "docs/experiments/regression_20261209/challenger_predictions.csv", index_col=0
    )
    folds = list(temporal_folds(x.purchase_date, **config["cv"]))
    rows, parts = [], []
    gap = config["cv"]["gap_days"]
    for k, (i, j) in enumerate(folds, 1):
        a, b = x.iloc[i], x.iloc[j]
        assert a.purchase_date.max() + pd.Timedelta(days=gap) < b.purchase_date.min()
        pred, cutoff = alternatives(a, y.iloc[i], b, gap)
        ref = archived.loc[b.index]
        assert (ref.fold == k).all()
        np.testing.assert_allclose(ref.spend, y.iloc[j])
        np.testing.assert_allclose(ref.business_rule, pred.rule)
        pipeline = build_pipeline(d["preprocessing_config"], build_model(blend_config))
        pipeline.fit(a, y.iloc[i])
        pred["blend"] = pipeline.predict(b)
        np.testing.assert_allclose(pred.blend, ref.blend_hgb_squared, rtol=0, atol=1e-7)
        np.testing.assert_allclose(pipeline.predict(b.iloc[:1]), pred.blend.iloc[:1])
        # Existing blend is half static rule and half fitted booster.
        # Test replacing its static half and averaging the two full forecasts.
        for season in ["season_mixed", "season_pool"]:
            pred["replace_" + season] = (
                pred.blend + 0.5 * (pred[season] - pred.rule)
            ).clip(lower=0)
            pred["average_" + season] = (pred.blend + pred[season]) / 2
        for name in pred:
            rows.append(
                dict(
                    fold=k,
                    train=len(i),
                    validation=len(j),
                    model=name,
                    selected_cutoff=cutoff if name == "nested_gate" else None,
                    **regression_metrics(y.iloc[j], pred[name]),
                )
            )
        parts.append(
            pred.assign(fold=k, id=b.id, actual=y.iloc[j], count=b.purchase_count_365d)
        )
    tab = pd.DataFrame(rows)
    wide = tab.pivot(index="fold", columns="model", values="rmse")
    sizes = tab[tab.model == "rule"]
    summary = tab.groupby("model")[["rmse", "mae", "r2", "bias"]].mean()
    for ref in ["rule", "blend"]:
        summary["wins_vs_" + ref] = wide.lt(wide[ref], axis=0).sum()
        summary["p_vs_" + ref] = [
            corrected_pvalue(wide[m], wide[ref], sizes.train, sizes.validation)
            for m in summary.index
        ]
        models = summary.index.difference(["rule", "blend"])
        p = summary.loc[models, "p_vs_" + ref].sort_values()
        summary.loc[p.index, "holm_vs_" + ref] = np.minimum(
            1, np.maximum.accumulate(p.values * np.arange(len(p), 0, -1))
        )
    OUT.mkdir(exist_ok=True, parents=True)
    tab.to_csv(OUT / "folds.csv", index=False)
    summary.to_csv(OUT / "summary.csv")
    forecasts = pd.concat(parts)
    assert len(forecasts) == 2215 and forecasts.id.is_unique
    assert np.isfinite(forecasts.drop(columns="id")).all().all()
    forecasts.to_csv(OUT / "oof.csv", index=False)
    customers = x.loc[forecasts.index, "customer_id"]
    assert customers.notna().all()
    # Fixed forecasts, leave one customer out of scoring only.
    sensitivity = []
    for name in ["replace_season_pool", "average_season_pool"]:
        for ref_name in ["rule", "blend"]:
            deltas = []
            for customer in customers.unique():
                sub = forecasts.loc[customers != customer]
                delta = []
                for _, group in sub.groupby("fold"):
                    delta.append(
                        root_mean_squared_error(group.actual, group[name])
                        - root_mean_squared_error(group.actual, group[ref_name])
                    )
                deltas.append(np.mean(delta))
            sensitivity.append(
                {
                    "model": name,
                    "reference": ref_name,
                    "customers": len(deltas),
                    "min_delta": min(deltas),
                    "max_delta": max(deltas),
                    "wins": sum(v < 0 for v in deltas),
                }
            )
    pd.DataFrame(sensitivity).to_csv(OUT / "sensitivity.csv", index=False)
    print(summary.round(5).to_string())
    print(wide.round(1).to_string())


if __name__ == "__main__":
    run()
