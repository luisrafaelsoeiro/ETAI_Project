"""Fixed-parameter comparison on the project development folds. Run from the repository root."""

import argparse
import warnings
from ast import literal_eval
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import DataDimensionalityWarning

from classification.model import build_model
from classification.selection import score_predictions
from experiments.history_recovery import (
    FIELDS,
    OUT,
    blocks,
    development,
    matches,
    replace,
)
from regression.evaluate import regression_metrics
from regression.model import business_rule
from src.preprocessing import build_preprocessor

ROOT = Path("docs/experiments/model_comparison_20261212")
SEEDS = [42, 1, 2, 3]
ARMS = ["current", "identities", "extended", "rhythm", "both"]
ORF = "oblique_random_forest"
FORESTS = ["random_forest", "extra_trees", ORF]
CLASS = ["logistic_regression", "hist_gradient_boosting"] + FORESTS


def design(q, m, prep, arm):
    z = replace(q, m, arm)
    p = deepcopy(prep)
    if arm in ("rhythm", "both"):
        gap = q.days_since_previous_purchase.fillna(0)
        mean = q.prior_mean_gap_days.fillna(0)
        n = q.prior_purchase_count
        z["gap_cv"] = q.prior_std_gap_days.fillna(0) / (mean + 1)
        z["last_vs_mean"] = ((gap + 1) / (mean + 1)).where(n >= 2, 1)
        z["typical_gap"] = q.customer_tenure_days / n.clip(lower=1)
        p["numeric_features"].extend(["gap_cv", "last_vs_mean", "typical_gap"])
    assert p["mnar_indicator_sources"] == ["spend_365d"]
    transformer = build_preprocessor(p)
    transformer.transformers = [
        (name, method, ["original_missing"] if name == "indicators" else fields)
        for name, method, fields in transformer.transformers
    ]
    return z, transformer


def fit_once(task, kind, seed, arm, params, u, v, yt):
    if task == "classification":
        model = build_model({"type": kind, "params": params})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DataDimensionalityWarning)
            pred = model.fit(u, yt).predict_proba(v)[:, 1]
    else:
        from sklearn.ensemble import (
            HistGradientBoostingRegressor,
            RandomForestRegressor,
        )
        from sklearn.linear_model import Ridge

        reg = {
            "random_forest": RandomForestRegressor,
            "hist_gradient_boosting": HistGradientBoostingRegressor,
            "ridge": Ridge,
        }
        pred = reg[kind](**params).fit(u, yt).predict(v)
    return (kind, seed, arm, pred)


def tuned(kind, seed):
    # The ORF study tuned each seed. The other forests use seed 42's saved parameters.
    if kind == ORF:
        base = ROOT / f"calendar_study/orf_calendar_seed{seed}"
    elif kind == "logistic_regression":
        base = ROOT / "calendar_study/lr_calendar_seed42"
    else:
        base = ROOT / kind
    tab = pd.read_csv(str(base) + "_per_fold.csv")
    return {
        row.fold: {
            k.split("__")[-1]: v for k, v in literal_eval(row.best_params).items()
        }
        for row in tab[tab.policy == "fixed_0.5"].itertuples()
    }


def run(task, n_jobs):
    c, data, split, pool = development(task)
    cls = task == "classification"
    OUT.mkdir(exist_ok=True, parents=True)
    if cls:
        kinds = CLASS
        params = {
            (kind, s): tuned(kind, s)
            for kind in kinds
            for s in (SEEDS if kind == ORF else [42])
        }
    else:
        kinds = ["ridge", "hist_gradient_boosting", "random_forest"]
        regargs = {
            t["type"]: t["params"]
            for t in c[task]["candidate_models"]
            if t["type"] in ["ridge", "random_forest"]
        }
        regargs["hist_gradient_boosting"] = c[task]["model"]["params"]
    y = data["y_dev"]
    prep = data["preprocessing_config"]
    stats, counts = [], []
    with Parallel(n_jobs=n_jobs, backend="loky", max_nbytes=None) as workers:
        for fold, i, j, a, b, cutoff in blocks(data, split):
            q = pd.concat([a, b])
            m = matches(q, pool, cutoff)
            assert q.purchase_count_365d.notna().all()
            for arm in ["identities", "extended"]:
                part = replace(b, m.loc[b.index], arm)
                for col in FIELDS:
                    known = b[col].notna()
                    np.testing.assert_allclose(part.loc[known, col], b.loc[known, col])
                    counts.append(
                        {
                            "task": task,
                            "fold": fold,
                            "arm": arm,
                            "column": col,
                            "gaps": (~known).sum(),
                            "filled": (~known & part[col].notna()).sum(),
                            "n": len(b),
                        }
                    )
            jobs = []
            for arm in ARMS:
                z, proc = design(q, m, prep, arm)
                u, v = (
                    proc.fit_transform(z.loc[a.index], y.iloc[i]),
                    proc.transform(z.loc[b.index]),
                )
                for kind in kinds:
                    for seed in SEEDS if kind in FORESTS else [42]:
                        if cls:
                            kw = {
                                **c[task]["model_defaults"][kind],
                                **params[kind, seed if kind == ORF else 42][fold],
                            }
                        else:
                            kw = regargs[kind].copy()
                        if "random_state" in kw:
                            kw["random_state"] = seed
                        if "n_jobs" in kw:
                            kw["n_jobs"] = 1
                        jobs.append(
                            delayed(fit_once)(
                                task, kind, seed, arm, kw, u, v, y.iloc[i]
                            )
                        )
            if not cls:
                rule = business_rule(b)
                rule = np.where(np.isfinite(rule), rule, y.iloc[i].mean())
            truth = y.iloc[j].to_numpy()
            for kind, seed, arm, p in workers(jobs):
                predictions = {kind: p if cls else np.maximum(p, 0)}
                if not cls and kind == "hist_gradient_boosting":
                    predictions["blend"] = np.maximum(0.5 * (p + rule), 0)
                for name, pred in predictions.items():
                    metrics = (
                        score_predictions(truth, pred, pred >= 0.5)
                        if cls
                        else regression_metrics(truth, pred)
                    )
                    stats.append(
                        dict(
                            model=name,
                            fold=fold,
                            arm=arm,
                            seed=seed,
                            train=len(i),
                            validation=len(j),
                            **{
                                k: metrics[k]
                                for k in (
                                    ["f1", "precision", "recall"]
                                    if cls
                                    else ["rmse", "mae"]
                                )
                            },
                        )
                    )
            print(task, fold, "done", flush=True)
    pd.DataFrame(stats).to_csv(OUT / f"{task}_folds.csv", index=False)
    pd.DataFrame(counts).to_csv(OUT / f"{task}_counts.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["classification", "regression"])
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    run(args.task, args.jobs)
