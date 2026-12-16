"""
Does `random_noise` help either final model? A negative-control experiment (notebook 00, section 6.7.1).

Development rows only (the locked holdout is not read), the 5 temporal folds with the 90-day gap. Each fold's
hyperparameters stay as selected by the nested tuning of the final models; nothing is re-tuned:
  - classification: oblique random forest + calendar at threshold 0.5, per-fold parameters of seeds 42, 1, 2, 3
    (docs/experiments/gap_bounds_20261213/orf_calendar_seed<k>_per_fold.csv); the `base` arm must reproduce the
    archived out-of-fold probabilities exactly;
  - regression: the gradient-boosting + business-rule blend of config.yaml with max_depth set by --regression-max-depth.
    The default, 3, is the blend of the archived study (first chosen in notebook 08); 2 is the delivered blend.
    `base` must reproduce the stored fold RMSE of that depth (gap-limit study for 3, nested grid record for 2).

Arms: `base` (configured inputs), `observed` (+ random_noise), and `control_<k>` (random_noise replaced by an
independent standard normal draw, seed 1000 + k): the same number of inputs as `observed`, so the projections of
the forest change in the same way. The controls give a reference distribution for "adding a column of pure noise".
Classification controls use seed 42 only (one forest per control and fold), to keep the cost reasonable.

    python -m experiments.noise_control [--controls 50] [--jobs 4]
    python -m experiments.noise_control --tasks regression --regression-max-depth 2 --output docs/experiments/random_noise_20261213/regression_depth2

Writes {classification,regression}_folds.csv and summary.csv to --output (default docs/experiments/random_noise_20261213).
Adapted from an exploratory study by a team member.
"""
import argparse
from ast import literal_eval
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import f1_score, mean_absolute_error, roc_auc_score, root_mean_squared_error

from classification.model_comparison import candidate, variant
from regression.model import build_model
from src.evaluate import corrected_ttest, temporal_folds
from src.pipeline import build_pipeline, prepare_task_data

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "docs" / "experiments" / "gap_bounds_20261213"
OUT = ROOT / "docs" / "experiments" / "random_noise_20261213"
INITIAL_MAX_DEPTH = 3   # the spend blend of the archived study
NAME = "random_noise"
SEEDS = (42, 1, 2, 3)


def stored_regression_rmse(fold, depth):
    """Fold RMSE of the blend recorded by an earlier run: gap-limit study (depth 3) or nested grid (depth 2)."""
    if depth == INITIAL_MAX_DEPTH:
        return pd.read_csv(STUDY / "fold_scores.csv").query("task == 'regression' and fold == @fold").after.iloc[0]
    grid = pd.read_csv(ROOT / "docs" / "experiments" / "nested_grid" / "outer_fold_scores.csv")
    return grid.query("variant == 'depth2' and outer_fold == @fold").validation_rmse.iloc[0]


def fit_one(model, X, y, Z, t, task, seed, fold, arm, depth=None):
    model = clone(model).fit(X, y)
    row = dict(task=task, seed=seed, fold=fold, arm=arm)
    if task == "classification":
        p = model.predict_proba(Z)[:, 1]
        if arm == "base":   # must reproduce the archived OOF probabilities of the final configuration
            oof = pd.read_csv(STUDY / f"orf_calendar_seed{seed}_oof.csv")
            ref = oof[oof.fold == fold]
            np.testing.assert_array_equal(t, ref.y)
            np.testing.assert_allclose(p, ref.probability, rtol=0, atol=1e-8)
        row.update(primary=f1_score(t, p >= 0.5), secondary=roc_auc_score(t, p))
    else:
        p = model.predict(Z)
        row.update(primary=root_mean_squared_error(t, p), secondary=mean_absolute_error(t, p))
        if arm == "base":   # must reproduce the stored fold RMSE of the blend with this depth
            np.testing.assert_allclose(row["primary"], stored_regression_rmse(fold, depth), rtol=0, atol=6e-5)
    return row


def run(task, controls, jobs, out, regression_depth=INITIAL_MAX_DEPTH):
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    cfg["regression"]["model"]["params"]["max_depth"] = regression_depth
    modified = deepcopy(cfg)
    modified["data"]["drop_columns"].remove(NAME)
    modified[task]["preprocessing"]["extra_numeric_features"].append(NAME)
    base, noisy = prepare_task_data(cfg, task), prepare_task_data(modified, task)
    y = base["y_dev"]
    pd.testing.assert_series_equal(y, noisy["y_dev"])
    pd.testing.assert_frame_equal(noisy["X_dev"].drop(columns=NAME), base["X_dev"])
    folds = list(temporal_folds(base["X_dev"].purchase_date, **cfg["cv"]))
    arms = [("base", base, base["X_dev"], SEEDS), ("observed", noisy, noisy["X_dev"], SEEDS)]
    for k in range(1, controls + 1):
        draw = noisy["X_dev"].copy()
        draw[NAME] = np.random.default_rng(1000 + k).standard_normal(len(draw))
        arms.append((f"control_{k:02d}", noisy, draw, (42,)))
    classification = task == "classification"
    params = {s: pd.read_csv(STUDY / f"orf_calendar_seed{s}_per_fold.csv") for s in SEEDS}
    rows = []
    with Parallel(n_jobs=jobs, backend="loky", max_nbytes=None) as workers:
        for fold, (i, j) in enumerate(folds, 1):
            todo = []
            for arm, data, X, seeds in arms:
                prep = data["preprocessing_config"]
                if classification:
                    pipe = candidate(cfg, "oblique_random_forest", prep, "purchase_date", cfg["cv"]["gap_days"])[0].estimator
                    assert list(pipe.named_steps) == ["history", "prep", "model"]
                    transforms = pipe[:-1]
                    Xi = transforms.fit_transform(X.iloc[i], y.iloc[i])
                    Xj = transforms.transform(X.iloc[j])
                    for s in seeds:
                        best = literal_eval(params[s].query("fold == @fold and policy == 'fixed_0.5'").best_params.iloc[0])
                        model = candidate(variant(cfg, True, s), "oblique_random_forest", prep, "purchase_date",
                                          cfg["cv"]["gap_days"])[0].set_params(**best).estimator[-1]
                        model.set_params(n_jobs=1)
                        todo.append(delayed(fit_one)(model, Xi, y.iloc[i], Xj, y.iloc[j], task, s, fold, arm))
                else:
                    model = build_pipeline(prep, build_model(cfg[task]["model"]))
                    todo.append(delayed(fit_one)(model, X.iloc[i], y.iloc[i], X.iloc[j], y.iloc[j], task, 42, fold, arm,
                                                 regression_depth))
            rows.extend(workers(todo))
            print(task, "fold", fold, "done", flush=True)
    table = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"{task}_folds.csv", index=False)
    return table, folds


def summarize(task, table, folds):
    """Observed vs base (all seeds, averaged within each fold) and where the observed column sits among the controls."""
    higher = task == "classification"
    rows = []
    for metric in ["primary", "secondary"]:
        pair = table[table.arm.isin(["base", "observed"])].groupby(["fold", "arm"])[metric].mean().unstack()
        test = corrected_ttest(pair.observed.to_numpy(), pair.base.to_numpy(), folds, higher_is_better=higher)
        # seed 42 only: observed vs each control, same seed and folds
        s42 = table[table.seed == 42].groupby("arm")[metric].mean()
        controls = s42[s42.index.str.startswith("control_")]
        sign = 1 if higher else -1
        rows.append(dict(task=task, metric=metric, base=pair.base.mean(), observed=pair.observed.mean(),
                         change=test["mean_advantage"], folds_better=test["folds_a_better"], p_corrected=test["p_value"],
                         observed_seed42=s42["observed"], base_seed42=s42["base"], controls=len(controls),
                         controls_mean=controls.mean(), controls_min=controls.min(), controls_max=controls.max(),
                         controls_at_least_as_good_as_observed=int((sign * controls >= sign * s42["observed"]).sum()),
                         controls_better_than_base=int((sign * controls > sign * s42["base"]).sum())))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--controls", type=int, default=50)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--tasks", nargs="*", default=["regression", "classification"])
    parser.add_argument("--regression-max-depth", type=int, choices=[2, 3], default=INITIAL_MAX_DEPTH)
    parser.add_argument("--output", default=str(OUT.relative_to(ROOT)))
    args = parser.parse_args()
    out = ROOT / args.output
    summary = []
    for task in args.tasks:
        table, folds = run(task, args.controls, args.jobs, out, args.regression_max_depth)
        summary.append(summarize(task, table, folds))
    names = {"classification": ("f1", "roc_auc"), "regression": ("rmse", "mae")}
    result = pd.concat(summary, ignore_index=True)
    result["metric"] = [names[t][0 if m == "primary" else 1] for t, m in zip(result.task, result.metric)]
    result.to_csv(out / "summary.csv", index=False)
    print(result.to_string())
