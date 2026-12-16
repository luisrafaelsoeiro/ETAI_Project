"""
Nested temporal grid search for the spend blend (boosting + business rule). Development rows only.

    python -m experiments.nested_grid
    python -m experiments.nested_grid --learning-rates 0.03 0.05 --output docs/experiments/nested_grid/preliminary_486
    python -m experiments.nested_grid_compare

The first command is the main search: 243 boosting settings x 3 rule weights = 729
combinations, which include the initial depth-3 blend and its depth-2 variant. The second is
the preliminary 486-combination search without learning rate 0.04.

The search ran when config.yaml delivered the depth-3 blend. config.yaml now delivers depth 2,
so the script fixes the reference at INITIAL_MAX_DEPTH = 3 ("current" in the saved files) and
reproduces the saved records with either configuration.

- Outer folds: the delivery folds (5 expanding windows, 90-day gap, config.yaml -> cv).
- Inner folds: 3 expanding windows with the same gap, cut from each outer training set.
  temporal_folds skips a split left without fitting rows after the gap, so outer fold 1 is
  tuned on 2 inner splits and the others on 3. Every candidate in an outer fold is scored on
  the same inner splits.
- Preprocessing is fitted on the fitting rows of each split only (the steps of build_pipeline).
  Boosting is fitted once per split and setting; the rule weights reuse its predictions before
  clipping, max((1 - w) * boosting + w * rule, 0), as SpendPipeline.predict does. Each split
  checks this shortcut against the full pipeline.
- Selection: lowest mean inner RMSE. Candidates within half a cent of the best are tied, and
  ties go to the simplest one: smaller max_depth, fewer iterations, larger min_samples_leaf,
  larger L2, smaller learning rate, larger rule weight. The training-validation gap is not used.
- Outer comparison: the per-fold selection, the initial depth-3 blend, the same blend with
  max_depth 2 and the rule alone, each refitted with the full pipeline.

The study is exploratory: the training-validation gaps on these outer folds motivated it.
"""
import argparse
import hashlib
import itertools
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import yaml
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from regression import evaluate as reg_evaluate  # noqa: E402
from regression import model as reg_model  # noqa: E402
from regression.model import business_rule  # noqa: E402
from src.evaluate import corrected_ttest, cross_validate_with_oof, select_scoring, temporal_folds  # noqa: E402
from src.pipeline import build_pipeline, prepare_task_data  # noqa: E402

GRID = {
    "max_depth": [1, 2, 3],
    "max_iter": [150, 300, 450],
    "min_samples_leaf": [20, 40, 80],
    "learning_rate": [0.03, 0.04, 0.05],  # --learning-rates replaces this list
    "l2_regularization": [1.0, 5.0, 10.0],
}
WEIGHTS = [0.35, 0.50, 0.65]
INITIAL_MAX_DEPTH = 3  # the blend first chosen in notebook 08, kept as this search's reference
INNER_SPLITS = 3
TIE_EUR = 0.005
# (column, ascending): the first rows after sorting are the simplest
SIMPLICITY = [("max_depth", True), ("max_iter", True), ("min_samples_leaf", False),
              ("l2_regularization", False), ("learning_rate", True), ("weight", False)]
PARAMS = list(GRID)
INTEGER_PARAMS = {"max_depth", "max_iter", "min_samples_leaf"}


def grid_settings():
    return [dict(zip(PARAMS, values)) for values in itertools.product(*GRID.values())]


def model_config(base: dict, params: dict, weight: float) -> dict:
    cfg = deepcopy(base)
    cfg["params"].update(params)
    cfg["rule_blend"]["weight"] = weight
    return cfg


def prepare_split(prep_config, base_cfg, X_fit, y_fit, X_check):
    """Fit the pipeline's preprocessing on the fitting rows, as SpendPipeline.fit does."""
    template = build_pipeline(prep_config, reg_model.build_model(base_cfg))
    pre = Pipeline([(name, clone(step)) for name, step in template.steps[:-1]])
    Xt = pre.fit_transform(X_fit, y_fit)
    Xc = pre.transform(X_check)
    rule = business_rule(X_check, base_cfg["rule_blend"]["expression"])
    rule = np.where(np.isfinite(rule), rule, float(np.mean(np.asarray(y_fit, dtype=float))))
    return Xt, Xc, rule


def score_setting(Xt, y_fit, Xc, y_check, rule, params, fixed):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        boosted = HistGradientBoostingRegressor(**{**fixed, **params}).fit(Xt, y_fit).predict(Xc)
    return {w: root_mean_squared_error(y_check, np.maximum((1 - w) * boosted + w * rule, 0.0)) for w in WEIGHTS}


def select(table: pd.DataFrame) -> tuple:
    """Lowest mean inner RMSE; ties within TIE_EUR go to the simplest candidate."""
    best = table["inner_rmse"].min()
    tied = table.loc[table["inner_rmse"] <= best + TIE_EUR]
    tied = tied.sort_values([c for c, _ in SIMPLICITY], ascending=[a for _, a in SIMPLICITY])
    return tied.iloc[0], len(tied)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--output", default="docs/experiments/nested_grid")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--learning-rates", type=float, nargs="+", default=GRID["learning_rate"])
    args = parser.parse_args()
    GRID["learning_rate"] = sorted(args.learning_rates)
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    os.chdir(ROOT)
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    task = config["regression"]
    data = prepare_task_data(config, "regression")
    X, y = data["X_dev"], data["y_dev"]
    prep_config = data["preprocessing_config"]
    dates = pd.to_datetime(data["extras_dev"][config["data"]["date_column"]])
    gap = config["cv"]["gap_days"]
    outer_folds = temporal_folds(dates, config["cv"]["n_splits"], gap)
    scoring = select_scoring(reg_evaluate.SCORING, task["metrics"])

    base = deepcopy(task["model"])
    base["params"]["max_depth"] = INITIAL_MAX_DEPTH
    fixed = {k: v for k, v in base["params"].items() if k not in GRID}  # random_state
    current_params = {k: base["params"][k] for k in PARAMS}
    depth2_params = {**current_params, "max_depth": 2}
    settings = grid_settings()
    n_candidates = len(settings) * len(WEIGHTS)
    assert n_candidates == 3 ** 4 * len(GRID["learning_rate"]) * len(WEIGHTS)
    print(f"{n_candidates} candidates per outer fold", flush=True)

    # 1. Inner search, one outer fold at a time
    inner_rows, references = [], []
    for outer, (train, _) in enumerate(outer_folds, 1):
        inner = temporal_folds(dates.iloc[train], INNER_SPLITS, gap)
        # temporal_folds skips a split left without fitting rows after the gap: outer fold 1
        # (383 training rows) keeps 2 of its 3 inner splits, as in notebook 08's weight check
        assert len(inner) >= 2, (outer, len(inner))
        for split, (fit, check) in enumerate(inner, 1):
            rows_fit, rows_check = train[fit], train[check]
            X_fit, y_fit = X.iloc[rows_fit], y.iloc[rows_fit]
            X_check, y_check = X.iloc[rows_check], y.iloc[rows_check]
            Xt, Xc, rule = prepare_split(prep_config, base, X_fit, y_fit, X_check)

            # the shortcut must reproduce the full pipeline (depth-3 reference, weight 0.5)
            full = build_pipeline(prep_config, reg_model.build_model(base)).fit(X_fit, y_fit)
            short = score_setting(Xt, y_fit, Xc, y_check, rule, current_params, fixed)
            reference = root_mean_squared_error(y_check, full.predict(X_check))
            assert abs(short[0.5] - reference) < 1e-6, (outer, split, short[0.5], reference)

            jobs = settings + [current_params, depth2_params]
            scores = Parallel(n_jobs=args.jobs)(
                delayed(score_setting)(Xt, y_fit, Xc, y_check, rule, p, fixed) for p in jobs)
            for i, (params, by_weight) in enumerate(zip(jobs, scores)):
                for w, rmse in by_weight.items():
                    row = {"outer_fold": outer, "inner_split": split, **params, "weight": w, "rmse": rmse,
                           "fit_rows": len(fit), "check_rows": len(check)}
                    (inner_rows if i < len(settings) else references).append(
                        {**row, "reference": None if i < len(settings) else ("current" if i == len(settings) else "depth2")})
            print(f"outer {outer} inner {split}: {len(fit)} fit / {len(check)} check rows, "
                  f"{time.time() - started:.0f}s", flush=True)

    keys = ["outer_fold", *PARAMS, "weight"]
    inner = pd.DataFrame(inner_rows).drop(columns="reference")
    per_split = inner.pivot_table(index=keys, columns="inner_split", values="rmse").add_prefix("inner_rmse_split")
    grid_scores = per_split.assign(inner_rmse=per_split.mean(axis=1)).reset_index()
    grid_scores["rank_in_fold"] = grid_scores.groupby("outer_fold")["inner_rmse"].rank(method="min").astype(int)
    grid_scores.sort_values(["outer_fold", "rank_in_fold"]).to_csv(out / "inner_grid_scores.csv", index=False)

    ref = pd.DataFrame(references)
    ref_scores = (ref.groupby(["outer_fold", "reference", "weight"])["rmse"].mean().rename("inner_rmse").reset_index())
    ref_scores.to_csv(out / "inner_reference_scores.csv", index=False)

    chosen_rows = []
    for outer, table in grid_scores.groupby("outer_fold"):
        pick, n_tied = select(table)
        ordered = table.sort_values("inner_rmse")
        cur = ref_scores.query("outer_fold == @outer and reference == 'current' and weight == 0.5").inner_rmse.item()
        dep = ref_scores.query("outer_fold == @outer and reference == 'depth2' and weight == 0.5").inner_rmse.item()
        chosen_rows.append({"outer_fold": outer, **{p: pick[p] for p in PARAMS}, "weight": pick["weight"],
                            "inner_rmse": pick["inner_rmse"], "tied_candidates": n_tied,
                            "runner_up_gap_eur": ordered["inner_rmse"].iloc[1] - ordered["inner_rmse"].iloc[0],
                            "inner_rmse_current": cur, "inner_rmse_depth2": dep,
                            "winner_minus_current_eur": pick["inner_rmse"] - cur,
                            "winner_minus_depth2_eur": pick["inner_rmse"] - dep,
                            "current_rank": int((table["inner_rmse"] < cur).sum() + 1),
                            "depth2_rank": int((table["inner_rmse"] < dep).sum() + 1),
                            "candidates": len(table)})
    chosen = pd.DataFrame(chosen_rows)
    # when the grid contains the two fixed models, their grid scores must equal the references
    for name, params in [("current", current_params), ("depth2", depth2_params)]:
        mask = np.logical_and.reduce([np.isclose(grid_scores[p], v) for p, v in params.items()]) & grid_scores.weight.eq(0.5)
        if mask.any():
            inside = grid_scores.loc[mask].set_index("outer_fold").inner_rmse
            outside = ref_scores.query("reference == @name and weight == 0.5").set_index("outer_fold").inner_rmse
            assert np.allclose(inside.sort_index(), outside.sort_index(), atol=1e-9), name
            print(f"{name} is in the grid and matches its reference scores", flush=True)
    chosen.to_csv(out / "selected_per_fold.csv", index=False)

    # 2. Outer evaluation with the full pipeline (fresh fit per fold and variant)
    def outer_scores(cfg, fold):
        pipe = build_pipeline(prep_config, reg_model.build_model(cfg))
        scores, _ = cross_validate_with_oof(pipe, X, y, [fold], scoring, predict=lambda m, rows: m.predict(rows))
        return scores.iloc[0].to_dict()

    variants = {"current": (current_params, 0.5), "depth2": (depth2_params, 0.5), "rule": (current_params, 1.0)}
    outer_rows = []
    for outer, fold in enumerate(outer_folds, 1):
        pick = chosen.loc[chosen.outer_fold.eq(outer)].iloc[0]
        picked = {p: int(pick[p]) if p in INTEGER_PARAMS else float(pick[p]) for p in PARAMS}
        options = {"nested": (picked, float(pick["weight"])), **variants}
        for name, (params, weight) in options.items():
            s = outer_scores(model_config(base, params, weight), fold)
            outer_rows.append({"variant": name, "outer_fold": outer, "train_rows": len(fold[0]),
                               "validation_rows": len(fold[1]), **params, "weight": weight, **s})
    outer_df = pd.DataFrame(outer_rows)
    outer_df["rmse_gap"] = outer_df.validation_rmse - outer_df.train_rmse
    outer_df["mae_gap"] = outer_df.validation_mae - outer_df.train_mae
    outer_df["r2_gap"] = outer_df.train_r2 - outer_df.validation_r2
    outer_df.to_csv(out / "outer_fold_scores.csv", index=False)

    current_mean = outer_df.query("variant == 'current'").validation_rmse.mean()
    assert round(current_mean, 2) == 1890.63, current_mean

    metric_cols = ["train_rmse", "validation_rmse", "rmse_gap", "train_mae", "validation_mae", "mae_gap",
                   "train_r2", "validation_r2", "r2_gap"]
    summary = outer_df.groupby("variant", sort=False)[metric_cols].mean()
    summary["validation_rmse_std"] = outer_df.groupby("variant", sort=False).validation_rmse.std()
    summary.to_csv(out / "outer_summary.csv")

    rmse = outer_df.pivot(index="outer_fold", columns="variant", values="validation_rmse")
    mae = outer_df.pivot(index="outer_fold", columns="variant", values="validation_mae")
    pairs = [("nested", "current"), ("nested", "depth2"), ("depth2", "current"),
             ("nested", "rule"), ("current", "rule"), ("depth2", "rule")]
    tests = []
    for a, b in pairs:
        t = corrected_ttest(rmse[a], rmse[b], outer_folds, higher_is_better=False)
        tests.append({"variant": a, "reference": b, "mean_rmse_difference": (rmse[a] - rmse[b]).mean(),
                      "folds_lower_rmse": int((rmse[a] < rmse[b]).sum()),
                      "mean_mae_difference": (mae[a] - mae[b]).mean(),
                      "folds_lower_mae": int((mae[a] < mae[b]).sum()),
                      "corrected_p": t["p_value"]})
    pd.DataFrame(tests).to_csv(out / "paired_comparisons.csv", index=False)

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    info = {"commit": commit, "python": platform.python_version(), "sklearn": sklearn.__version__,
            "dev_rows": len(X), "outer_folds": [[len(a), len(b)] for a, b in outer_folds],
            "inner_splits_used": {int(k): int(v) for k, v in inner.groupby("outer_fold").inner_split.nunique().items()},
            "grid": GRID, "weights": WEIGHTS, "candidates_per_fold": n_candidates, "inner_splits": INNER_SPLITS, "gap_days": gap,
            "tie_tolerance_eur": TIE_EUR, "tie_break_order": SIMPLICITY,
            "fixed_params": fixed, "current_params": current_params,
            # line endings normalised, so Windows (CRLF) and macOS/Linux (LF) checkouts give the same hash
            "config_sha256": hashlib.sha256((ROOT / "config.yaml").read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "runtime_seconds": round(time.time() - started, 1),
            "scope": "development set only; historical holdout and test.csv not scored"}
    (out / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    pd.set_option("display.width", 200)
    print(chosen.round(2).to_string(index=False))
    print(summary.round(3).to_string())
    print(pd.DataFrame(tests).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
