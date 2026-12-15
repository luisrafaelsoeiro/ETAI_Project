"""
Saving results, shared by both tasks: one row per run in the scoreboard (`save_scores`, with the
preprocessing recipe's hash from `save_preprocessing_recipe`), each
run's settings and full report (`save_run`), and the predictions for test.csv
(`save_predictions`, in the Kaggle submission format).
"""
import hashlib
import json
import os
from copy import deepcopy
from pathlib import Path
from shutil import copy2

import numpy as np
import pandas as pd
import yaml

from src.pipeline import imputer_label, load_pipeline, predict_new_records, save_pipeline

MODEL_ABBREVIATIONS = {
    "dummy": "dm", "logistic_regression": "lg", "ridge": "rg", "decision_tree": "dt",
    "random_forest": "rf", "extra_trees": "et", "svm": "svm", "knn": "knn",
    "oblique_tree": "ot", "oblique_random_forest": "orf", "gradient_boosting": "gb", "hist_gradient_boosting": "hgb", "xgboost": "xgb",
}


def preprocessing_fingerprint(recipe: dict) -> tuple:
    """
    (12-character hash, hashed content) of a task's merged preprocessing recipe
    (`task_preprocessing_config`), for the scoreboard's `preprocessing_hash` column.

    Covers the recipe only: feature lists, encoder, scaler, transform, imputation, anomaly
    score, past labels, and the history settings (`diagnostics.customer_history`). The history
    step's copies of the cleaning sections (data, schema, diagnostics, customers, dtypes) and
    its source table are left out, so cleaning or split changes keep the same hash.
    Hash: SHA-256 of the canonical JSON (sorted keys), first 12 hex characters.
    """
    content = {key: value for key, value in recipe.items() if key != "customer_history"}
    if "customer_history" in recipe:
        content["customer_history"] = (recipe["customer_history"].get("diagnostics", {})
                                       .get("customer_history", {}))
    canonical = json.dumps(content, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12], json.loads(canonical)


def save_preprocessing_recipe(results_dir: str, recipe: dict) -> str:
    """Writes the hashed recipe to `results_dir/preprocessing_<hash>.json` (once per hash) and
    returns the hash, so a scoreboard row can be traced back to its recipe."""
    digest, content = preprocessing_fingerprint(recipe)
    path = os.path.join(results_dir, f"preprocessing_{digest}.json")
    if not os.path.exists(path):
        os.makedirs(results_dir, exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            json.dump(content, file, indent=2, sort_keys=True)
    return digest


def save_scores(path: str, row: dict) -> pd.DataFrame:
    """Appends one run to the CSV at `path` (created if needed) and returns all runs."""
    runs = pd.read_csv(path, dtype={"run": str}) if os.path.exists(path) else pd.DataFrame()
    runs = pd.concat([runs, pd.DataFrame([row])], ignore_index=True)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    runs.to_csv(path, index=False)
    return runs


def save_run(results_dir: str, run: str, task: str, config: dict, report_text: str, imputer: str = None) -> str:
    """
    Writes the run's settings and full report to `results_dir/<task>_<model>_<run>.txt`.
    `run` is the run id (a timestamp), the same as the run's row in the scoreboard, so the
    report and the row can be matched. Returns the file path.
    """
    os.makedirs(results_dir, exist_ok=True)
    task_cfg, cv, test_set = config[task], config["cv"], config["test_set"]
    model_type = task_cfg["model"]["type"]
    path = os.path.join(results_dir, f"{task}_{MODEL_ABBREVIATIONS.get(model_type, model_type)}_{run}.txt")
    tuning = task_cfg.get("tuning") or {}
    tuning_line = (f"Optuna, {tuning['n_trials']} final trials, "
                   f"{tuning.get('nested_n_trials', tuning['n_trials'])} trials per outer fold, "
                   f"{tuning.get('inner_splits', cv['n_splits'])} inner "
                   f"temporal folds, nested CV, random_state={tuning.get('random_state')}"
                   if tuning.get("enabled") and model_type != "dummy" else "off")
    header = (
        f"Run: {run}\nTask: {task}  (target: {task_cfg['target']})\n"
        f"Model: {model_type}  params={task_cfg['model'].get('params')}"
        f"{'  target_transform=' + task_cfg['model']['target_transform'] if 'target_transform' in task_cfg['model'] else ''}\n"
        + (f"Numeric imputer: {imputer}\n" if imputer else "")
        + f"CV: {cv['n_splits']} expanding-window temporal folds, gap {cv['gap_days']} days\n"
        f"Metrics: {', '.join(task_cfg['metrics'])}   selection metric: {task_cfg['selection_metric']}\n"
        f"Tuning: {tuning_line}; metric={tuning.get('metric', task_cfg['selection_metric'])}\n"
        + (f"Deployment threshold: {task_cfg.get('threshold', 0.5)}; evaluation policy={task_cfg.get('threshold_policy', {}).get('mode', 'fixed')}\n" if task == "classification" else "")
        +
        f"Historical holdout: latest {test_set['size']:.0%} of purchases, gap {test_set.get('gap_days', 0)} days  "
        f"({'scored in this run' if test_set.get('evaluate', False) else 'skipped in this run'})\n"
        + "=" * 72 + "\n\n"
    )
    with open(path, "w", encoding="utf-8") as file:     # utf-8: the report contains "±"
        file.write(header + report_text)
    return path


def save_predictions(path: str, ids, predictions, id_column: str, target: str,
                     sample_submission_path: str = None) -> pd.DataFrame:
    """
    Writes one prediction per test.csv id. When the task's target is the Kaggle target, the
    file must match `sample_submission_path` exactly: same columns, same ids, same order.
    """
    ids, predictions = np.asarray(ids), np.asarray(predictions)
    if ids.ndim != 1 or predictions.ndim != 1 or len(ids) != len(predictions):
        raise ValueError("Expected one scalar prediction per test.csv ID.")
    if pd.isna(ids).any() or pd.Index(ids).has_duplicates:
        raise ValueError("Submission IDs must be unique and nonmissing.")
    if not np.isfinite(predictions.astype(float)).all():
        raise ValueError("Predictions must be finite.")
    if target == "repeat_purchase_90d":
        if not np.isin(predictions, [0, 1]).all():
            raise ValueError("Kaggle classification submission requires binary labels 0 or 1, not probabilities.")
        predictions = predictions.astype(int)
    submission = pd.DataFrame({id_column: np.asarray(ids, dtype="int64"), target: predictions})
    if sample_submission_path:
        sample = pd.read_csv(sample_submission_path)
        if target == "repeat_purchase_90d" and list(sample.columns) != [id_column, target]:
            raise ValueError("Invalid classification sample_submission columns.")
        if target in sample.columns:
            same_ids = np.array_equal(sample[id_column].to_numpy(), submission[id_column].to_numpy())
            if list(sample.columns) != list(submission.columns) or not same_ids:
                raise ValueError("Predictions don't match sample_submission.csv (columns, ids or order).")
            submission[target] = submission[target].astype(sample[target].dtype)   # e.g. 0/1 labels
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    submission.to_csv(path, index=False)
    return submission


def save_conditional_spend(path, classification, regression, id_column, return_column, spend_column):
    """Write spend only for predicted returners, aligned by unique purchase ID."""
    if set(classification[id_column]) != set(regression[id_column]):
        raise ValueError("Classification and regression must cover the same purchase IDs.")
    combined = classification[[id_column, return_column]].merge(
        regression[[id_column, spend_column]], on=id_column, how="left", validate="one_to_one", sort=False,
    )
    if combined[id_column].isna().any():
        raise ValueError("Purchase IDs cannot be missing.")
    if not combined[return_column].isin([0, 1]).all():
        raise ValueError("Return predictions must be binary.")
    spend = combined[spend_column]
    if not np.isfinite(spend).all() or spend.lt(0).any():
        raise ValueError("Spend predictions must be finite and non-negative.")
    result = combined.loc[combined[return_column].eq(1), [id_column, return_column, spend_column]]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    result.to_csv(path, index=False)
    return result


def record_scoreboard(config, task, run, prep_cfg, final_scores, study, *, floor, untuned,
                      initial_threshold, higher):
    """Save one run and format the top ten comparable results for the report."""
    output = config.get("output", {})
    task_cfg = config[task]
    model_cfg = task_cfg["model"]
    metric = task_cfg["selection_metric"]
    tuning_metric = (task_cfg.get("tuning") or {}).get("metric", metric)
    anomaly = (prep_cfg.get("anomaly") or {}).get("method", "none")
    validation = final_scores[f"validation_{metric}"]
    row = {"run": run, "task": task, "model": model_cfg["type"], "tuned": bool(study),
           "encoder": prep_cfg["encoder"], "scaler": prep_cfg["scaler"], "anomaly": anomaly,
           "transform": prep_cfg.get("numeric_transform", "none"),
           "imputer": imputer_label(prep_cfg),
           "preprocessing_hash": save_preprocessing_recipe(output.get("results_dir", "results"), prep_cfg),
           "params": str(model_cfg.get("params")), "tuned_params": str(study.best_params) if study else "",
           "metric": metric, "tuning_metric": tuning_metric if study else "",
           "threshold": task_cfg.get("threshold", 0.5) if task == "classification" else None,
           "mean": validation.mean(), "std": validation.std(ddof=1),
           "untuned": untuned, "floor": floor,
           **({"untuned_threshold": initial_threshold} if task == "classification" else {}),
           **{f"fold_{i}": score for i, score in enumerate(validation, start=1)}}
    protocol = task_cfg.get("experiment_protocol")
    if protocol is not None:
        row["protocol"] = protocol
    runs = save_scores(output.get("scoreboard", "results/runs.csv"), row)
    for column in ("imputer", "preprocessing_hash"):          # runs saved before the column existed
        if column in runs:
            runs[column] = runs[column].fillna("-")
    comparable = runs[(runs["task"] == task) & (runs["metric"] == metric)]
    if protocol is not None:
        comparable = comparable[comparable["protocol"] == protocol]
    board = (comparable
             .assign(anomaly=lambda r: r["anomaly"].fillna("none"))     # runs saved before the column existed
             .sort_values("mean", ascending=not higher)
             .reindex(columns=["run", "model", "tuned", "encoder", "scaler", "transform", "anomaly", "imputer",
                       "preprocessing_hash", "mean", "std", "untuned", "floor"])
             .rename(columns={"mean": metric}).head(10)
             .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nScoreboard ({task}, best first)\n{board}")
    return f"\nScoreboard ({task}, best first):\n{board}\n"


def build_frozen_config(config, study):
    """Make a replay configuration without mutating the delivery run."""
    frozen_config = deepcopy(config)
    # The holdout flags are options of this run, not of the frozen experiment:
    # scripts/finalize_classification.py requires both false.
    frozen_config["test_set"]["evaluate"] = frozen_config["test_set"]["refit_on_all_rows"] = False
    frozen_task = frozen_config["classification"]
    frozen_task["threshold_policy"]["mode"] = "fixed"
    frozen_task["tuning"]["enabled"] = False
    frozen_task["frozen_model_type"] = frozen_task["model"]["type"]
    frozen_task["frozen_params"] = study.best_params if study is not None else {}
    frozen_task["experiment_protocol"] = "projection_v2_frozen_deployment"
    return frozen_config


def archive_run(config, task, run, final_scores, study, *, experiment_config, nested_oof, fold_models):
    """Store the fold evidence, original settings and effective settings for this run."""
    output = config.get("output", {})
    model_cfg = config[task]["model"]
    run_dir = Path(output.get("results_dir", "results")) / f"{task}_{model_cfg['type']}_{run}"
    run_dir.mkdir(parents=True, exist_ok=True)
    final_scores.to_csv(run_dir / "fold_scores.csv")
    if nested_oof is not None:
        # The layout scripts/finalize_classification.py reads (the same as notebook 07's archive).
        from classification.selection import comparison_table
        kind = model_cfg["type"]
        nested_oof.to_csv(run_dir / f"{kind}_oof.csv", index=False)
        final_scores.to_csv(run_dir / f"{kind}_fold_scores.csv")
        comparison_table({kind: (final_scores, nested_oof, fold_models)}, reference=kind).to_csv(run_dir / "comparison.csv")
        for i, fold_model in enumerate(fold_models, start=1):
            save_pipeline(fold_model, run_dir / f"selected_fold_{i}.joblib")
        with open(run_dir / "experiment_config.yaml", "w", encoding="utf-8") as file:
            yaml.safe_dump(experiment_config, file, sort_keys=False)
        with open(run_dir / "frozen_config.yaml", "w", encoding="utf-8") as file:
            yaml.safe_dump(build_frozen_config(config, study), file, sort_keys=False)
    if study is not None:
        study.trials_dataframe().to_csv(run_dir / "final_optuna_trials.csv", index=False)
        with open(run_dir / "best_params.yaml", "w", encoding="utf-8") as file:
            yaml.safe_dump(study.best_params, file, sort_keys=False)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False)
    return run_dir


def save_delivery(config, task, run, data, final_model):
    """Reload the saved model, check batch and single-row predictions, and write both CSV paths."""
    task_cfg = config[task]
    model_cfg = task_cfg["model"]
    output = config.get("output", {})
    models_dir = Path(output.get("models_dir", "models"))
    model_path = save_pipeline(final_model, models_dir / f"{task}_{model_cfg['type']}_{run}.joblib")
    loaded = load_pipeline(model_path)
    predictions = loaded.predict(data["X_kaggle"])
    if not np.allclose(predictions, final_model.predict(data["X_kaggle"])):
        raise AssertionError("The reloaded pipeline predicts differently from the fitted one.")
    one_record = predict_new_records(data["kaggle_raw"].head(1), config, task, loaded, data["clientes"])
    if not np.allclose(one_record, predictions[:1]):
        raise AssertionError("A single raw record is not predicted like the same row of test.csv.")
    predictions_dir = Path(output.get("predictions_dir", "results/predictions"))
    if task == "classification":
        predictions_path = predictions_dir / f"submission_{model_cfg['type']}_{run}.csv"
        if not config["data"].get("sample_submission_path"):
            raise ValueError("classification requires data.sample_submission_path")
    else:
        predictions_path = predictions_dir / f"regression_{model_cfg['type']}_{run}.csv"
    prediction_table = save_predictions(predictions_path, data["extras_kaggle"][config["data"]["id_column"]], predictions,
                     config["data"]["submission_id_column"], task_cfg["target"],
                     config["data"]["sample_submission_path"])
    # Keep backwards-compatible latest paths as well as immutable run-specific files.
    # regression.csv is the predicted-returners spend file written by main() (regression-modelling)
    copy2(predictions_path, predictions_dir / ("classification.csv" if task == "classification"
                                               else "regression_all_purchases.csv"))
    copy2(model_path, models_dir / f"{task}_pipeline.joblib")
    if task == "classification":
        copy2(predictions_path, predictions_dir / "submission.csv")
    saved = (f"Saved {model_path} (reloaded: identical predictions) and {len(predictions)} test.csv "
             f"predictions to {predictions_path}")
    if task == "classification":
        saved += f"\nKaggle upload: {predictions_dir / 'submission.csv'}"
    return prediction_table, saved
