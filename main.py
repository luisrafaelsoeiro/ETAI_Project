"""
Entry point of the pipeline, for both tasks.

Run with:
    python main.py                          # classification, then regression
    python main.py --task classification    # or: --task regression

Workflow, per task (every choice comes from config.yaml):
    load (placeholder tokens -> NaN) -> validate (schema, customer ids) -> clean (stateless rules,
    customer-table join) -> training-row decisions -> (X, y, extras) -> lock the temporal test set
    -> no-model floor and temporal cross-validation of the configured pipeline (every metric)
    -> optional Optuna tuning with nested cross-validation (on the selection metric)
    -> out-of-fold report -> refit the selected pipeline on all development rows
    -> scoreboard row -> optional historical holdout report (only when test_set.evaluate is true)
    -> save the fitted pipeline, reload it and check it -> predictions for test.csv -> run report
    -> (classification) optional explanations: of the final model (explain.enabled) and OOF
       (classification.explainability.enabled). They run last; a failure only warns.
"""
import argparse
import warnings
from copy import deepcopy
from shutil import copy2
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.evaluate import (
    cross_validate_pipeline, cross_validate_with_oof, cv_report, greater_is_better, select_scoring, temporal_folds,
)
from src.pipeline import (
    build_pipeline, imputer_label, load_pipeline, predict_new_records, prepare_task_data, save_pipeline,
)
from src.results import save_conditional_spend, save_predictions, save_preprocessing_recipe, save_run, save_scores
from src.tasks import TASKS, get_task
from src.tuning import inner_temporal_folds, nested_cross_validate, nested_cv_report, tune_pipeline, tuning_report


TESTED_PYTHON = (3, 12)                        # requirements.txt / requirements-lock.txt


def check_python_version(tested=TESTED_PYTHON) -> bool:
    """Warns (never stops) when Python's minor version is not the one the pinned libraries
    were tested on. Returns True when it matches."""
    import sys
    if sys.version_info[:2] == tuple(tested):
        return True
    warnings.warn(f"Python {sys.version_info.major}.{sys.version_info.minor} is running; the pinned "
                  f"libraries were tested on Python {tested[0]}.{tested[1]}.", RuntimeWarning)
    return False


def load_config(path: str = "config.yaml") -> dict:
    """Load the project configuration."""
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def validation_summary(data: dict) -> str:
    """One paragraph on what loading, validation and cleaning found."""
    reports = data["reports"]
    placeholders = reports["placeholders"].groupby("placeholder")["count"].sum().to_dict()
    schema = reports["train_cleaning"]
    schema = schema[schema["step"].str.startswith("schema")]
    flagged = ", ".join(f"{r.column} {r.values}" for r in schema.itertuples()) or "none"
    removed = ", ".join(f"{r.rule} {r.rows_removed}" for r in reports["training_rows"].itertuples())
    empty_months = ", ".join(f"{r.file} {r.months_without_purchases}"
                             for r in reports["months_without_purchases"].itertuples())
    return (f"Placeholders in train.csv: {placeholders}\n"
            f"Schema validation: {int(schema['values'].sum())} values flagged ({flagged})\n"
            f"customer_id validation: {int(reports['customer_ids']['rows'].sum())} problems\n"
            f"Training rows removed: {removed}\n"
            f"Months without purchases: {empty_months}\n"
            f"Development rows: {len(data['X_dev'])}   historical holdout rows: {len(data['X_test'])}   "
            f"test.csv rows: {len(data['X_kaggle'])}")


def run_task(config: dict, task: str, run: str) -> pd.DataFrame:
    experiment_config = config                     # as loaded: archived for scripts/finalize_classification.py
    task_cfg, package = config[task], get_task(task)
    if task == "classification":
        # Work on a private configuration snapshot; reports include effective defaults.
        config = deepcopy(config)
        task_cfg = config[task]
        task_cfg["model"] = package.model.resolve_model_config(task_cfg)
    model_cfg = task_cfg["model"]
    if task == "classification" and config["test_set"].get("evaluate", False):
        if task_cfg.get("tuning", {}).get("enabled", False) or task_cfg.get("threshold_policy", {}).get("mode", "fixed") != "fixed":
            raise ValueError("Freeze hyperparameters and threshold before evaluating the locked test.")
    metrics, metric = task_cfg["metrics"], task_cfg["selection_metric"]
    if metric not in metrics:
        raise ValueError(f"{task}.selection_metric '{metric}' must be one of {task}.metrics: {metrics}")
    scoring = select_scoring(package.evaluate.SCORING, metrics)
    higher = greater_is_better(scoring[metric])
    output = config.get("output", {})
    explain = task == "classification" and task_cfg.get("explainability", {}).get("enabled", False)
    fold_models = []

    # 1. Load, validate, clean, lock the test set -----------------------------------------
    data = prepare_task_data(config, task)
    prep_cfg, X_dev, y_dev = data["preprocessing_config"], data["X_dev"], data["y_dev"]
    dates = data["extras_dev"][config["data"]["date_column"]]
    folds = temporal_folds(dates, config["cv"]["n_splits"], config["cv"]["gap_days"])
    summary = validation_summary(data)
    print(f"\n{'=' * 72}\n{task.upper()}  (target: {task_cfg['target']}, model: {model_cfg['type']}, "
          f"imputer: {imputer_label(prep_cfg)}, selection metric: {metric})\n{'=' * 72}\n{summary}")
    report = summary + "\n\n"

    # 2. No-model floor and default cross-validation ---------------------------------------
    if task == "classification":
        pipeline = package.model.build_configured_pipeline(
            prep_cfg, model_cfg, task_cfg, config["data"]["date_column"], config["cv"]["gap_days"])
    else:
        pipeline = build_pipeline(prep_cfg, package.model.build_model(model_cfg))
    dummy_cfg = ({"type": "dummy", "params": {"strategy": "constant", "constant": 1}}
                 if task == "classification" else next(m for m in task_cfg["candidate_models"] if m["type"] == "dummy"))
    floor_scores = cross_validate_pipeline(build_pipeline(prep_cfg, package.model.build_model(dummy_cfg)),
                                           X_dev, y_dev, folds, {metric: scoring[metric]})
    initial_threshold = task_cfg.get("threshold", 0.5) if task == "classification" else None
    # Retain exact original estimators only when needed; never reconstruct for XAI.
    retain_default = explain and (model_cfg["type"] == "dummy" or (
        not task_cfg.get("tuning", {}).get("enabled", False) and
        task_cfg.get("threshold_policy", {}).get("mode", "fixed") == "fixed"))
    cv_result = cross_validate_with_oof(pipeline, X_dev, y_dev, folds, scoring,
                                               package.evaluate.predict_for_report, keep_models=retain_default)
    fold_scores, oof = cv_result[:2]
    if retain_default:
        fold_models = cv_result[2]
    floor = floor_scores[f"validation_{metric}"].mean()
    untuned = fold_scores[f"validation_{metric}"].mean()
    print(f"\nTemporal CV ({len(folds)} folds), default hyperparameters and configured threshold:  {metric} = {untuned:.4f} "
          f"± {fold_scores[f'validation_{metric}'].std(ddof=1):.4f}   (no-model floor: {floor:.4f})")
    anomaly = (prep_cfg.get("anomaly") or {}).get("method", "none")
    report += (f"Encoder: {prep_cfg['encoder']}   scaler: {prep_cfg['scaler']}   anomaly score: {anomaly}   "
               f"numeric imputer: {imputer_label(prep_cfg)}\n"
               f"Imputation settings: {prep_cfg['imputation']}\n"
               f"Hyperparameters from config.yaml: {model_cfg.get('params')}\n\n"
               + cv_report(fold_scores, metrics, metric, "Temporal cross-validation (default hyperparameters)", higher)
               + f"\n\nNo-model floor (dummy, same folds): {metric} = {floor:.4f}")
    final_pipeline, final_scores, study = pipeline, fold_scores, None

    # 3. Optional Optuna tuning with nested cross-validation -------------------------------
    tuning = task_cfg.get("tuning") or {}
    tuning_metric = tuning.get("metric", metric)
    nested_oof = None
    threshold_mode = task_cfg.get("threshold_policy", {}).get("mode", "fixed")
    # Classification with tuning or a learned threshold: the nested protocol of notebook 07
    # (`evaluate_candidate`), which also writes the frozen archive scripts/finalize_classification.py reads.
    if (task == "classification" and model_cfg["type"] != "dummy"
            and (threshold_mode != "fixed" or tuning.get("enabled", False))):
        if config["test_set"].get("evaluate", False):
            raise ValueError("Freeze model parameters and threshold before evaluating the locked test.")
        from classification.selection import evaluate_candidate, final_configuration
        final_scores, nested_oof, fold_models = evaluate_candidate(pipeline, X_dev, y_dev, dates, folds, task_cfg,
                                                                   config["cv"]["gap_days"], keep_models=True)
        final_pipeline, study, threshold, threshold_info = final_configuration(pipeline, X_dev, y_dev, dates, task_cfg, config["cv"]["gap_days"], nested_oof)
        task_cfg["threshold"] = threshold
        print(f"Nested temporal CV {metric} = {final_scores[f'validation_{metric}'].mean():.4f} ± "
              f"{final_scores[f'validation_{metric}'].std(ddof=1):.4f}   (honest estimate; threshold policy: {threshold_mode})")
        print(f"Final threshold: {threshold:.6f} {threshold_info or '(fixed in config.yaml)'}"
              + (f"; chosen: {study.best_params}" if study is not None else ""))
        report += ("\nNested temporal cross-validation (tuning inside each outer fold; threshold policy "
                   f"{threshold_mode}); fold-specific decisions:\n" + final_scores.to_string()
                   + f"\nFinal threshold: {threshold} {threshold_info or '(fixed in config.yaml)'}\n"
                   + (tuning_report(study, final_scores, scoring, tuning_metric) + "\n" if study is not None else ""))
    elif tuning.get("enabled", False) and model_cfg["type"] != "dummy":
        if tuning_metric not in scoring:
            raise ValueError(f"Tuning metric {tuning_metric!r} must be included in {task}.metrics.")
        search_space = (tuning.get("search_spaces") or {}).get(model_cfg["type"])
        if not search_space:
            raise ValueError(f"Tuning is enabled but {task}.tuning.search_spaces has no entry for "
                             f"'{model_cfg['type']}'. Add one, or set {task}.tuning.enabled: false.")
        n_trials, seed = tuning.get("n_trials", 30), tuning.get("random_state", 42)
        nested_trials = tuning.get("nested_n_trials", n_trials)
        inner_splits, gap = tuning.get("inner_splits", 3), config["cv"]["gap_days"]
        min_inner = tuning.get("min_inner_train_rows", 1)
        inner_plan = (inner_temporal_folds(dates, inner_splits, gap, min_inner)
                      if min_inner > 1 else temporal_folds(dates, inner_splits, gap))
        if min_inner > 1:
            counts = [len(inner_temporal_folds(dates.iloc[tr], inner_splits, gap, min_inner))
                      for tr, _ in folds]
            report += f"\nShared minimum inner training rows: {min_inner}; eligible inner folds per outer fold: {counts}\n"
        print(f"Tuning ({nested_trials} trials per outer fold, {n_trials} final trials, "
              "nested temporal CV) ... this takes a while", flush=True)
        nested_result = nested_cross_validate(
            pipeline, X_dev, y_dev, dates, folds, inner_splits, gap, scoring, tuning_metric, search_space,
            nested_trials, seed, package.evaluate.predict_for_report, min_inner_train_rows=min_inner, keep_models=explain)
        final_scores, oof = nested_result[:2]
        if explain:
            fold_models = nested_result[2]
        final_pipeline, study = tune_pipeline(pipeline, X_dev, y_dev, inner_plan,
                                              scoring[tuning_metric], search_space, n_trials, seed)
        print(f"  nested CV {metric} = {final_scores[f'validation_{metric}'].mean():.4f} ± "
              f"{final_scores[f'validation_{metric}'].std(ddof=1):.4f}   (honest estimate of the tuned model)")
        print(f"  chosen: {study.best_params}")
        report += ("\n\n" + cv_report(final_scores, metrics, metric, "Nested cross-validation (tuning, honest estimate)", higher)
                   + "\n\n" + nested_cv_report(final_scores, metrics)
                   + "\n\n" + tuning_report(study, final_scores, scoring, tuning_metric))

    for name in metrics:
        print(f"  {name:<10s} {final_scores[f'validation_{name}'].mean():.4f} ± "
              f"{final_scores[f'validation_{name}'].std(ddof=1):.4f}")
    report_args = {"threshold": task_cfg.get("threshold", 0.5)} if task == "classification" else {}
    if nested_oof is not None:
        from sklearn.metrics import classification_report
        report += "\nNested OOF decisions (each fold uses its own threshold):\n" + classification_report(nested_oof.y, nested_oof.prediction, zero_division=0)
    else:
        report += "\n\n" + package.evaluate.oof_report(y_dev, oof, **report_args)

    # 4. Refit on all development rows -----------------------------------------------------
    final_model = final_pipeline.fit(X_dev, y_dev)
    refit = (f"Final model: {model_cfg['type']} {'(tuned)' if study else '(default hyperparameters)'} "
             f"refit on all {len(X_dev)} development rows.")
    report += "\n" + refit + "\n"

    # 5. Scoreboard --------------------------------------------------------------------------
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
    report += f"\nScoreboard ({task}, best first):\n{board}\n"

    # 6. Historical holdout report for the chosen model ----------------------------------
    if config["test_set"].get("evaluate", False):
        holdout = package.evaluate.holdout_report(
            data["y_test"], package.evaluate.predict_for_report(final_model, data["X_test"]), **report_args)
        print("\n" + holdout)
        report += "\n" + holdout
    fit_description = f"{model_cfg['type']}, development refit on {len(X_dev)} rows"
    if config["test_set"].get("refit_on_all_rows", False):
        final_model = final_pipeline.fit(data["X_labelled"], data["y_labelled"])
        fit_description = (f"{model_cfg['type']}, delivery refit on {len(data['X_labelled'])} labelled rows "
                           "(gap included)")
        refit = f"Delivery refit on all {len(data['X_labelled'])} eligible labelled rows, including the gap."
        report += refit + "\n"

    # 7. Save the fitted pipeline, reload it, predict test.csv -----------------------------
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
        frozen_config = deepcopy(config)
        # The holdout flags are options of this run, not of the frozen experiment:
        # scripts/finalize_classification.py requires both false.
        frozen_config["test_set"]["evaluate"] = frozen_config["test_set"]["refit_on_all_rows"] = False
        frozen_task = frozen_config["classification"]
        frozen_task["threshold_policy"]["mode"] = "fixed"
        frozen_task["tuning"]["enabled"] = False
        frozen_task["frozen_model_type"] = model_cfg["type"]
        frozen_task["frozen_params"] = study.best_params if study is not None else {}
        frozen_task["experiment_protocol"] = "projection_v2_frozen_deployment"
        with open(run_dir / "frozen_config.yaml", "w", encoding="utf-8") as file:
            yaml.safe_dump(frozen_config, file, sort_keys=False)
    if study is not None:
        study.trials_dataframe().to_csv(run_dir / "final_optuna_trials.csv", index=False)
        with open(run_dir / "best_params.yaml", "w", encoding="utf-8") as file:
            yaml.safe_dump(study.best_params, file, sort_keys=False)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False)
    saved = (f"Saved {model_path} (reloaded: identical predictions) and {len(predictions)} test.csv "
             f"predictions to {predictions_path}")
    if task == "classification":
        saved += f"\nKaggle upload: {predictions_dir / 'submission.csv'}"
    report += saved + "\n"

    # 8. Run report -------------------------------------------------------------------------
    results_dir = output.get("results_dir", "results")
    path = save_run(results_dir, run, task, config, report, imputer_label(prep_cfg))
    print(f"\n{refit}\n{saved}\nFull report: {path}")

    # 9. Optional explanations. They run after the model, the predictions and the report are
    # saved, and a failure only warns: it never costs the model, the CSV or the next task.
    explained = ""
    explain_cfg = config.get("explain") or {}
    final_explanations = task == "classification" and explain_cfg.get("enabled", False)
    explain_dir = Path(results_dir) / f"explain_{run}"
    oof_dir = run_dir / "explainability"
    if final_explanations:
        # The saved model (notebook 14). Each method that fails is listed in the report.
        try:
            from src.explain import explain_final_model
            explained += explain_final_model(final_model, X_dev, y_dev, folds,
                                             data["extras_dev"][config["data"]["id_column"]],
                                             explain_cfg, prep_cfg, metric, explain_dir, fit_description,
                                             str(oof_dir) if explain else None)
        except Exception as exc:                       # e.g. a missing plotting library
            warnings.warn(f"Final-model explanations failed ({type(exc).__name__}: {exc}).", RuntimeWarning)
            explained += f"\nFinal-model explanations FAILED ({type(exc).__name__}: {exc}).\n"
        print(explained)
    if explain:
        # Development-only OOF explanations of the original fold models.
        try:
            from classification.automated_explainability import archive_and_explain, fixed_oof_table
            explain_oof = nested_oof if nested_oof is not None else fixed_oof_table(
                oof, y_dev, dates, folds, fold_models)
            archive_and_explain(run_dir, X_dev, y_dev, dates, folds, fold_models,
                                explain_oof, task_cfg["explainability"], model_cfg["type"],
                                str(explain_dir) if final_explanations else None)
            line = f"OOF explanations (development fold models, validation rows): {oof_dir}"
        except Exception as exc:                       # optional: never stops the run
            warnings.warn(f"OOF explainability failed ({type(exc).__name__}: {exc}); the model, "
                          "predictions and report were saved before it.", RuntimeWarning)
            line = (f"OOF explanations FAILED ({type(exc).__name__}: {exc}); "
                    f"see {oof_dir / 'status.json'}")
        print(line, flush=True)
        explained += "\n" + line + "\n"
    if explained:
        save_run(results_dir, run, task, config, report + explained, imputer_label(prep_cfg))
    return prediction_table


def main():
    parser = argparse.ArgumentParser(description="ETAI customer repurchase & spend pipeline")
    parser.add_argument("--task", choices=[*TASKS, "both"], default="both")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--refit-on-all-rows", action="store_true",
                        help="After development evaluation, refit on all eligible labelled rows for delivery.")
    args = parser.parse_args()
    check_python_version()

    config = load_config(args.config)
    if args.refit_on_all_rows:
        config["test_set"]["refit_on_all_rows"] = True
    run = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    tasks = list(TASKS) if args.task == "both" else [args.task]
    predictions = {task: run_task(config, task, run) for task in tasks}
    if args.task == "both":
        path = Path(config.get("output", {}).get("predictions_dir", "results/predictions")) / "regression.csv"
        result = save_conditional_spend(path, predictions["classification"], predictions["regression"],
                                        config["data"]["submission_id_column"],
                                        config["classification"]["target"], config["regression"]["target"])
        print(f"Saved spend for {len(result)} predicted returners to {path}")


if __name__ == "__main__":
    main()