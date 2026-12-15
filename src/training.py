"""Evaluate the configured pipeline and select its development-set parameters."""
from dataclasses import dataclass

import pandas as pd
from optuna.study import Study
from sklearn.pipeline import Pipeline

from src.evaluate import cross_validate_pipeline, cross_validate_with_oof, cv_report, temporal_folds
from src.pipeline import build_pipeline, imputer_label
from src.tasks import get_task
from src.tuning import inner_temporal_folds, nested_cross_validate, nested_cv_report, tune_pipeline, tuning_report


@dataclass
class ValidationResult:
    """The selected pipeline, its validation evidence and the default scores for comparison."""
    pipeline: Pipeline
    scores: pd.DataFrame
    oof: pd.Series | pd.DataFrame
    fold_models: list
    floor: float
    untuned: float
    report: str
    study: Study | None = None
    nested_oof: pd.DataFrame | None = None


def evaluate_defaults(config, task, data, folds, scoring, higher, explain):
    """Compare the default model and the dummy on the same temporal folds."""
    package = get_task(task)
    task_cfg = config[task]
    model_cfg = task_cfg["model"]
    metrics, metric = task_cfg["metrics"], task_cfg["selection_metric"]
    prep_cfg, X_dev, y_dev = data["preprocessing_config"], data["X_dev"], data["y_dev"]
    fold_models = []
    if task == "classification":
        pipeline = package.model.build_configured_pipeline(
            prep_cfg, model_cfg, task_cfg, config["data"]["date_column"], config["cv"]["gap_days"])
    else:
        pipeline = build_pipeline(prep_cfg, package.model.build_model(model_cfg))
    dummy_cfg = ({"type": "dummy", "params": {"strategy": "constant", "constant": 1}}
                 if task == "classification" else next(m for m in task_cfg["candidate_models"] if m["type"] == "dummy"))
    floor_scores = cross_validate_pipeline(build_pipeline(prep_cfg, package.model.build_model(dummy_cfg)),
                                           X_dev, y_dev, folds, {metric: scoring[metric]})
    # Keep the fitted fold models only when the explanations need them.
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
    report = (f"Encoder: {prep_cfg['encoder']}   scaler: {prep_cfg['scaler']}   anomaly score: {anomaly}   "
               f"numeric imputer: {imputer_label(prep_cfg)}\n"
               f"Imputation settings: {prep_cfg['imputation']}\n"
               f"Hyperparameters from config.yaml: {model_cfg.get('params')}\n\n"
               + cv_report(fold_scores, metrics, metric, "Temporal cross-validation (default hyperparameters)", higher)
               + f"\n\nNo-model floor (dummy, same folds): {metric} = {floor:.4f}")
    return ValidationResult(pipeline, fold_scores, oof, fold_models, floor, untuned, report)


def _select_classifier(result, config, data, dates, folds, scoring):
    """Use notebook 07's nested protocol. Only update the private task configuration."""
    task_cfg = config["classification"]
    metric = task_cfg["selection_metric"]
    X_dev, y_dev = data["X_dev"], data["y_dev"]
    pipeline = result.pipeline
    tuning = task_cfg.get("tuning") or {}
    tuning_metric = tuning.get("metric", metric)
    threshold_mode = task_cfg.get("threshold_policy", {}).get("mode", "fixed")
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
    result.report += ("\nNested temporal cross-validation (tuning inside each outer fold; threshold policy "
               f"{threshold_mode}); fold-specific decisions:\n" + final_scores.to_string()
               + f"\nFinal threshold: {threshold} {threshold_info or '(fixed in config.yaml)'}\n"
               + (tuning_report(study, final_scores, scoring, tuning_metric) + "\n" if study is not None else ""))
    result.pipeline, result.scores, result.study = final_pipeline, final_scores, study
    result.nested_oof, result.fold_models = nested_oof, fold_models


def _tune_regressor(result, config, data, dates, folds, scoring, higher):
    """Fit the inner searches and keep the predictions from the outer folds."""
    task = "regression"
    package = get_task(task)
    task_cfg = config[task]
    model_cfg = task_cfg["model"]
    metrics, metric = task_cfg["metrics"], task_cfg["selection_metric"]
    X_dev, y_dev = data["X_dev"], data["y_dev"]
    pipeline = result.pipeline
    tuning = task_cfg.get("tuning") or {}
    tuning_metric = tuning.get("metric", metric)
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
        result.report += f"\nShared minimum inner training rows: {min_inner}; eligible inner folds per outer fold: {counts}\n"
    print(f"Tuning ({nested_trials} trials per outer fold, {n_trials} final trials, "
          "nested temporal CV) ... this takes a while", flush=True)
    nested_result = nested_cross_validate(
        pipeline, X_dev, y_dev, dates, folds, inner_splits, gap, scoring, tuning_metric, search_space,
        nested_trials, seed, package.evaluate.predict_for_report, min_inner_train_rows=min_inner, keep_models=False)
    final_scores, oof = nested_result[:2]
    final_pipeline, study = tune_pipeline(pipeline, X_dev, y_dev, inner_plan,
                                          scoring[tuning_metric], search_space, n_trials, seed)
    print(f"  nested CV {metric} = {final_scores[f'validation_{metric}'].mean():.4f} ± "
          f"{final_scores[f'validation_{metric}'].std(ddof=1):.4f}   (honest estimate of the tuned model)")
    print(f"  chosen: {study.best_params}")
    result.report += ("\n\n" + cv_report(final_scores, metrics, metric, "Nested cross-validation (tuning, honest estimate)", higher)
               + "\n\n" + nested_cv_report(final_scores, metrics)
               + "\n\n" + tuning_report(study, final_scores, scoring, tuning_metric))
    result.pipeline, result.scores, result.study = final_pipeline, final_scores, study
    result.oof = oof


def select_pipeline(config, task, data, dates, folds, scoring, higher, explain):
    """Compare defaults, optionally tune, and report predictions made outside training."""
    result = evaluate_defaults(config, task, data, folds, scoring, higher, explain)
    task_cfg = config[task]
    tune = (task_cfg.get("tuning") or {}).get("enabled", False)
    if task_cfg["model"]["type"] != "dummy":
        if task == "classification":
            if tune or task_cfg.get("threshold_policy", {}).get("mode", "fixed") != "fixed":
                _select_classifier(result, config, data, dates, folds, scoring)
        elif tune:
            _tune_regressor(result, config, data, dates, folds, scoring, higher)

    final_scores, nested_oof = result.scores, result.nested_oof
    metrics = task_cfg["metrics"]
    for name in metrics:
        print(f"  {name:<10s} {final_scores[f'validation_{name}'].mean():.4f} ± "
              f"{final_scores[f'validation_{name}'].std(ddof=1):.4f}")
    report_args = {"threshold": task_cfg.get("threshold", 0.5)} if task == "classification" else {}
    if nested_oof is not None:
        from sklearn.metrics import classification_report
        result.report += "\nNested OOF decisions (each fold uses its own threshold):\n" + classification_report(nested_oof.y, nested_oof.prediction, zero_division=0)
    else:
        result.report += "\n\n" + get_task(task).evaluate.oof_report(data["y_dev"], result.oof, **report_args)
    return result
