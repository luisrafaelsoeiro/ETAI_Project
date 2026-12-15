"""Train and evaluate the purchase models. Run python main.py --help for options."""
import argparse
import warnings
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

from src.evaluate import greater_is_better, select_scoring, temporal_folds
from src.pipeline import imputer_label, prepare_task_data
from src.results import archive_run, record_scoreboard, save_conditional_spend, save_delivery, save_run
from src.tasks import TASKS, get_task
from src.training import select_pipeline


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


def _explain(config, data, run, run_dir, final_model, fit_description, dates, folds, result):
    """Explain a saved classifier. Each optional explanation can fail independently."""
    task_cfg = config["classification"]
    model_cfg = task_cfg["model"]
    metric = task_cfg["selection_metric"]
    prep_cfg, X_dev, y_dev = data["preprocessing_config"], data["X_dev"], data["y_dev"]
    nested_oof, oof, fold_models = result.nested_oof, result.oof, result.fold_models
    explain = task_cfg.get("explainability", {}).get("enabled", False)
    results_dir = config.get("output", {}).get("results_dir", "results")
    explained = ""
    explain_cfg = config.get("explain") or {}
    final_explanations = explain_cfg.get("enabled", False)
    explain_dir = Path(results_dir) / f"explain_{run}"
    oof_dir = run_dir / "explainability"
    if final_explanations:
        # The saved model (notebook 07, section 6). Each method that fails is listed in the report.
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
    return explained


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

    data = prepare_task_data(config, task)
    prep_cfg, X_dev, y_dev = data["preprocessing_config"], data["X_dev"], data["y_dev"]
    dates = data["extras_dev"][config["data"]["date_column"]]
    folds = temporal_folds(dates, config["cv"]["n_splits"], config["cv"]["gap_days"])
    summary = validation_summary(data)
    print(f"\n{'=' * 72}\n{task.upper()}  (target: {task_cfg['target']}, model: {model_cfg['type']}, "
          f"imputer: {imputer_label(prep_cfg)}, selection metric: {metric})\n{'=' * 72}\n{summary}")

    initial_threshold = task_cfg.get("threshold", 0.5) if task == "classification" else None
    result = select_pipeline(config, task, data, dates, folds, scoring, higher, explain)
    final_pipeline, study = result.pipeline, result.study
    report = summary + "\n\n" + result.report

    final_model = final_pipeline.fit(X_dev, y_dev)
    refit = (f"Final model: {model_cfg['type']} {'(tuned)' if study else '(default hyperparameters)'} "
             f"refit on all {len(X_dev)} development rows.")
    report += "\n" + refit + "\n"
    report += record_scoreboard(
        config, task, run, prep_cfg, result.scores, study, floor=result.floor, untuned=result.untuned,
        initial_threshold=initial_threshold, higher=higher)

    # Score the development fit before any optional delivery refit.
    if config["test_set"].get("evaluate", False):
        report_args = {"threshold": task_cfg.get("threshold", 0.5)} if task == "classification" else {}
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

    prediction_table, saved = save_delivery(config, task, run, data, final_model)
    run_dir = archive_run(
        config, task, run, result.scores, study, experiment_config=experiment_config,
        nested_oof=result.nested_oof, fold_models=result.fold_models)
    report += saved + "\n"

    results_dir = output.get("results_dir", "results")
    path = save_run(results_dir, run, task, config, report, imputer_label(prep_cfg))
    print(f"\n{refit}\n{saved}\nFull report: {path}")

    if task == "classification":
        explained = _explain(config, data, run, run_dir, final_model, fit_description, dates, folds, result)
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