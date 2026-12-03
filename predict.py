"""Predict purchases from a CSV with the models saved by main.py."""
import argparse
from pathlib import Path

import pandas as pd

from main import load_config
from src.cleaning import prepare_table
from src.data import load_data, standardize_columns
from src.pipeline import load_pipeline
from src.results import save_conditional_spend, save_predictions
from src.tasks import TASKS, get_task


def predict(raw, config, models, clientes):
    """Return one prediction per input purchase in its original order."""
    schema, data = config["schema"], config["data"]
    names = standardize_columns(raw.head(0), config["diagnostics"]["column_renames"]).columns
    missing = set(schema["required_columns"]) - set(data["target_columns"]) - set(names)
    if missing:
        raise ValueError(f"Missing purchase columns: {', '.join(sorted(missing))}")
    table, _ = prepare_table(raw, config, clientes)
    if len(table) != len(raw):
        raise ValueError("Prediction must keep every input purchase.")
    result = pd.DataFrame({data["submission_id_column"]: table[data["id_column"]].to_numpy()})
    for task, model in models.items():
        package = get_task(task)
        X, _, _ = package.preprocessing.prepare_features(table, config)
        if task == "classification":
            result["repeat_probability"] = model.predict_proba(X)[:, 1]
            result[config[task]["target"]] = model.predict(X).astype("int8")
        else:
            result[config[task]["target"]] = package.evaluate.predict_for_report(model, X)
    if "classification" in models and "regression" in models:
        # E[spend] = P(return) * E[spend | return] when non-returners spend zero.
        result["expected_spend_eur"] = result["repeat_probability"] * result[config["regression"]["target"]]
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="CSV with the purchase columns of test.csv")
    parser.add_argument("output", nargs="?", default="predictions.csv")
    parser.add_argument("--task", choices=[*TASKS, "both"], default="both")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--single", action="store_true", help="Require one purchase and print both predictions.")
    parser.add_argument("--submissions-dir", type=Path,
                        help="Also write the Kaggle classification file and the filtered regression file.")
    args = parser.parse_args(argv)
    if (args.single or args.submissions_dir) and args.task != "both":
        parser.error("--single and --submissions-dir require both models.")

    config = load_config(args.config)
    models_dir = Path(config.get("output", {}).get("models_dir", "models"))
    tokens = config["diagnostics"].get("placeholder_tokens")
    tasks = list(TASKS) if args.task == "both" else [args.task]
    try:
        raw = load_data(args.input, tokens)
        if raw.empty or (args.single and len(raw) != 1):
            raise ValueError("Provide exactly one input purchase with --single." if args.single
                             else "Provide at least one purchase.")
        clients = load_data(config["data"]["clientes_path"], tokens)
        models = {task: load_pipeline(models_dir / f"{task}_pipeline.joblib") for task in tasks}
        result = predict(raw, config, models, clients)
        if args.submissions_dir:
            id_col = config["data"]["submission_id_column"]
            return_col, spend_col = config["classification"]["target"], config["regression"]["target"]
            classification = save_predictions(
                args.submissions_dir / "classification.csv", result[id_col], result[return_col], id_col, return_col,
                config["data"]["sample_submission_path"],
            )
            save_conditional_spend(args.submissions_dir / "regression.csv", classification, result,
                                   id_col, return_col, spend_col)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Prediction failed: {error}\n")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    if args.single:
        print(result.to_string(index=False))
    print(f"Saved {len(result)} row(s) to {output}")


if __name__ == "__main__":
    main()
