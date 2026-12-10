"""
Does learning the decision threshold improve F1 (the Kaggle metric)? A nested comparison of
the policies in config.yaml -> classification.threshold_policy_candidates, for the configured
classifier, recipe and tuning, on the development set only (the locked test is never read).

    python -m classification.threshold_experiment [--config config.yaml]
                                                  [--out docs/experiments/threshold_policies]

Writes per_fold.csv (one row per fold and policy), summary.csv (mean and pooled F1, paired
comparison against the first policy with the Nadeau-Bengio corrected p-value) and
settings.yaml (what was compared). See `classification.selection.compare_threshold_policies`.
"""
import argparse
from copy import deepcopy
from pathlib import Path

import pandas as pd
import yaml

from classification import model as cm
from classification.selection import compare_threshold_policies, threshold_policy_summary
from src.evaluate import temporal_folds
from src.pipeline import prepare_task_data


def run(config: dict, out: Path) -> pd.DataFrame:
    config = deepcopy(config)
    task = config["classification"]
    task["model"] = cm.resolve_model_config(task)
    policies = task.get("threshold_policy_candidates") or {}
    if len(policies) < 2:
        raise ValueError("classification.threshold_policy_candidates needs at least two policies to compare.")
    data = prepare_task_data(config, "classification")
    date, gap = config["data"]["date_column"], config["cv"]["gap_days"]
    dates = data["extras_dev"][date]
    folds = temporal_folds(dates, config["cv"]["n_splits"], gap)
    pipeline = cm.build_configured_pipeline(data["preprocessing_config"], task["model"], task, date, gap)
    per_fold = compare_threshold_policies(pipeline, data["X_dev"], data["y_dev"], dates, folds, task, gap, policies)
    reference = next(iter(policies))
    summary = threshold_policy_summary(per_fold, reference)
    out.mkdir(parents=True, exist_ok=True)
    per_fold.to_csv(out / "per_fold.csv", index=False)
    summary.to_csv(out / "summary.csv")
    settings = {"model": task["model"], "preprocessing": task.get("preprocessing"),
                "tuning": {k: task["tuning"].get(k) for k in ("enabled", "metric", "nested_n_trials", "inner_splits",
                                                               "min_inner_train_rows", "random_state")},
                "policies": policies, "reference": reference,
                "development_rows": len(data["X_dev"]), "folds": len(folds), "gap_days": gap}
    (out / "settings.yaml").write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--out", type=Path, default=Path("docs/experiments/threshold_policies"))
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as file:
        config = yaml.safe_load(file)
    summary = run(config, args.out)
    print(summary.to_string(float_format=lambda v: f"{v:.4f}"))
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
