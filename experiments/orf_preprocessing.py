"""Replay the five preprocessing alternatives discussed in notebooks 05, 06 and 09.

Run from the root with python -m experiments.orf_preprocessing. Hold the
forest parameters chosen inside each training fold fixed. This measures
sensitivity to one change at a time, without retuning the alternatives.
"""
from ast import literal_eval
from pathlib import Path

import pandas as pd
import yaml
from sklearn.metrics import f1_score

from classification.model import build_configured_pipeline, resolve_model_config
from src.evaluate import temporal_folds
from src.pipeline import prepare_task_data


def main():
    config = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    task = config["classification"]
    data = prepare_task_data(config, "classification")
    X, y = data["X_dev"], data["y_dev"]
    recipe = data["preprocessing_config"]
    date = config["data"]["date_column"]
    cv = config["cv"]
    folds = temporal_folds(data["extras_dev"][date], cv["n_splits"], cv["gap_days"])
    folder = Path("docs/experiments")
    archive = folder / "gap_bounds_20261213" / "orf_calendar_seed42_per_fold.csv"
    saved = pd.read_csv(archive).query("policy == 'fixed_0.5'").set_index("fold")
    changes = {
        "configured": {},
        "count": {"encoder": "count"},
        "robust": {"scaler": "robust"},
        "kbest_15": {"selection": {"method": "kbest", "k": 15}},
        "forest_median": {"selection": {"method": "forest", "threshold": "median"}},
        "knn_5": {"imputation": {**recipe["imputation"], "numeric_strategy": "knn", "n_neighbors": 5}},
    }
    scores = []
    for fold, (train, valid) in enumerate(folds, 1):
        params = literal_eval(saved.at[fold, "best_params"])
        row = {"fold": fold}
        for name, updates in changes.items():
            pipe = build_configured_pipeline({**recipe, **updates}, resolve_model_config(task),
                                             task, date, cv["gap_days"])
            pipe.set_params(**params).fit(X.iloc[train], y.iloc[train])
            row[name] = f1_score(y.iloc[valid], pipe.predict(X.iloc[valid]))
        scores.append(row)
        print(row, flush=True)

    table = pd.DataFrame(scores).set_index("fold")
    print(table.mean().rename("mean F1"))
    output = Path("results/orf_preprocessing_f1.csv")
    output.parent.mkdir(exist_ok=True)
    table.to_csv(output)
    reference = pd.read_csv(folder / output.name, index_col="fold")
    pd.testing.assert_frame_equal(table, reference, rtol=0, atol=1e-10)


if __name__ == "__main__":
    main()
