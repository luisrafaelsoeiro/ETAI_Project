"""Report the fixed spend model on the historical holdout and explain its predictions.

Run after selecting the configuration: python -m regression.explain.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import yaml

from regression.evaluate import regression_metrics
from regression.model import build_model
from src.pipeline import build_pipeline, prepare_task_data


def explain(config, output):
    data = prepare_task_data(config, "regression")
    pipeline = build_pipeline(data["preprocessing_config"], build_model(config["regression"]["model"]))
    pipeline.fit(data["X_dev"], data["y_dev"])
    X, y = data["X_test"], data["y_test"].to_numpy()
    predictions = pipeline.predict(X)
    error = np.abs(predictions - y)
    cases = {"typical_error": int(np.argmin(np.abs(error - np.median(error)))),
             "largest_error": int(np.argmax(error))}
    rng = np.random.default_rng(42)
    sample = np.sort(rng.choice(len(X), size=min(128, len(X)), replace=False))
    rows = np.union1d(sample, list(cases.values()))
    transforms = pipeline[:-1]
    feature_names = transforms.get_feature_names_out()
    transformed = transforms.transform(X.iloc[rows])
    model = pipeline.named_steps["model"]

    def bounded(values):
        return np.maximum(model.predict(values), 0.0)

    if np.allclose(model.predict(transformed), bounded(transformed)):
        explanation = shap.TreeExplainer(model, feature_names=list(feature_names))(transformed)
        method = "TreeSHAP (values in EUR)"
    else:
        background = transforms.transform(data["X_dev"].sample(n=64, random_state=42))
        explainer = shap.Explainer(bounded, background, feature_names=list(feature_names),
                                  algorithm="permutation", seed=42)
        explanation = explainer(transformed)
        method = "Permutation SHAP of the bounded prediction (values in EUR)"
    reconstructed = np.asarray(explanation.base_values).ravel() + explanation.values.sum(axis=1)
    np.testing.assert_allclose(reconstructed, predictions[rows], rtol=1e-4, atol=1e-3)

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    indices = np.searchsorted(rows, sample)
    global_values = pd.Series(np.abs(explanation.values[indices]).mean(axis=0),
                              index=feature_names, name="mean_absolute_shap_eur").sort_values(ascending=False)
    global_values.to_csv(output / "shap_global.csv")
    local_values, local_cases = [], []
    for label, position in cases.items():
        i = np.searchsorted(rows, position)
        values = explanation.values[i]
        local_cases.append({"case": label, "actual_eur": float(y[position]),
                            "predicted_eur": float(predictions[position]),
                            "base_eur": float(np.asarray(explanation.base_values).ravel()[i]),
                            "absolute_error_eur": float(error[position])})
        local_values.extend({"case": label, "feature": feature, "shap_eur": float(value)}
                            for feature, value in zip(feature_names, values, strict=True))
    pd.DataFrame(local_values).to_csv(output / "shap_local.csv", index=False)
    pd.DataFrame(local_cases).to_csv(output / "shap_cases.csv", index=False)
    report = {"scope": "Previously observed temporal holdout, actual returners with observed spend",
              "n_rows": len(X), "model": config["regression"]["model"], "method": method,
              "global_rows": len(sample), "max_additivity_error_eur": float(np.abs(reconstructed - predictions[rows]).max()),
              "shap_version": shap.__version__, **regression_metrics(y, predictions)}
    (output / "historical_holdout.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8, 4))
    global_values.head(10).sort_values().rename(index=lambda n: n.split("__", 1)[-1]).plot.barh(ax=ax)
    ax.set(title="What the spend model relies on", xlabel="Mean absolute SHAP contribution (EUR)")
    fig.tight_layout()
    fig.savefig(output / "shap_global.png", dpi=150)
    plt.close(fig)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output", default="results/regression_experiment")
    args = parser.parse_args()
    explain(yaml.safe_load(Path(args.config).read_text(encoding="utf-8")), args.output)
