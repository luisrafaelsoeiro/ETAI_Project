"""Read the recorded development checks without fitting models."""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("docs/experiments/history_recovery")
ARMS = ["current", "identities", "extended", "rhythm", "both"]


def fold_scores(df, metric):
    if df.duplicated(["model", "fold", "arm", "seed"]).any():
        raise ValueError("Repeated model, fold, arm and seed")
    if set(df.fold) != set(range(1, 6)):
        raise ValueError("Expected five validation folds")
    means = df.groupby(["model", "fold", "arm"])[metric].mean().unstack()
    if means.isna().any().any():
        raise ValueError("Incomplete comparison")
    return means


def report():
    masked = pd.read_csv(OUT / "mask_folds.csv")
    totals = masked.groupby(["task", "column", "group", "arm"])[
        ["n", "weight", "abs_error", "exact"]
    ].sum()
    assert np.allclose(
        totals.xs(("deducible", "identities"), level=("group", "arm")).abs_error,
        0,
        atol=0.01,
    )
    print("Masked amounts · pooled MAE in euros")
    print((totals.abs_error / totals.weight).unstack().round(2).to_string())
    study = pd.read_csv(OUT / "behaviour_folds.csv").assign(
        model="oblique_random_forest"
    )
    assert len(study) == 320
    orf = fold_scores(study, "f1").droplevel("model")
    for task, metric, expected in [
        ("classification", "f1", 4186),
        ("regression", "rmse", 2215),
    ]:
        counts = pd.read_csv(OUT / f"{task}_counts.csv")
        print(task, "· amounts filled before the default imputer")
        print(counts.groupby(["column", "arm"])[["gaps", "filled"]].sum().to_string())
        df = pd.read_csv(OUT / f"{task}_folds.csv")
        assert set(df.arm) == set(ARMS)
        for model, frame in df.groupby("model"):
            seeds = (
                {1, 2, 3, 42}
                if model in ("random_forest", "extra_trees", "oblique_random_forest")
                else {42}
            )
            assert set(frame.seed) == seeds and len(frame) == len(seeds) * 25
            assert (frame.groupby(["arm", "seed"]).validation.sum() == expected).all()
        scores = fold_scores(df, metric)
        if task == "classification":
            np.testing.assert_allclose(
                scores.loc["oblique_random_forest", ["current", "rhythm"]],
                orf[["current", "rhythm"]],
                rtol=0,
                atol=1e-10,
            )
        print(task, metric)
        print(scores[ARMS].groupby(level="model").mean().round(5).to_string())
    print("ORF purchase patterns · F1 and wins versus current")
    print(
        pd.DataFrame({"f1": orf.mean(), "wins": orf.gt(orf.current, axis=0).sum()})
        .round(5)
        .to_string()
    )


if __name__ == "__main__":
    report()
