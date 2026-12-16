"""
Compare two runs of experiments.nested_grid (the preliminary 486-candidate grid and the main
729-candidate grid with learning rate 0.04). Run from the repository root after both runs:

    python -m experiments.nested_grid_compare

Checks that the candidates shared by both grids have identical inner scores (same data,
code, config and splits), then writes the before/after tables next to the new run.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["outer_fold", "max_depth", "max_iter", "min_samples_leaf", "learning_rate", "l2_regularization", "weight"]
PARAMS = KEYS[1:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", default="docs/experiments/nested_grid/preliminary_486")
    parser.add_argument("--after", default="docs/experiments/nested_grid")
    args = parser.parse_args()
    before, after = ROOT / args.before, ROOT / args.after

    info_b = json.loads((before / "run_info.json").read_text(encoding="utf-8"))
    info_a = json.loads((after / "run_info.json").read_text(encoding="utf-8"))
    for key in ["commit", "config_sha256", "dev_rows", "outer_folds", "inner_splits_used", "gap_days", "sklearn"]:
        assert info_b[key] == info_a[key], key

    grid_b = pd.read_csv(before / "inner_grid_scores.csv")
    grid_a = pd.read_csv(after / "inner_grid_scores.csv")
    shared = grid_b.merge(grid_a, on=KEYS, suffixes=("_before", "_after"))
    assert len(shared) == len(grid_b) == 5 * 486
    max_diff = float(np.abs(shared.inner_rmse_before - shared.inner_rmse_after).max())
    assert max_diff < 1e-9, max_diff
    assert grid_a.groupby("outer_fold").size().eq(729).all()

    sel_b = pd.read_csv(before / "selected_per_fold.csv").set_index("outer_fold")
    sel_a = pd.read_csv(after / "selected_per_fold.csv").set_index("outer_fold")
    winners = pd.concat({"486": sel_b[PARAMS + ["inner_rmse"]], "729": sel_a[PARAMS + ["inner_rmse"]]}, axis=1)
    winners[("change", "same_winner")] = [
        all(np.isclose(sel_b.loc[f, p], sel_a.loc[f, p]) for p in PARAMS) for f in sel_a.index]
    winners.to_csv(after / "compare_winners.csv")

    distance = sel_a[["inner_rmse", "inner_rmse_current", "inner_rmse_depth2", "winner_minus_current_eur",
                      "winner_minus_depth2_eur", "current_rank", "depth2_rank", "candidates"]]
    distance.to_csv(after / "compare_inner_distance.csv")

    outer_b = pd.read_csv(before / "outer_fold_scores.csv")
    outer_a = pd.read_csv(after / "outer_fold_scores.csv")
    fixed = outer_a.query("variant != 'nested'").merge(
        outer_b.query("variant != 'nested'"), on=["variant", "outer_fold"], suffixes=("", "_b"))
    assert np.allclose(fixed.validation_rmse, fixed.validation_rmse_b)
    outer = pd.concat([outer_b.query("variant == 'nested'").assign(variant="nested_486"),
                       outer_a.assign(variant=outer_a.variant.replace({"nested": "nested_729"}))])
    outer.to_csv(after / "compare_outer_fold_scores.csv", index=False)
    cols = ["train_rmse", "validation_rmse", "rmse_gap", "train_mae", "validation_mae", "mae_gap",
            "train_r2", "validation_r2", "r2_gap"]
    summary = outer.groupby("variant", sort=False)[cols].mean()
    rmse = outer.pivot(index="outer_fold", columns="variant", values="validation_rmse")
    for ref in ["current", "depth2", "rule"]:
        summary[f"folds_lower_rmse_than_{ref}"] = [int((rmse[v] < rmse[ref]).sum()) for v in summary.index]
    summary.to_csv(after / "compare_outer_summary.csv")

    pd.set_option("display.width", 250)
    print(f"shared candidates: {len(shared)}, max inner RMSE difference: {max_diff:.2e}")
    print(winners.round(2).to_string())
    print(distance.round(2).to_string())
    print(rmse.round(2).to_string())
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
