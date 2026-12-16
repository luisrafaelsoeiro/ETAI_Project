"""Selection rule and saved records of the nested grid search (`experiments.nested_grid`).

Run: python tests/test_nested_grid.py
"""
import json
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.nested_grid import GRID, WEIGHTS, select

RECORDS = ROOT / "docs/experiments/nested_grid"


def candidate(rmse, **params):
    base = {"max_depth": 3, "max_iter": 300, "min_samples_leaf": 40, "learning_rate": 0.04,
            "l2_regularization": 1.0, "weight": 0.5}
    return {**base, **params, "inner_rmse": rmse}


class SelectionTest(unittest.TestCase):
    def test_lowest_rmse_wins(self):
        table = pd.DataFrame([candidate(1900.0), candidate(1899.0, max_depth=3, max_iter=450)])
        pick, tied = select(table)
        self.assertEqual((pick["max_iter"], tied), (450, 1))

    def test_ties_go_to_the_simpler_candidate(self):
        table = pd.DataFrame([candidate(1900.000, max_depth=3), candidate(1900.004, max_depth=2),
                              candidate(1900.004, max_depth=2, min_samples_leaf=80)])
        pick, tied = select(table)
        self.assertEqual(tied, 3)
        self.assertEqual((pick["max_depth"], pick["min_samples_leaf"]), (2, 80))

    def test_differences_above_half_a_cent_are_not_ties(self):
        table = pd.DataFrame([candidate(1900.0, max_depth=3), candidate(1900.01, max_depth=1)])
        pick, tied = select(table)
        self.assertEqual((pick["max_depth"], tied), (3, 1))


class RecordsTest(unittest.TestCase):
    def test_main_run_covers_729_candidates_with_the_fixed_models(self):
        info = json.loads((RECORDS / "run_info.json").read_text(encoding="utf-8"))
        self.assertEqual(info["candidates_per_fold"], 729)
        self.assertEqual(list(info["inner_splits_used"].values()), [2, 3, 3, 3, 3])
        scores = pd.read_csv(RECORDS / "inner_grid_scores.csv")
        self.assertTrue(scores.groupby("outer_fold").size().eq(729).all())
        current = scores.query("max_depth == 3 and max_iter == 300 and min_samples_leaf == 40 and "
                               "learning_rate == 0.04 and l2_regularization == 1 and weight == 0.5")
        self.assertEqual(len(current), 5)
        self.assertEqual(len(GRID["learning_rate"]) * 81 * len(WEIGHTS), 729)


if __name__ == "__main__":
    unittest.main()
