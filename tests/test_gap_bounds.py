"""Bounded fill of days_since_previous_purchase and prior_mean_gap_days (`diagnostics.gap_bounds`).

Run: python tests/test_gap_bounds.py
"""
import os
import sys
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from src.cleaning import fill_gaps_from_bounds, gap_bounds

CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
RULES = CONFIG["diagnostics"]["gap_bounds"]
D, G, T, N = RULES["last_gap"], RULES["mean_gap"], RULES["tenure"], RULES["count"]
W = RULES["windows"]


def row(days=np.nan, mean=np.nan, tenure=400, n=10, c30=0, c90=0, c180=0, c365=0):
    return {D: days, G: mean, T: tenure, N: n, W[30]: c30, W[90]: c90, W[180]: c180, W[365]: c365}


class BoundsTests(unittest.TestCase):
    def test_limits_follow_the_window_counts(self):
        frame = pd.DataFrame([
            row(tenure=400, n=10, c30=8, c90=8, c180=9, c365=10),   # 8 in 30 days: <= 30 - 8 + 1 = 23
            row(tenure=400, n=3, c30=0, c90=0, c180=1, c365=3),     # none in 90 days: >= 91; one in 180: <= 180
            row(tenure=400, n=3, c30=0, c90=0, c180=0, c365=0),     # none in a year: 366 .. 400 - 3 + 1 = 398
        ])
        lower, upper = gap_bounds(frame, RULES)
        np.testing.assert_array_equal(lower, [1, 91, 366])
        np.testing.assert_array_equal(upper, [23, 180, 398])

    def test_fill_is_the_floor_of_the_middle_and_the_mean_follows_the_identity(self):
        frame = pd.DataFrame([row(tenure=785, n=115, c30=8, c90=18, c180=25, c365=53)])
        out, filled = fill_gaps_from_bounds(frame, RULES)
        self.assertEqual(filled, 1)
        self.assertEqual(out.loc[0, D], 12)                       # limits 1 .. 23
        self.assertAlmostEqual(out.loc[0, G], (785 - 12) / 114)
        # the mean recomputes the days exactly: tenure - mean * (n - 1) = days
        self.assertAlmostEqual(785 - out.loc[0, G] * 114, 12)

    def test_rows_that_are_left_to_the_imputer(self):
        frame = pd.DataFrame([
            row(days=5.0),                                   # days observed: untouched
            row(mean=40.0),                                  # mean observed: untouched (exact recovery's job)
            row(n=1), row(n=0),                              # fewer than two earlier purchases
            row(c90=np.nan, c365=3),                         # a window count is missing
            row(tenure=np.nan),                              # tenure missing
            row(tenure=50, n=10, c30=0, c90=0, c180=0, c365=0),   # crossing limits: 366 > 41
        ])
        out, filled = fill_gaps_from_bounds(frame, RULES)
        self.assertEqual(filled, 0)
        pd.testing.assert_frame_equal(out, frame)

    def test_observed_values_and_other_columns_never_change(self):
        frame = pd.DataFrame([row(days=7.0, mean=20.0, c30=2, c90=3, c180=5, c365=8), row(c30=1, c90=2, c180=4, c365=8)])
        frame["other"] = [1, 2]
        out, _ = fill_gaps_from_bounds(frame, RULES)
        pd.testing.assert_frame_equal(out.iloc[[0]], frame.iloc[[0]])
        pd.testing.assert_series_equal(out["other"], frame["other"])

    def test_missing_columns_leave_the_frame_unchanged(self):
        frame = pd.DataFrame([row()]).drop(columns=[W[30]])
        out, filled = fill_gaps_from_bounds(frame, RULES)
        self.assertEqual(filled, 0)
        pd.testing.assert_frame_equal(out, frame)

    def test_a_row_is_filled_the_same_alone_or_in_any_batch(self):
        rng = np.random.default_rng(0)
        frame = pd.DataFrame([row(tenure=int(rng.integers(400, 2000)), n=int(rng.integers(2, 40)),
                                  c30=int(c), c90=int(c) + 1, c180=int(c) + 2, c365=int(c) + 3)
                              for c in rng.integers(0, 4, 30)])
        batch, _ = fill_gaps_from_bounds(frame, RULES)
        for i in range(len(frame)):
            alone, _ = fill_gaps_from_bounds(frame.iloc[[i]], RULES)
            pd.testing.assert_frame_equal(alone, batch.iloc[[i]])
        reversed_batch, _ = fill_gaps_from_bounds(frame.iloc[::-1], RULES)
        pd.testing.assert_frame_equal(reversed_batch.sort_index(), batch)


class DataTests(unittest.TestCase):
    """The assumptions behind the limits, on every prepared row where both columns are observed."""

    @classmethod
    def setUpClass(cls):
        from src.pipeline import prepare_task_data
        cls.data = prepare_task_data(CONFIG, "classification")

    def observed(self):
        d = self.data
        frame = pd.concat([d["X_dev"], d["X_test"], d["X_kaggle"]])
        return frame[frame[D].notna() & frame[G].notna() & frame[T].notna() & (frame[N] >= 2)]

    def test_the_true_days_are_always_inside_the_limits(self):
        obs = self.observed()
        self.assertGreater(len(obs), 5000)
        lower, upper = gap_bounds(obs, RULES)
        days = obs[D].to_numpy(float)
        self.assertTrue(((days >= lower) & (days <= upper)).all())
        self.assertTrue((lower <= upper).all())

    def test_distinct_days_and_the_mean_gap_identity(self):
        obs = self.observed()
        self.assertTrue((obs[D] >= 1).all())                                   # never two purchases on one day
        np.testing.assert_allclose(obs[G], (obs[T] - obs[D]) / (obs[N] - 1), atol=1e-9)

    def test_fold_history_then_bounds_inside_the_pipeline_step(self):
        """The history step of each temporal fold fills only what its frozen history can't, and
        the bounds then fill the rest from the row itself: a training fit never reads validation rows."""
        from src.evaluate import temporal_folds
        from src.history import CustomerHistoryFiller
        d = self.data
        X, dates = d["X_dev"], d["extras_dev"][CONFIG["data"]["date_column"]]
        history = d["preprocessing_config"]["customer_history"]
        off = deepcopy(history); off["diagnostics"]["gap_bounds"]["use"] = False
        filled = 0
        for tr, va in temporal_folds(dates, CONFIG["cv"]["n_splits"], CONFIG["cv"]["gap_days"]):
            with_bounds = CustomerHistoryFiller(history).fit(X.iloc[tr])
            without = CustomerHistoryFiller(off).fit(X.iloc[tr])
            a, b = without.transform(X.iloc[va]), with_bounds.transform(X.iloc[va])
            changed = a[D].isna() & b[D].notna()
            filled += int(changed.sum())
            # only the two gap columns of the rows the history could not fill change
            pd.testing.assert_frame_equal(a.loc[~changed], b.loc[~changed])
            pd.testing.assert_frame_equal(a.drop(columns=[D, G]), b.drop(columns=[D, G]))
            # a validation row is filled the same with or without the rest of its batch
            for position in np.flatnonzero(changed.to_numpy())[:3]:
                alone = with_bounds.transform(X.iloc[va].iloc[[position]])
                pd.testing.assert_frame_equal(alone, b.iloc[[position]], check_dtype=False, check_categorical=False)
        self.assertEqual(filled, 5)     # 5 classification validation purchases over the 5 folds


if __name__ == "__main__":
    unittest.main()
