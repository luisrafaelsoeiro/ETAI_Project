"""Temporal and arithmetic checks for the optional historical recovery study."""

import unittest

import numpy as np
import pandas as pd

from experiments.history_recovery import FIELDS, matches, replace


class TestRecovery(unittest.TestCase):
    def setUp(self):
        self.q = pd.DataFrame(
            {
                "customer_id": [7],
                "purchase_date": pd.to_datetime(["2024-12-01"]),
                "prior_purchase_count": [5],
                "prior_total_spend": [1700.0],
                "purchase_count_365d": [3],
                "purchase_count_180d": [1],
                "spend_180d": [300.0],
                "spend_365d": [np.nan],
                "prior_max_purchase_value": [np.nan],
            },
            index=[8],
        )
        self.h = pd.DataFrame(
            {
                "customer_id": [7, 7, 9],
                "purchase_date": pd.to_datetime(
                    ["2024-02-01", "2024-10-01", "2024-05-01"]
                ),
                "prior_purchase_count": [2, 4, 2],
                "prior_total_spend": [600.0, 1400.0, 1.0],
                "prior_max_purchase_value": [340.0, 510.0, 1.0],
            }
        )
        self.end = pd.Timestamp("2024-11-30")

    def test_exact_and_observed(self):
        m = matches(self.q, self.h, self.end)
        out = replace(self.q, m, "identities")
        self.assertEqual(out.at[8, "spend_365d"], 1100.0)
        self.assertEqual(out.at[8, "prior_max_purchase_value"], 510.0)
        self.assertTrue(pd.isna(out.at[8, "original_missing"]))
        observed = self.q.assign(spend_365d=900.0, prior_max_purchase_value=600.0)
        for arm in ("identities", "extended", "both"):
            pd.testing.assert_frame_equal(
                replace(observed, m, arm)[list(FIELDS)], observed[list(FIELDS)]
            )
        higher = self.q.assign(prior_total_spend=2100.0)
        self.assertEqual(
            matches(higher, self.h, self.end).at[8, "prior_max_purchase_value"], 700.0
        )

    def test_date_customer_cutoff_ambiguity_and_batch(self):
        base = matches(self.q, self.h, self.end)
        for day in ("2024-12-01", "2025-01-01"):
            same_or_later = self.h.assign(purchase_date=pd.Timestamp(day))
            altered = pd.concat([self.h, same_or_later])
            pd.testing.assert_frame_equal(
                matches(self.q, altered, pd.Timestamp("2025-03-01")), base
            )
            self.assertTrue(
                matches(self.q, same_or_later, pd.Timestamp("2025-03-01"))
                .isna()
                .all()
                .all()
            )
        duplicated = pd.concat([self.h, self.h])
        self.assertTrue(matches(self.q, duplicated, self.end).isna().all().all())
        earlier = matches(self.q, self.h, pd.Timestamp("2024-09-01"))
        self.assertTrue(pd.isna(earlier.at[8, "prior_max_purchase_value"]))
        batch = pd.concat([self.q, self.q.assign(customer_id=99).rename(index={8: 9})])
        got = matches(batch, self.h, self.end)
        pd.testing.assert_frame_equal(got.loc[[8]], base)
        self.assertTrue(got.loc[9].isna().all())

    def test_estimate_and_equal_windows(self):
        m = matches(self.q, self.h.iloc[:0], self.end)
        self.assertTrue(pd.isna(replace(self.q, m, "identities").at[8, "spend_365d"]))
        self.assertEqual(replace(self.q, m, "extended").at[8, "spend_365d"], 1000.0)
        for n, amount in [(1, 300.0), (5, 1700.0)]:
            q = self.q.assign(purchase_count_365d=n)
            self.assertEqual(replace(q, m, "identities").at[8, "spend_365d"], amount)
        q = self.q.assign(purchase_count_365d=0, purchase_count_180d=0, spend_180d=0.0)
        self.assertEqual(
            replace(q, matches(q, self.h, self.end), "identities").at[8, "spend_365d"],
            0.0,
        )
        for count in (np.nan, 6):
            q = self.q.assign(purchase_count_365d=count)
            self.assertTrue(
                pd.isna(
                    replace(q, matches(q, self.h, self.end), "extended").at[
                        8, "spend_365d"
                    ]
                )
            )


if __name__ == "__main__":
    unittest.main()
