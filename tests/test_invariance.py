"""End-to-end leakage invariance checks of the configured classification pipeline (real data,
fixed hyperparameters, no tuning; the locked holdout is not scored).

1. Future data: a model trained on development rows before a cutoff gives the same probabilities
   for the validation rows after it when every purchase dated after the validation block is
   changed (amounts, categories, labels).
2. Other test rows: the probability of a test.csv row does not change when the other test rows are
   changed or removed.
3. A later purchase of the same customer inside test.csv (a copy of every row dated 30 days later)
   changes no probability: the pipeline only looks backwards.

Run: python tests/test_invariance.py   (about 2-4 minutes)
"""
import copy
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import os
os.chdir(ROOT)                          # config.yaml paths are relative to the project root
from src.pipeline import prepare_task_data
from src.tasks import get_task

# money columns, scaled by one factor per row so the row stays internally consistent
NUMERIC_RAW = ["Total a Pagar", "Total Bruto", "Total Liquido", "Total Imp_", "Total Portes",
               "Total Desc_ Global", "Total Desc_ Linha", "Custo", "prior_total_spend",
               "prior_mean_purchase_value", "prior_std_purchase_value", "prior_min_purchase_value",
               "prior_max_purchase_value", "spend_30d", "spend_90d", "spend_180d", "spend_365d"]
CATEGORICAL_RAW = ["payment_type", "salesperson", "transport_method"]


def base_config():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    for key in ("train_path", "test_path", "clientes_path", "sample_submission_path"):
        if cfg["data"].get(key):
            cfg["data"][key] = str(ROOT / cfg["data"][key])
    cfg["classification"]["tuning"]["enabled"] = False          # fixed parameters: only the data varies
    cfg["classification"]["explainability"]["enabled"] = False
    assert not cfg["test_set"]["evaluate"]
    return cfg


def fit_and_data(cfg):
    package = get_task("classification")
    task = cfg["classification"]
    task["model"] = package.model.resolve_model_config(task)
    data = prepare_task_data(cfg, "classification")
    pipe = package.model.build_configured_pipeline(data["preprocessing_config"], task["model"], task,
                                                   cfg["data"]["date_column"], cfg["cv"]["gap_days"])
    return pipe, data


def perturb(df, mask, rng, labels=True):
    out = df.copy()
    factor = pd.Series(rng.uniform(0.3, 3.0, len(out)), index=out.index)
    for c in NUMERIC_RAW:
        if c in out:
            change = mask & ~out[c].isin([1e9, -4])                  # leave the sentinels as they are
            out.loc[change, c] = out.loc[change, c] * factor[change]
    for c in CATEGORICAL_RAW:
        if c in out:
            levels = out[c].dropna().unique()
            out.loc[mask, c] = rng.choice(levels, mask.sum())
    if labels and "repeat_purchase_90d" in out:
        out.loc[mask, "repeat_purchase_90d"] = 1 - out.loc[mask, "repeat_purchase_90d"]
        out.loc[mask, "spend_next_90d"] = rng.uniform(0, 5000, mask.sum())
    return out


class InvarianceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.cfg = base_config()
        cls.pipe, cls.data = fit_and_data(copy.deepcopy(cls.cfg))
        cls.pipe.fit(cls.data["X_dev"], cls.data["y_dev"])
        cls.test = pd.read_csv(cls.cfg["data"]["test_path"])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def with_file(self, key, frame, name):
        path = Path(self.tmp.name) / name
        frame.to_csv(path, index=False)
        cfg = copy.deepcopy(self.cfg)
        cfg["data"][key] = str(path)
        return cfg

    def kaggle_probabilities(self, test_frame, name):
        _, data = fit_and_data(self.with_file("test_path", test_frame, name))
        ids = data["extras_kaggle"][self.cfg["data"]["id_column"]].to_numpy()
        return pd.Series(self.pipe.predict_proba(data["X_kaggle"])[:, 1], index=ids)

    def test_future_purchases_do_not_change_earlier_predictions(self):
        cfg, data = self.cfg, self.data
        pipe, _ = fit_and_data(copy.deepcopy(cfg))
        dates = pd.to_datetime(data["extras_dev"][cfg["data"]["date_column"]]).reset_index(drop=True)
        ids = data["extras_dev"][cfg["data"]["id_column"]].reset_index(drop=True)
        cut = dates.quantile(0.5)
        train = (dates < cut - pd.Timedelta(days=90)).to_numpy()
        valid = ((dates >= cut) & (dates < cut + pd.Timedelta(days=180))).to_numpy()
        p_ref = pipe.fit(data["X_dev"][train], data["y_dev"][train]).predict_proba(data["X_dev"][valid])[:, 1]

        raw = pd.read_csv(cfg["data"]["train_path"])
        future = (pd.to_datetime(raw["purchase_date"], errors="coerce") >= cut + pd.Timedelta(days=180)).to_numpy()
        self.assertGreater(future.sum(), 500)
        changed = self.with_file("train_path", perturb(raw, future, np.random.default_rng(0)), "train_future_changed.csv")
        pipe2, data2 = fit_and_data(changed)
        id2 = data2["extras_dev"][cfg["data"]["id_column"]].reset_index(drop=True)
        pos = {v: i for i, v in enumerate(id2)}
        tr2 = [pos[i] for i in ids[train]]
        va2 = [pos[i] for i in ids[valid]]
        p_new = pipe2.fit(data2["X_dev"].iloc[tr2], data2["y_dev"].iloc[tr2]).predict_proba(data2["X_dev"].iloc[va2])[:, 1]
        np.testing.assert_allclose(p_new, p_ref, rtol=0, atol=1e-12)

    def test_other_test_rows_do_not_change_a_test_prediction(self):
        test = self.test
        ref = self.kaggle_probabilities(test, "test_ref.csv")
        rng = np.random.default_rng(1)
        keep = np.zeros(len(test), bool)
        keep[rng.choice(len(test), 200, replace=False)] = True
        p = self.kaggle_probabilities(perturb(test, ~keep, rng, labels=False), "test_others_changed.csv")
        kept = test.loc[keep, "ID"].to_numpy()
        np.testing.assert_allclose(p[kept], ref[kept], rtol=0, atol=1e-12)
        alone = self.kaggle_probabilities(test[keep], "test_subset.csv")     # every other row removed
        np.testing.assert_allclose(alone[kept], ref[kept], rtol=0, atol=1e-12)

    def test_a_later_test_purchase_of_the_same_customer_is_ignored(self):
        test = self.test
        ref = self.kaggle_probabilities(test, "test_ref2.csv")
        fake = test.copy()
        fake["purchase_date"] = (pd.to_datetime(fake["purchase_date"]) + pd.Timedelta(days=30)).dt.strftime("%Y-%m-%d")
        fake["ID"] = fake["ID"] + 10_000_000
        p = self.kaggle_probabilities(pd.concat([test, fake], ignore_index=True), "test_with_fake_next.csv")
        np.testing.assert_allclose(p[test.ID.to_numpy()], ref[test.ID.to_numpy()], rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
