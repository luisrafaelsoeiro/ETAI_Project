"""src/explain.py (notebook 14) on a small synthetic pipeline shaped like the project's:
history step -> ColumnTransformer (numeric, target-encoded categorical, missingness
indicator, flags) -> logistic regression, inside ThresholdClassifier. Run from the project root."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import VotingClassifier
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from classification.explainability import model_space
from classification.probability import ThresholdClassifier
from src import explain as ex

RECIPE = {"numeric_features": ["signal", "noise", "gap", "spend"], "categorical_features": ["cat"],
          "flag_features": ["flag"], "mnar_indicator_sources": ["spend"]}


class FillGap(TransformerMixin, BaseEstimator):
    """Stands in for CustomerHistoryFiller: fills `gap` with a value learned at fit."""
    def fit(self, X, y=None):
        self.value_ = float(X["gap"].max())
        self.feature_names_in_ = X.columns.to_numpy()
        return self

    def transform(self, X):
        X = X.copy()
        X["gap"] = X["gap"].fillna(self.value_)
        return X

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_ if input_features is None else np.asarray(input_features)


def pipeline(model=None):
    prep = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
         RECIPE["numeric_features"]),
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                  ("encode", TargetEncoder(random_state=0))]), RECIPE["categorical_features"]),
        ("indicators", MissingIndicator(features="all"), RECIPE["mnar_indicator_sources"]),
        ("flags", "passthrough", RECIPE["flag_features"]),
    ])
    return ThresholdClassifier(Pipeline([("history", FillGap()), ("prep", prep),
                                         ("model", model or LogisticRegression(max_iter=1000))]), threshold=0.5)


def data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"signal": rng.normal(size=n), "noise": rng.normal(size=n), "gap": rng.exponential(30, n),
                      "spend": rng.gamma(2, 50, n), "cat": rng.choice(["a", "b", "c"], n),
                      "flag": rng.integers(0, 2, n), "id": np.arange(1000, 1000 + n)})
    X.loc[rng.random(n) < 0.1, "gap"] = np.nan
    X.loc[rng.random(n) < 0.15, "spend"] = np.nan
    y = pd.Series((2 * X.signal + (X.cat == "a") + rng.normal(scale=0.7, size=n) > 0.3).astype(int))
    folds = [(np.arange(150), np.arange(150, 225)), (np.arange(225), np.arange(225, n))]
    return X, y, folds


class ExplainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y, cls.folds = data()
        cls.fitted = pipeline().fit(cls.X, cls.y)

    def test_model_input_names_and_probability(self):
        Z = ex.model_input(self.fitted, self.X)
        self.assertEqual(list(Z.columns), ["signal", "noise", "gap", "spend", "cat", "spend_was_missing", "flag"])
        np.testing.assert_allclose(ex.model_probability(self.fitted)(Z), self.fitted.predict_proba(self.X)[:, 1])
        z, names, probability = model_space(self.fitted, self.X)        # nb07 helper uses the same names
        self.assertEqual(names, list(Z.columns))
        self.assertEqual(ex.input_columns(RECIPE), ["signal", "noise", "gap", "spend", "cat", "flag"])

    def test_history_filled_once_then_skipped(self):
        filled = ex.fill_history(self.fitted, self.X)
        self.assertFalse(filled["gap"].isna().any())
        skipped = ex.without_history(self.fitted)
        self.assertEqual(skipped.estimator_.steps[0], ("history", "passthrough"))
        self.assertIsNot(skipped, self.fitted)
        self.assertNotEqual(self.fitted.estimator_.steps[0][1], "passthrough")      # the original is untouched
        np.testing.assert_allclose(skipped.predict_proba(filled), self.fitted.predict_proba(self.X))

    def test_permutation_importances(self):
        table = ex.permutation_importances(self.fitted, self.X, self.y, self.folds, "f1", ex.input_columns(RECIPE),
                                           {"signal_and_noise": ["signal", "noise"]}, n_repeats=3, random_state=0)
        self.assertEqual(table.index[0], "signal_and_noise")
        self.assertEqual(table.loc["signal_and_noise", "kind"], "group")
        self.assertGreater(table.loc["signal", "importance"], 0.05)
        self.assertLess(abs(table.loc["noise", "importance"]), 0.05)
        self.assertEqual(set(table.index), set(ex.input_columns(RECIPE)) | {"signal_and_noise"})
        with self.assertRaises(ValueError):
            ex.permutation_importances(self.fitted, self.X, self.y, self.folds, "f1", ["missing_column"])

    def test_shap_additivity(self):
        rows = self.X.iloc[:20]
        linear = ex.shap_explanation(self.fitted, rows, self.X, n_background=30, random_state=0)
        self.assertEqual(linear.values.shape, (20, 7))
        self.assertLess(ex.additivity_error(self.fitted, rows, linear), 1e-6)
        tree = pipeline(DecisionTreeClassifier(max_depth=3, random_state=0)).fit(self.X, self.y)
        explanation = ex.shap_explanation(tree, rows, self.X, n_background=30, random_state=0)
        self.assertLess(ex.additivity_error(tree, rows, explanation), 1e-6)

    def test_voting_blend_not_supported(self):
        blend = ThresholdClassifier(VotingClassifier([("a", pipeline().estimator), ("b", pipeline().estimator)],
                                                     voting="soft")).fit(self.X, self.y)
        with self.assertRaises(NotImplementedError):
            ex.model_input(blend, self.X)
        self.assertEqual(len(ex.fitted_pipelines(blend)), 2)

    def test_lime_and_rows(self):
        rows = ex.choose_rows(self.fitted, self.X, self.X["id"], {"ids": [], "auto_quantiles": [0.95, 0.05]})
        p = self.fitted.predict_proba(self.X)[:, 1]
        self.assertEqual(len(rows), 2)
        high, low = self.fitted.predict_proba(rows)[:, 1]
        self.assertGreater(high, np.quantile(p, 0.8)); self.assertLess(low, np.quantile(p, 0.2))
        self.assertEqual(list(ex.choose_rows(self.fitted, self.X, self.X["id"], {"ids": [1003, 99]}).index), [1003])
        limes = ex.lime_explanations(self.fitted, self.X, rows, RECIPE, num_features=3, random_state=0)
        self.assertEqual(len(limes), 2)
        self.assertTrue(all(0 <= lime.score <= 1 for lime in limes))
        top = ex.lime_top_features(limes[0], ex.input_columns(RECIPE))
        self.assertIn("signal", top)
        self.assertTrue(set(top) <= set(ex.input_columns(RECIPE)))

    def test_explain_global_and_rows_write_files(self):
        config = {"n_rows": 40, "n_background": 20, "n_repeats": 2, "lime_num_features": 3, "lime_seeds": [1],
                  "random_state": 0, "ids": [], "auto_quantiles": [0.9, 0.1], "groups": {"pair": ["signal", "noise"]}}
        with tempfile.TemporaryDirectory() as out:
            report = ex.explain_global(self.fitted, self.X, self.y, self.folds, config, RECIPE, "f1", out)
            rows = ex.choose_rows(self.fitted, self.X, self.X["id"], config)
            report += ex.explain_rows(self.fitted, self.X, rows, config, RECIPE, out)
            files = set(os.listdir(out))
            for name in ["permutation_importance.png", "shap_bar.png", "shap_beeswarm.png", "rankings.png",
                         "rankings.csv", "permutation_groups.csv", "shap_values.csv"]:
                self.assertIn(name, files)
            for row_id in rows.index:
                for prefix in ("shap_waterfall", "lime", "person"):
                    self.assertIn(f"{prefix}_{row_id}.png", files)
            rankings = pd.read_csv(os.path.join(out, "rankings.csv"), index_col=0)
            self.assertIn("spend_was_missing", rankings.index)          # SHAP only: no permutation row
            self.assertTrue(np.isnan(rankings.loc["spend_was_missing", "importance"]))
            self.assertEqual(set(rankings["permutation_scope"]), {ex.PERMUTATION_SCOPE})
            self.assertEqual(set(rankings["shap_scope"]), {ex.FINAL_SCOPE})
            self.assertEqual(set(pd.read_csv(os.path.join(out, "shap_values.csv"))["scope"]), {ex.FINAL_SCOPE})
        self.assertIn("Top 3 by permutation importance", report)
        self.assertIn("LIME stability", report)

    def test_a_failing_method_keeps_the_others_and_never_raises(self):
        """Point 1: SHAP failing keeps permutation importance and LIME; explain_final_model
        never raises, lists the failure in the report and in status.json."""
        import json
        import warnings
        from unittest.mock import patch
        config = {"n_rows": 40, "n_background": 20, "n_repeats": 2, "lime_num_features": 3, "lime_seeds": [],
                  "random_state": 0, "ids": [], "auto_quantiles": [0.9, 0.1]}
        with tempfile.TemporaryDirectory() as out, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with patch.object(ex, "shap_explanation", side_effect=RuntimeError("no shap")):
                report = ex.explain_final_model(self.fitted, self.X, self.y, self.folds, self.X["id"],
                                                config, RECIPE, "f1", out, "test fit", "results/oof_dir")
            files = set(os.listdir(out))
            self.assertIn("permutation_importance.png", files)
            self.assertIn("rankings.csv", files)
            self.assertNotIn("shap_values.csv", files)
            self.assertTrue(any(name.startswith("lime_") for name in files))
            status = json.loads(Path(out, "status.json").read_text(encoding="utf-8"))
            self.assertEqual(status["state"], "partial")
            self.assertEqual(set(status["failures"]), {"shap", "shap_local"})
            readme = Path(out, "README.md").read_text(encoding="utf-8")
            self.assertIn("in-sample", readme); self.assertIn("results/oof_dir", readme)
        self.assertIn("mean |SHAP|: FAILED", report)
        self.assertIn("Explanation failures", report)
        self.assertIn("Explanations of the saved model: test fit", report)
        self.assertIn("LIME (local linear model", report)


if __name__ == "__main__":
    unittest.main(verbosity=2)
