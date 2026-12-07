"""Config-driven classification, calibration, tuning and submission checks.
Run from the root: python tests/test_classification_config.py
Oblique classifiers use only sklearn; their tests are mandatory.
"""
import copy
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import f1_score
from classification.model import build_configured_pipeline, resolve_model_config
from classification.probability import TemporalCalibratedClassifier, ThresholdClassifier
from src.evaluate import temporal_folds
from src.pipeline import build_pipeline, load_pipeline, save_pipeline
from src.preprocessing import task_preprocessing_config
from src.results import save_predictions
from src.tuning import resolve_search_space, tune_pipeline, inner_temporal_folds


class ClassificationConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = yaml.safe_load((ROOT / 'config.yaml').read_text(encoding='utf-8'))

    def test_selectable_models_and_tuning_parameters(self):
        cfg = self.config
        prep = task_preprocessing_config(cfg, 'classification')
        task = cfg['classification']
        self.assertTrue(task['tuning']['enabled'])
        for kind in task['model_defaults']:
            with self.subTest(model=kind):
                local = copy.deepcopy(task)
                local['model'] = {'type': kind, 'params': {}}
                spec = resolve_model_config(local)
                pipe = build_configured_pipeline(prep, spec, local, cfg['data']['date_column'], cfg['cv']['gap_days'])
                clone(pipe)
                if kind != 'dummy':
                    space = local['tuning']['search_spaces'][kind]
                    self.assertTrue(resolve_search_space(pipe, space))

    def test_oblique_models(self):
        from sklearn.ensemble import BaggingClassifier
        from sklearn.random_projection import SparseRandomProjection
        from classification.model import build_model
        task = self.config['classification']
        X = np.random.default_rng(42).normal(size=(100, 30))
        y = (X[:, 0] + X[:, 1] > 0).astype(int)
        for kind in ('oblique_tree', 'oblique_random_forest'):
            with self.subTest(model=kind):
                local = copy.deepcopy(task)
                local['model'] = {'type': kind, 'params': {'n_estimators': 5, 'n_jobs': 1} if kind.endswith('forest') else {}}
                spec = resolve_model_config(local)
                model = build_model(spec)
                first, second = clone(model).fit(X, y), clone(model).fit(X, y)
                probabilities = first.predict_proba(X)
                self.assertEqual(probabilities.shape, (100, 2))
                self.assertTrue(np.isfinite(probabilities).all())
                np.testing.assert_allclose(probabilities.sum(axis=1), 1)
                np.testing.assert_allclose(probabilities, second.predict_proba(X))
                np.testing.assert_array_equal(first.predict(X), second.predict(X))
                if kind.endswith('forest'):
                    self.assertIsInstance(first, BaggingClassifier)
                    projections = [t.named_steps['projection'] for t in first.estimators_]
                    self.assertEqual(len(projections), 5)
                    self.assertEqual(len({t.random_state for t in projections}), 5)
                else:
                    projections = [first.named_steps['projection']]
                for projection in projections:
                    self.assertIsInstance(projection, SparseRandomProjection)
                    self.assertEqual(projection.components_.shape, (20, 30))
                with tempfile.TemporaryDirectory() as folder:
                    loaded = load_pipeline(save_pipeline(first, Path(folder) / 'model.joblib'))
                    np.testing.assert_array_equal(loaded.predict(X), first.predict(X))
                    np.testing.assert_allclose(loaded.predict_proba(X), probabilities)
                with self.assertRaises(ValueError):
                    build_model({'type': kind, 'params': {'feature_combinations': 2.0}})

    def test_oblique_nested_tuning(self):
        from sklearn.compose import ColumnTransformer
        from classification.model import build_model
        from src.tuning import nested_cross_validate
        X = pd.DataFrame(np.random.default_rng(42).normal(size=(400, 40)),
                         columns=[f'x{i}' for i in range(40)])
        y = (X.x0 + X.x1 > 0).astype(int)
        dates = pd.Series(pd.date_range('2018-01-01', periods=len(X), freq='7D'))
        outer = temporal_folds(dates, 2, 90)
        task = self.config['classification']
        for kind in ('oblique_tree', 'oblique_random_forest'):
            with self.subTest(model=kind):
                local = copy.deepcopy(task)
                local['model'] = {'type': kind, 'params': {'n_jobs': 1} if kind.endswith('forest') else {}}
                model = build_model(resolve_model_config(local))
                pipeline = ThresholdClassifier(Pipeline([('prep', ColumnTransformer([('x', 'passthrough', list(X.columns))])),
                                                          ('model', model)]))
                space = copy.deepcopy(local['tuning']['search_spaces'][kind])
                if kind.endswith('forest'):
                    # Small smoke test only, not the experimental search space.
                    space['model__n_estimators'] = {'type': 'int', 'low': 3, 'high': 5}
                scores, oof = nested_cross_validate(pipeline, X, y, dates, outer, 2, 90,
                    {'f1': 'f1', 'roc_auc': 'roc_auc', 'brier': 'neg_brier_score'}, 'roc_auc', space,
                    1, 42, lambda m, x: m.predict_proba(x)[:, 1])
                self.assertEqual(len(scores), len(outer))
                self.assertTrue(scores['validation_brier'].between(0, 1).all())
                self.assertEqual(oof.notna().sum(), sum(len(va) for _, va in outer))

    def test_protocol_configuration(self):
        cfg = self.config
        task = cfg['classification']
        self.assertFalse(cfg['test_set']['evaluate'])
        self.assertFalse(cfg['test_set']['refit_on_all_rows'])
        self.assertEqual(task['selection_metric'], 'f1')
        self.assertEqual(task['tuning']['metric'], 'roc_auc')
        self.assertEqual(task['tuning']['n_trials'], 40)
        self.assertEqual(task['tuning']['nested_n_trials'], 20)
        for space in task['tuning']['search_spaces'].values():
            self.assertFalse(any('class_weight' in key for key in space))

    def test_threshold_tuning_and_reload(self):
        X = pd.DataFrame({'x': np.arange(100) % 7})
        y = pd.Series((X.x >= 3).astype(int))
        estimator = ThresholdClassifier(Pipeline([('model', LogisticRegression())]), threshold=0.7)
        folds = [(np.arange(50), np.arange(50, 75)), (np.arange(75), np.arange(75, 100))]
        best, study = tune_pipeline(estimator, X, y, folds, 'f1',
                                    {'model__C': {'type': 'float', 'low': .1, 'high': 2}}, 1, 42)
        self.assertEqual(len(study.trials), 1)
        best.fit(X, y)
        np.testing.assert_array_equal(best.predict(X), (best.predict_proba(X)[:, 1] >= .7).astype(int))
        with tempfile.TemporaryDirectory() as folder:
            loaded = load_pipeline(save_pipeline(best, Path(folder) / 'model.joblib'))
            np.testing.assert_array_equal(loaded.predict(X), best.predict(X))

    def test_calibration_uses_temporal_folds(self):
        from sklearn.compose import ColumnTransformer
        from unittest.mock import patch
        X = pd.DataFrame({'purchase_date': pd.date_range('2018-01-01', periods=400, freq='7D'),
                          'x': np.arange(400) % 7})
        y = pd.Series((X.x >= 3).astype(int))
        base = Pipeline([('prep', ColumnTransformer([('x', 'passthrough', ['x'])])),
                         ('model', SVC(probability=False))])
        observed = []
        orig = Pipeline.fit
        def record_fit(est, X_fit, y_fit=None, **kwargs):
            observed.append(tuple(X_fit.index))
            return orig(est, X_fit, y_fit, **kwargs)
        with patch.object(Pipeline, 'fit', record_fit):
            fitted = TemporalCalibratedClassifier(base, n_splits=3, gap_days=90).fit(X, y)
        expected = [tuple(X.iloc[tr].index) for tr, va in temporal_folds(X.purchase_date, 3, 90)]
        self.assertEqual(observed, expected + [tuple(X.index)])
        self.assertEqual(fitted.predict_proba(X).shape, (400, 2))

    def test_submission_validates_ids_and_binary_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            sample = Path(folder) / 'sample.csv'
            out = Path(folder) / 'submission.csv'
            pd.DataFrame({'ID': [10000006, 10000008], 'repeat_purchase_90d': [0, 0]}).to_csv(sample, index=False)
            args = ('ID', 'repeat_purchase_90d', sample)
            save_predictions(out, [10000006, 10000008], [1, 0], *args)
            self.assertEqual(out.read_text().splitlines(), ['ID,repeat_purchase_90d', '10000006,1', '10000008,0'])
            for ids, preds in [([10000006, 10000008], [.8, .2]), ([10000008, 10000006], [1, 0]),
                               ([10000006, 10000006], [1, 0]), ([10000006], [1])]:
                with self.assertRaises(ValueError):
                    save_predictions(out, ids, preds, *args)


if __name__ == '__main__':
    unittest.main(verbosity=2)
