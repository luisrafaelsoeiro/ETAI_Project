"""Config-driven classification, calibration, tuning and submission checks.
Run from the root: python tests/test_classification_config.py
The optional oblique smoke test is skipped if treeple is not installed.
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
            if kind.startswith('oblique'):
                continue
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
        try:
            import treeple  # noqa: F401
        except ImportError:
            self.skipTest('Optional treeple dependency not installed')
        from classification.model import build_model
        cfg = self.config
        task = cfg['classification']
        prep = task_preprocessing_config(cfg, 'classification')
        X = np.random.default_rng(42).normal(size=(100, 30))
        y = (X[:, 0] + X[:, 1] > 0).astype(int)
        for kind in ('oblique_tree', 'oblique_random_forest'):
            local = copy.deepcopy(task)
            local['model'] = {'type': kind, 'params': {'n_estimators': 5} if kind.endswith('forest') else {}}
            spec = resolve_model_config(local)
            pipe = build_configured_pipeline(prep, spec, local, cfg['data']['date_column'], cfg['cv']['gap_days'])
            resolve_search_space(pipe, local['tuning']['search_spaces'][kind])
            model = clone(build_model(spec)).fit(X, y)
            self.assertEqual(model.predict_proba(X).shape, (100, 2))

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
