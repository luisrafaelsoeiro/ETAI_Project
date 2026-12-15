"""Block D checks with synthetic data; never score the project's real locked test."""
import os
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import finalize_classification as fc
from classification.probability import ThresholdClassifier
from classification.selection import choose_threshold
from src.pipeline import save_pipeline

SELECTED = 'logistic_regression'


class FinalizationTests(unittest.TestCase):
    def setUp(self):
        self.original = {'classification': {'model': {'type': SELECTED, 'params': {}},
                         'threshold': .5, 'threshold_policy': {'mode':'recent_oof'},
                         'tuning': {'enabled': True, 'metric':'roc_auc', 'n_trials': 40}},
                         'test_set': {'evaluate':False, 'refit_on_all_rows':False},
                         'cv': {'n_splits':1,'gap_days':90},
                         'data': {'date_column':'date','id_column':'ID','submission_id_column':'ID',
                                  'sample_submission_path':'sample.csv'}}
        self.original['classification']['target']='repeat_purchase_90d'
        self.frozen=deepcopy(self.original)
        self.frozen['classification'].update(frozen_model_type=SELECTED,
            frozen_params={'estimator__model__C':.25}, threshold=.4,
            experiment_protocol=fc.FROZEN_PROTOCOL)
        self.frozen['classification']['threshold_policy']['mode']='fixed'
        self.frozen['classification']['tuning']['enabled']=False
        self.trials=pd.DataFrame({'state':['COMPLETE']*40,'value':[.8]+[.7]*39,
                                  'params_estimator__model__C':[.25]+[.1]*39})

    def test_exact_frozen_settings(self):
        self.assertEqual(fc.validate_frozen(self.frozen,self.original,self.trials),(SELECTED,{'estimator__model__C':.25}))
        for key,value in [('frozen_params',{}),('frozen_params',{'estimator__model__C':.1}),
                          ('frozen_params',{'estimator__model__C':.25,'estimator__model__tol':1.}),
                          ('frozen_model_type','svm'),('experiment_protocol','other')]:
            edited=deepcopy(self.frozen); edited['classification'][key]=value
            with self.assertRaises(ValueError): fc.validate_frozen(edited,self.original,self.trials)
        edited=deepcopy(self.frozen); edited['test_set']['evaluate']=True
        with self.assertRaises(ValueError): fc.validate_frozen(edited,self.original,self.trials)
        with self.assertRaises(ValueError): fc.validate_frozen(self.frozen,self.original,self.trials.iloc[:39])

    def test_delivery_flags_do_not_change_the_frozen_experiment(self):
        self.original['test_set'].update(evaluate=True, refit_on_all_rows=True)
        fc.validate_frozen(self.frozen, self.original, self.trials)
        self.frozen['test_set']['refit_on_all_rows'] = True
        with self.assertRaises(ValueError):
            fc.validate_frozen(self.frozen, self.original, self.trials)

    def test_untuned_archive_uses_only_the_configured_model(self):
        self.original['classification']['tuning']['enabled'] = False
        self.frozen['classification']['frozen_params'] = {}
        self.assertEqual(fc.validate_frozen(self.frozen, self.original, None), (SELECTED, {}))
        self.frozen['classification']['frozen_params'] = {'estimator__model__C': .25}
        with self.assertRaises(ValueError):
            fc.validate_frozen(self.frozen, self.original, None)
        self.frozen['classification']['frozen_params'] = {}
        self.frozen['classification']['model']['params']['C'] = 1.5
        with self.assertRaises(ValueError):
            fc.validate_frozen(self.frozen, self.original, None)

    def test_unrelated_recipe_changes_rejected(self):
        edited=deepcopy(self.frozen); edited['cv']['gap_days']=0
        with self.assertRaises(ValueError): fc.validate_frozen(edited,self.original,self.trials)

    def test_threshold_recomputed_from_archive(self):
        oof=pd.DataFrame({'y':[0,1,1,0,1],'probability':[.2,.6,.45,.3,.8],
                          'date':pd.date_range('2020-01-01',periods=5,freq='30D')})
        expected,_=choose_threshold(oof.y,oof.probability,oof.date,18)
        frozen=deepcopy(self.frozen); frozen['classification']['threshold']=expected
        self.assertEqual(fc.check_threshold(self.original,frozen,oof),expected)
        frozen['classification']['threshold']=expected+.01
        with self.assertRaises(ValueError): fc.check_threshold(self.original,frozen,oof)
        fixed=deepcopy(self.original); fixed['classification']['threshold_policy']={'mode':'fixed'}
        frozen['classification']['threshold']=.5
        self.assertEqual(fc.check_threshold(fixed,frozen,oof),.5)

    def test_marker_blocks_repeat(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'final_deployment'; fc.reserve_holdout(out,'abc')
            with self.assertRaises(FileExistsError): fc.reserve_holdout(out,'abc')

    def test_table_only_one_locked_row(self):
        c=pd.DataFrame({'f1':[.7392,.73]},index=pd.Index([SELECTED,'svm'],name='model'))
        table=fc.final_comparison(c,{'f1':.75},.4,10,SELECTED)
        self.assertEqual(len(table),3)
        self.assertEqual(table.evaluation.eq('Locked test — frozen model').sum(),1)
        self.assertTrue(table.threshold.iloc[:2].isna().all())

    def test_synthetic_end_to_end_and_repeat_guard(self):
        # Check a real sklearn fit and the holdout report. Only data
        # preparation / pipeline factory are mocked to keep this a tiny test.
        X=pd.DataFrame({'x':[-4,-3,-2,-1,1,2,3,4,5,6,7,8]})
        y=pd.Series([0,1,0,0,1,0,1,1,1,0,1,1]); dates=pd.Series(pd.date_range('2020-01-01',periods=12,freq='30D'))
        tr=np.arange(6); va=np.arange(6,12); folds=[(tr,va)]
        hold=pd.DataFrame({'x':[-1.5,-.5,.5,1.5]}); hy=pd.Series([0,0,1,1])
        fold=ThresholdClassifier(Pipeline([('model',LogisticRegression(C=.25))])).fit(X.iloc[tr],y.iloc[tr])
        prob=fold.predict_proba(X.iloc[va])[:,1]
        threshold,_=choose_threshold(y.iloc[va],prob,dates.iloc[va],18)
        frozen=deepcopy(self.frozen); frozen['classification']['threshold']=threshold
        pipe=ThresholdClassifier(Pipeline([('model',LogisticRegression(C=.25))]),threshold=threshold)
        oof=pd.DataFrame({'position':va,'date':dates.iloc[va].to_numpy(),'y':y.iloc[va].to_numpy(), 'fold':1,'probability':prob,'threshold':threshold,'prediction':(prob>=threshold).astype(int)})
        data={'X_dev':X,'y_dev':y,'extras_dev':pd.DataFrame({'date':dates}), 'X_test':hold,'y_test':hy,
              'preprocessing_config':{}}
        prev=Path.cwd()
        with tempfile.TemporaryDirectory() as d:
            try:
                os.chdir(d); run=Path('results')/'classification_logistic_regression_test_run'; run.mkdir(parents=True)
                for name,val in [('experiment_config.yaml',self.original),('frozen_config.yaml',frozen)]:
                    (run/name).write_text(yaml.safe_dump(val),encoding='utf-8')
                self.trials.to_csv(run/'final_optuna_trials.csv',index=False)
                pd.DataFrame({'f1':[.74],'precision':[.66],'recall':[.83],'roc_auc':[.77],'brier':[.19],'floor':[.71]},index=pd.Index([SELECTED],name='model')).to_csv(run/'comparison.csv')
                pd.DataFrame({'validation_f1':[.74]},index=pd.Index([1],name='fold')).to_csv(run/f'{SELECTED}_fold_scores.csv')
                oof.to_csv(run/f'{SELECTED}_oof.csv',index=False); save_pipeline(fold,run/'selected_fold_1.joblib')
                with patch.object(fc,'prepare_task_data',return_value=data), patch.object(fc,'temporal_folds',return_value=folds), patch.object(fc.cm,'build_configured_pipeline',return_value=pipe):
                    with patch.object(sys,'argv',['scripts/finalize_classification.py','--run-dir',str(run),'--check-only']): fc.main()
                    out=run/'final_deployment'; self.assertFalse(out.exists())
                    with patch.object(sys,'argv',['scripts/finalize_classification.py','--run-dir',str(run)]):
                        fc.main()
                        with self.assertRaises(FileExistsError): fc.main()
                    self.assertFalse((out/'submission.csv').exists() or (out/'classification_pipeline.joblib').exists(),
                                     'the finalisation makes no second delivery model or Kaggle file')
                    self.assertEqual(len(pd.read_csv(out/'locked_test_metrics.csv')),1)
                    self.assertEqual((out/'config_classification_final.yaml').read_bytes(),(run/'frozen_config.yaml').read_bytes())
                    self.assertTrue((out/'manifest.json').exists())
                    # a comparison that disagrees with its own fold scores is rejected
                    pd.DataFrame({'validation_f1':[.70]},index=pd.Index([1],name='fold')).to_csv(run/f'{SELECTED}_fold_scores.csv')
                    with patch.object(sys,'argv',['scripts/finalize_classification.py','--run-dir',str(run),'--check-only']):
                        with self.assertRaises(ValueError): fc.main()
            finally: os.chdir(prev)

if __name__=='__main__': unittest.main(verbosity=2)
