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
import finalize_classification as fc
from classification.probability import ThresholdClassifier
from src.pipeline import save_pipeline


class FinalizationTests(unittest.TestCase):
    def setUp(self):
        self.original = {'classification': {'model': {'type': fc.SELECTED, 'params': {}},
                         'threshold': .5, 'threshold_policy': {'mode':'recent_oof'},
                         'tuning': {'enabled': True, 'metric':'roc_auc'}},
                         'test_set': {'evaluate':False, 'refit_on_all_rows':False},
                         'cv': {'n_splits':1,'gap_days':90},
                         'data': {'date_column':'date','id_column':'ID','submission_id_column':'ID',
                                  'sample_submission_path':'sample.csv'}}
        self.original['classification']['target']='repeat_purchase_90d'
        self.frozen=deepcopy(self.original)
        self.frozen['classification'].update(frozen_model_type=fc.SELECTED,
            frozen_params={'estimator__model__C':.25}, threshold=fc.THRESHOLD,
            experiment_protocol='projection_v2_frozen_deployment')
        self.frozen['classification']['threshold_policy']['mode']='fixed'
        self.frozen['classification']['tuning']['enabled']=False
        self.trials=pd.DataFrame({'state':['COMPLETE']*40,'value':[.8]+[.7]*39,
                                  'params_estimator__model__C':[.25]+[.1]*39})

    def test_exact_frozen_settings(self):
        self.assertEqual(fc.validate_frozen(self.frozen,self.original,self.trials),{'estimator__model__C':.25})
        for key,value in [('threshold',.5),('frozen_params',{}),('frozen_params',{'estimator__model__C':.1})]:
            edited=deepcopy(self.frozen); edited['classification'][key]=value
            with self.assertRaises(ValueError): fc.validate_frozen(edited,self.original,self.trials)
        edited=deepcopy(self.frozen); edited['test_set']['evaluate']=True
        with self.assertRaises(ValueError): fc.validate_frozen(edited,self.original,self.trials)

    def test_unrelated_recipe_changes_rejected(self):
        edited=deepcopy(self.frozen); edited['cv']['gap_days']=0
        with self.assertRaises(ValueError): fc.validate_frozen(edited,self.original,self.trials)

    def test_marker_blocks_repeat(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'final_deployment'; fc.reserve_holdout(out,'abc')
            with self.assertRaises(FileExistsError): fc.reserve_holdout(out,'abc')

    def test_table_only_one_locked_row(self):
        c=pd.DataFrame({'f1':[.7392,.73]},index=pd.Index([fc.SELECTED,'svm'],name='model'))
        table=fc.final_comparison(c,{'f1':.75},fc.THRESHOLD,10)
        self.assertEqual(len(table),3)
        self.assertEqual(table.evaluation.eq('Locked test — frozen model').sum(),1)
        self.assertTrue(table.threshold.iloc[:2].isna().all())

    def test_synthetic_end_to_end_and_repeat_guard(self):
        # Real sklearn fit, real persistence and submission validation; only data
        # preparation / pipeline factory are mocked to keep this a tiny test.
        X=pd.DataFrame({'x':[-4,-3,-2,-1,1,2,3,4,5,6,7,8]})
        y=pd.Series([0,1,0,0,1,0,1,1,1,0,1,1]); dates=pd.Series(pd.date_range('2020-01-01',periods=12,freq='30D'))
        tr=np.arange(6); va=np.arange(6,12); folds=[(tr,va)]
        hold=pd.DataFrame({'x':[-1.5,-.5,.5,1.5]}); hy=pd.Series([0,0,1,1]); kag=pd.DataFrame({'x':[-2.,0.,2.]})
        pipe=ThresholdClassifier(Pipeline([('model',LogisticRegression(C=.25))]),threshold=fc.THRESHOLD)
        fold=ThresholdClassifier(Pipeline([('model',LogisticRegression(C=.25))]),threshold=fc.THRESHOLD).fit(X.iloc[tr],y.iloc[tr])
        prob=fold.predict_proba(X.iloc[va])[:,1]
        oof=pd.DataFrame({'position':va,'date':dates.iloc[va].to_numpy(),'y':y.iloc[va].to_numpy(), 'fold':1,'probability':prob,'threshold':fc.THRESHOLD,'prediction':(prob>=fc.THRESHOLD).astype(int)})
        data={'X_dev':X,'y_dev':y,'extras_dev':pd.DataFrame({'date':dates}), 'X_test':hold,'y_test':hy,
              'X_kaggle':kag,'extras_kaggle':pd.DataFrame({'ID':[10,11,12]}),'kaggle_raw':kag,'clientes':None,'preprocessing_config':{}}
        prev=Path.cwd()
        with tempfile.TemporaryDirectory() as d:
            try:
                os.chdir(d); run=Path('results')/fc.SOURCE_RUN; run.mkdir(parents=True)
                for name,val in [('experiment_config.yaml',self.original),('frozen_config.yaml',self.frozen)]:
                    (run/name).write_text(yaml.safe_dump(val),encoding='utf-8')
                self.trials.to_csv(run/'final_optuna_trials.csv',index=False)
                pd.DataFrame({'f1':[.7392262783394996],'precision':[.66],'recall':[.83],'roc_auc':[.77],'brier':[.19],'floor':[.71]},index=pd.Index([fc.SELECTED],name='model')).to_csv(run/'comparison.csv')
                oof.to_csv(run/f'{fc.SELECTED}_oof.csv',index=False); save_pipeline(fold,run/'selected_fold_1.joblib')
                pd.DataFrame({'ID':[10,11,12],'repeat_purchase_90d':[0,0,0]}).to_csv('sample.csv',index=False)
                with patch.object(fc,'COUNTS',(12,4,3)), patch.object(fc,'prepare_task_data',return_value=data), patch.object(fc,'temporal_folds',return_value=folds), patch.object(fc.cm,'build_configured_pipeline',return_value=pipe), patch.object(fc,'predict_new_records',side_effect=lambda raw,cfg,task,model,customers:model.predict(raw)):
                    with patch.object(sys,'argv',['finalize_classification.py','--check-only']): fc.main()
                    out=run/'final_deployment'; self.assertFalse(out.exists())
                    with patch.object(sys,'argv',['finalize_classification.py']):
                        fc.main()
                        with self.assertRaises(FileExistsError): fc.main()
                    self.assertEqual(pd.read_csv(out/'submission.csv').ID.tolist(),[10,11,12])
                    self.assertEqual(len(pd.read_csv(out/'locked_test_metrics.csv')),1)
                    self.assertEqual((out/'config_classification_final.yaml').read_bytes(),(run/'frozen_config.yaml').read_bytes())
                    self.assertTrue((out/'manifest.json').exists())
            finally: os.chdir(prev)

if __name__=='__main__': unittest.main(verbosity=2)
