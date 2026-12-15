"""Block E: exact OOF estimators, explanation spaces and optional end-of-run outputs."""
import sys, tempfile, unittest, importlib.util
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import VotingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from classification.probability import ThresholdClassifier, TemporalCalibratedClassifier
from classification.model import build_model
from classification.selection import evaluate_candidate
from classification.automated_explainability import (explanation_space, fixed_oof_table, verify_models,
    archive_and_explain, development_fingerprint, run_explanations)
from src.evaluate import temporal_folds, cross_validate_with_oof
from src.tuning import nested_cross_validate
from src.pipeline import load_pipeline

class AutomatedExplainabilityTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(42)
        self.X=pd.DataFrame({'x':rng.normal(size=480),'z':rng.normal(size=480),'date':pd.date_range('2016-01-01',periods=480,freq='7D')})
        self.y=pd.Series((self.X.x+self.X.z*.3+rng.normal(size=480)>.2).astype(int))
        self.dates=self.X.date; self.folds=temporal_folds(self.dates,3,90)
    def pipe(self, model=None):
        return Pipeline([('prep',ColumnTransformer([('numeric',StandardScaler(),['x','z'])])),('model',LogisticRegression() if model is None else model)])
    def base(self): return ThresholdClassifier(self.pipe(),threshold=.4)
    def p(self,m,X): return m.predict_proba(X)[:,1]
    def fixed(self):
        scores,oof,models=cross_validate_with_oof(self.base(),self.X,self.y,self.folds,{'f1':'f1'},self.p,keep_models=True)
        return fixed_oof_table(oof,self.y,self.dates,self.folds,models),models
    def test_cv_retains_exact_models_and_old_api(self):
        oof,models=self.fixed(); verify_models(self.X,self.y,self.dates,self.folds,models,oof)
        a=cross_validate_with_oof(self.base(),self.X,self.y,self.folds,{'f1':'f1'},self.p)
        self.assertEqual(len(a),2)
        np.testing.assert_allclose(a[1].iloc[oof.position],oof.probability)
        bad=oof.copy(); bad.loc[0,'probability']+=.0002
        with self.assertRaises(AssertionError): verify_models(self.X,self.y,self.dates,self.folds,models,bad)
    def test_nested_fixed_retains_exact_models(self):
        scores,oof,models=nested_cross_validate(self.base(),self.X,self.y,self.dates,self.folds,3,90,{'f1':'f1','roc_auc':'roc_auc'},'roc_auc',{'model__C':{'type':'float','low':.1,'high':1.}},1,42,self.p,min_inner_train_rows=20,keep_models=True)
        table=fixed_oof_table(oof,self.y,self.dates,self.folds,models)
        verify_models(self.X,self.y,self.dates,self.folds,models,table)
    def test_recent_oof_retains_exact_models(self):
        task={'model':{'type':'logistic_regression'},'threshold':.5,'threshold_policy':{'mode':'recent_oof','months':18},'tuning':{'enabled':False,'inner_splits':3,'min_inner_train_rows':20}}
        scores,oof,models=evaluate_candidate(self.base(),self.X,self.y,self.dates,self.folds,task,90,keep_models=True)
        verify_models(self.X,self.y,self.dates,self.folds,models,oof)
        self.assertTrue(len(models)==3)
    def test_spaces_for_projection_svm_and_weighted_voting(self):
        svm=TemporalCalibratedClassifier(self.pipe(SVC()),date_column='date',gap_days=90)
        et=self.pipe(ExtraTreesClassifier(n_estimators=5,random_state=42))
        ob= self.pipe(build_model({'type':'oblique_random_forest','params':{'n_estimators':3,'n_components':2,'n_jobs':1}}))
        tree=self.pipe(build_model({'type':'oblique_tree','params':{'n_components':2}}))
        voting=VotingClassifier([('lr',self.pipe()),('svm',svm),('et',et)],voting='soft',weights=[1,2,3])
        for model in [self.pipe(),svm,ob,tree,voting]:
            with self.subTest(model=type(model).__name__):
                f=ThresholdClassifier(model).fit(self.X.iloc[:360],self.y.iloc[:360]); X=self.X.iloc[360:370]
                z,names,prob=explanation_space(f,X)
                np.testing.assert_allclose(prob(z),f.predict_proba(X)[:,1],atol=1e-8)
                self.assertEqual(z.shape[1],6 if model is voting else 2)
                if model is voting: self.assertTrue(all('::' in n for n in names))
    def test_fingerprint_detects_changes(self):
        a=development_fingerprint(self.X,self.y,self.dates,self.folds)
        X=self.X.copy(); X.iloc[0,0]+=1
        self.assertNotEqual(a,development_fingerprint(X,self.y,self.dates,self.folds))
    @unittest.skipUnless(importlib.util.find_spec('shap'),'SHAP not installed')
    def test_shap_files_and_archive_without_fit(self):
        oof,models=self.fixed()
        with tempfile.TemporaryDirectory() as d:
            with patch.object(ThresholdClassifier,'fit',side_effect=AssertionError('No fit during explanation')):
                out=archive_and_explain(d,self.X,self.y,self.dates,self.folds,models,oof,{'shap':True,'lime':False,'background_samples':4,'explain_samples_per_fold':2,'shap_permutations':1},'logistic_regression')
            for name in ['shap_values.csv','shap_importance.csv','shap_summary.png','shap_beeswarm.png','status.json']:
                self.assertTrue((out/name).is_file())
            rows=pd.read_csv(out/'shap_values.csv'); self.assertEqual(rows.position.nunique(),6)
            self.assertTrue(rows.scope.str.startswith('development OOF').all())
            self.assertIn('results/explain_<run>/',(out/'README.md').read_text(encoding='utf-8'))
            self.assertTrue(set(rows.position)<=set(oof.position)); saved=load_pipeline(Path(d)/'explainability_models/fold_1.joblib')
            np.testing.assert_allclose(saved.predict_proba(self.X.iloc[self.folds[0][1]]),models[0].predict_proba(self.X.iloc[self.folds[0][1]]))
    @unittest.skipUnless(importlib.util.find_spec('shap'),'SHAP not installed')
    def test_shap_weighted_voting(self):
        voting=VotingClassifier([('lr',self.pipe()),('svm',TemporalCalibratedClassifier(self.pipe(SVC()),date_column='date',gap_days=90)),('et',self.pipe(ExtraTreesClassifier(n_estimators=5,random_state=42)))],voting='soft',weights=[1,2,3])
        folds=self.folds[-1:]
        _,oof,models=cross_validate_with_oof(ThresholdClassifier(voting),self.X,self.y,folds,{'f1':'f1'},self.p,keep_models=True)
        table=fixed_oof_table(oof,self.y,self.dates,folds,models)
        with tempfile.TemporaryDirectory() as d:
            out=run_explanations(d,self.X,self.y,self.dates,folds,models,table,{'shap':True,'lime':False,'background_samples':4,'explain_samples_per_fold':2,'shap_permutations':1},'blend_lr_svm_et')
            rows=pd.read_csv(out/'shap_values.csv')
            self.assertEqual(len(rows),12)
            self.assertEqual(set(rows.feature.str.split('::').str[0]),{'lr','svm','et'})
            for _,r in rows.groupby('position'):
                self.assertAlmostEqual(r.shap.sum()+r.base_probability.iloc[0],r.probability.iloc[0],places=5)
    @unittest.skipUnless(importlib.util.find_spec('lime'),'LIME not installed')
    def test_lime_files(self):
        oof,models=self.fixed()
        with tempfile.TemporaryDirectory() as d:
            out=run_explanations(d,self.X,self.y,self.dates,self.folds,models,oof,{'shap':False,'lime':True,'lime_samples_per_fold':1,'lime_num_samples':100,'lime_background_samples':20},'logistic_regression')
            p=pd.read_csv(out/'lime_profiles.csv'); self.assertEqual(len(p),3)
            self.assertTrue(set(p.position)<=set(oof.position)); self.assertTrue((out/'lime_explanations.csv').exists())

    @unittest.skipUnless(importlib.util.find_spec('shap'),'SHAP not installed')
    def test_lime_failure_keeps_shap(self):
        """Point 1: one method failing keeps the other's files; status 'partial'; then raises."""
        import json
        import classification.automated_explainability as ae
        oof,models=self.fixed()
        with tempfile.TemporaryDirectory() as d:
            with patch.object(ae,'_calculate_lime',side_effect=RuntimeError('no lime')):
                with self.assertRaises(RuntimeError):
                    run_explanations(d,self.X,self.y,self.dates,self.folds,models,oof,{'shap':True,'lime':True,'background_samples':4,'explain_samples_per_fold':2,'shap_permutations':1},'logistic_regression')
            out=Path(d)/'explainability'
            self.assertTrue((out/'shap_values.csv').is_file())
            status=json.loads((out/'status.json').read_text(encoding='utf-8'))
            self.assertEqual(status['state'],'partial'); self.assertEqual(status['methods']['shap'],'complete')
            self.assertTrue(status['methods']['lime'].startswith('failed'))

if __name__=='__main__': unittest.main(verbosity=2)
