"""Small deterministic tests: run from project root, no real locked-test access."""
import sys, unittest, tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score
from classification.probability import ThresholdClassifier
from classification.selection import (choose_threshold,evaluate_candidate,final_configuration,comparison_table,
    select_one_se,select_model,GapTransform,corrected_pvalue,threshold_window,compare_threshold_policies,
    threshold_policy_summary)
from src.evaluate import temporal_folds
from src.pipeline import save_pipeline,load_pipeline

class SelectionTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(42)
        self.X=pd.DataFrame({'x':rng.normal(size=480)})
        self.y=pd.Series((self.X.x+rng.normal(size=480)>.2).astype(int))
        self.dates=pd.Series(pd.date_range('2016-01-01',periods=480,freq='7D'))
        self.folds=temporal_folds(self.dates,3,90)
        self.pipe=ThresholdClassifier(Pipeline([('model',LogisticRegression())]))
        self.task={'model':{'type':'logistic_regression'},'threshold':.5,'threshold_policy':{'mode':'recent_oof','months':18},
            'tuning':{'enabled':True,'metric':'roc_auc','n_trials':1,'nested_n_trials':1,'inner_splits':3,'min_inner_train_rows':20,'random_state':42,
                      'search_spaces':{'logistic_regression':{'model__C':{'type':'float','low':.1,'high':2.}}}}}
    def test_threshold_matches_brute_force(self):
        p=np.array([.1,.2,.3,.4,.5,.5,.9]); y=np.array([0,1,1,0,1,0,1]); dates=pd.date_range('2020-01-01',periods=len(p))
        t,info=choose_threshold(y,p,dates)
        self.assertAlmostEqual(f1_score(y,p>=t),max(f1_score(y,p>=x) for x in np.r_[0,p,1]))
        self.assertEqual(info['n'],len(p))
    def test_recent_window_excludes_old(self):
        p=[.1,.9,.2,.4]; y=[1,0,0,1]; dates=pd.to_datetime(['2018-01-01','2018-02-01','2020-01-01','2020-02-01'])
        t,info=choose_threshold(y,p,dates); self.assertEqual(info['n'],2); self.assertGreater(t,.2)
    def test_nested_and_frozen(self):
        scores,oof,models=evaluate_candidate(self.pipe,self.X,self.y,self.dates,self.folds,self.task,90,calibration=True,keep_models=True)
        self.assertEqual(len(models),3); self.assertTrue(scores.validation_brier.between(0,1).all())
        self.assertTrue(scores.calibration_sigmoid_brier.between(0,1).all())
        self.assertTrue((pd.to_datetime(scores.threshold_end)<scores.validation_start).all())
        self.assertEqual(len(oof),sum(len(v) for _,v in self.folds))
        np.testing.assert_array_equal(oof.prediction,(oof.probability>=oof.threshold).astype(int))
        best,study,t,info=final_configuration(self.pipe,self.X,self.y,self.dates,self.task,90,oof)
        self.assertEqual(best.threshold,t); self.assertEqual(len(study.trials),1)
        fitted=best.fit(self.X,self.y)
        with tempfile.TemporaryDirectory() as d:
            restored=load_pipeline(save_pipeline(fitted,Path(d)/'f.joblib'))
            np.testing.assert_array_equal(restored.predict(self.X),fitted.predict(self.X))
        table=comparison_table({'logistic_regression':(scores,oof,[]),'other':(scores.copy(),oof,[])})
        self.assertEqual(select_one_se(table,['logistic_regression','other'])[0],'logistic_regression')
    def test_outer_label_mutation(self):
        folds=self.folds[:1]; y=self.y.copy(); y.iloc[folds[0][1]]=1-y.iloc[folds[0][1]]
        a,pa,_=evaluate_candidate(self.pipe,self.X,self.y,self.dates,folds,self.task,90)
        b,pb,_=evaluate_candidate(self.pipe,self.X,y,self.dates,folds,self.task,90)
        np.testing.assert_allclose(pa.probability,pb.probability); self.assertEqual(a.threshold.iloc[0],b.threshold.iloc[0]); self.assertEqual(a.best_params.iloc[0],b.best_params.iloc[0])
    def test_cap_uses_training_only(self):
        t=GapTransform(0,'cap99').fit(np.array([[0.],[1.],[2.]])); self.assertLess(t.transform([[1000.]])[0,0],2.)
    def test_corrected_identical(self):
        self.assertEqual(corrected_pvalue([.7,.8],[.7,.8],[100,200],[50,50]),1.)
    def test_threshold_modes(self):
        self.assertIsNone(threshold_window({'mode':'oof'})); self.assertIsNone(threshold_window({'mode':'fixed'}))
        self.assertEqual(threshold_window({'mode':'recent_oof','months':6}),6)
        with self.assertRaises(ValueError): threshold_window({'mode':'recent'})
        p=[.1,.9,.2,.4]; y=[1,0,0,1]; dates=pd.to_datetime(['2018-01-01','2018-02-01','2020-01-01','2020-02-01'])
        self.assertEqual(choose_threshold(y,p,dates,None)[1]['n'],4)   # all OOF rows
    def test_fixed_policy_in_nested_protocol(self):
        task={**self.task,'threshold_policy':{'mode':'fixed'},'threshold':.5}
        scores,oof,_=evaluate_candidate(self.pipe,self.X,self.y,self.dates,self.folds,task,90)
        self.assertTrue((scores.threshold==.5).all()); self.assertTrue((oof.threshold==.5).all())
        best,study,t,info=final_configuration(self.pipe,self.X,self.y,self.dates,task,90,oof)
        self.assertEqual((t,info,best.threshold),(.5,{},.5)); self.assertEqual(len(study.trials),1)
    def test_compare_threshold_policies(self):
        policies={'fixed_0.5':{'mode':'fixed','threshold':.5},'recent':{'mode':'recent_oof','months':18},'all':{'mode':'oof'}}
        per_fold=compare_threshold_policies(self.pipe,self.X,self.y,self.dates,self.folds,self.task,90,policies)
        self.assertEqual(set(per_fold.policy),set(policies)|{'hindsight'})
        self.assertTrue((per_fold[per_fold.policy=='fixed_0.5'].threshold==.5).all())
        for _,fold in per_fold.groupby('fold'):          # hindsight is the best F1 on the block itself
            self.assertGreaterEqual(fold.set_index('policy').f1['hindsight']+1e-12,fold.f1.max())
            self.assertEqual(fold.best_params.nunique(),1)   # one tuned model per fold, shared by every policy
        # the learned thresholds equal the ones evaluate_candidate learns from the same inner rows
        scores,_,_=evaluate_candidate(self.pipe,self.X,self.y,self.dates,self.folds,self.task,90)
        np.testing.assert_allclose(per_fold[per_fold.policy=='recent'].threshold.to_numpy(),scores.threshold.to_numpy())
        summary=threshold_policy_summary(per_fold,'fixed_0.5')
        self.assertEqual(summary.loc['fixed_0.5','gain_vs_fixed_0.5'],0)
        f=per_fold[per_fold.policy=='all']
        self.assertAlmostEqual(summary.loc['all','pooled_f1'],2*f.tp.sum()/(2*f.tp.sum()+f.fp.sum()+f.fn.sum()))
    def test_select_model_rule(self):
        base=pd.DataFrame({'train_n':[100,200,300,400,500],'validation_n':[100]*5,
                           'validation_start':pd.date_range('2020-01-01',periods=5,freq='90D'),
                           'validation_end':pd.date_range('2020-03-01',periods=5,freq='90D'),
                           'validation_f1':[.70,.72,.71,.73,.70]})
        noisy=base.assign(validation_f1=[.73,.71,.74,.72,.72])            # higher mean, no real gain
        strong=base.assign(validation_f1=base.validation_f1+[.050,.052,.049,.051,.050])  # consistent gain
        results={'simple':(base,None,[]),'complex':(noisy,None,[])}
        chosen,best,evidence=select_model(results,['simple','complex'])
        self.assertEqual((chosen,best),('simple','complex')); self.assertGreater(evidence.loc['complex','p_corrected'],.05)
        chosen,_,evidence=select_model({'simple':(base,None,[]),'complex':(strong,None,[])},['simple','complex'])
        self.assertEqual(chosen,'complex'); self.assertLess(evidence.loc['simple','p_corrected'],.05)
        with self.assertRaises(ValueError): select_model(results,['simple'])
        with self.assertRaises(ValueError):
            select_model({'simple':(base,None,[]),'other':(base.assign(train_n=1),None,[])},['simple','other'])

if __name__=='__main__': unittest.main(verbosity=2)
