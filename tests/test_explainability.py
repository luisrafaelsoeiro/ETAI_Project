"""Checks for Block C utilities; run from project root."""
import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from classification.probability import ThresholdClassifier
from classification.explainability import campaign, campaign_curve, gains, check_oof, model_space

class ExplainabilityTests(unittest.TestCase):
    def test_campaign(self):
        y=np.array([0,1,0,1]); target=np.array([1,1,0,0],bool)
        self.assertAlmostEqual(campaign(y,target,1000,50,.2)['profit_per_1000'],25000)
        self.assertEqual(campaign(y,np.zeros(4,bool),1000)['profit_per_1000'],0)
        self.assertEqual(campaign_curve(y,[.1,.2,.3,.4],[0,.5],value=1000).iloc[0].share_targeted,0)
    def test_gains_ties(self):
        share,capture=gains([0,1,1,0],[.1,.1,.9,.9])
        np.testing.assert_allclose(share,[0,.5,1]); np.testing.assert_allclose(capture,[0,.5,1])
    def test_oof_guards(self):
        X=pd.DataFrame({'a':[1,2,3,4]}); y=pd.Series([0,1,1,0]); dates=pd.Series(pd.date_range('2020-01-01',periods=4))
        folds=[(np.array([0,1]),np.array([2,3]))]
        d=pd.DataFrame({'position':[2,3],'fold':[1,1],'date':dates.iloc[2:].to_numpy(),'y':[1,0],'probability':[.6,.4],'threshold':[.5,.5],'prediction':[1,0]})
        check_oof(d,X,y,dates,folds)
        d.loc[0,'y']=0
        with self.assertRaises(AssertionError): check_oof(d,X,y,dates,folds)
    def test_model_space(self):
        X=pd.DataFrame({'a':[1.,2.,3.,4.],'b':[2.,1.,4.,3.]}); y=[0,0,1,1]
        fitted=ThresholdClassifier(Pipeline([('scale',StandardScaler()),('model',LogisticRegression())])).fit(X,y)
        z,names,prob=model_space(fitted,X,{'numeric_features':['a','b'],'categorical_features':[]})
        self.assertEqual(names,['a','b']); np.testing.assert_allclose(prob(z),fitted.predict_proba(X)[:,1])

if __name__=='__main__': unittest.main(verbosity=2)
