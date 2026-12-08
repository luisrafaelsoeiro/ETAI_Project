"""Development-only explanations and campaign diagnostics for nb07.

Explanations are in the fitted model's input space (after fold-local preprocessing),
not raw euro/day units. The original prediction function is checked before explaining.
"""
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from classification.probability import TemporalCalibratedClassifier


def model_space(fitted, X, recipe):
    """Return numeric feature matrix, names, and a class-1 probability callable.

    For SVM, retain the fitted temporal sigmoid after the margin calculation.
    For projected trees, explain the original pre-projection features, not components.
    """
    base = fitted.estimator_
    svm = isinstance(base, TemporalCalibratedClassifier)
    pipeline = base.estimator_ if svm else base
    if not isinstance(pipeline, Pipeline):
        raise ValueError('This explanation helper supports individual models, not voting ensembles')
    z = pipeline[:-1].transform(X)
    z = z.toarray() if hasattr(z, 'toarray') else np.asarray(z, dtype=float)
    names = (list(recipe['numeric_features']) + list(recipe['categorical_features']) +
             ['missing:' + s for s in recipe.get('mnar_indicator_sources', [])] +
             list(recipe.get('flag_features', [])))
    if len(names) != z.shape[1] or recipe.get('selection', {}).get('method', 'none') != 'none' or recipe.get('anomaly', {}).get('method', 'none') != 'none':
        raise ValueError('Feature labels must be adapted to the active preprocessing recipe')
    estimator = pipeline.steps[-1][1]
    def probability(a):
        a = np.asarray(a, dtype=float)
        if svm:
            margins = estimator.decision_function(a).reshape(-1, 1)
            return base.calibrator_.predict_proba(margins)[:, 1]
        return estimator.predict_proba(a)[:, 1]
    np.testing.assert_allclose(probability(z), fitted.predict_proba(X)[:, 1], atol=1e-8, rtol=1e-7)
    return z, names, probability


def campaign(y, target, value, cost=50., uplift=.10):
    y = np.asarray(y); target = np.asarray(target, dtype=bool)
    if len(y) != len(target) or not len(y) or not np.isin(y, [0,1]).all():
        raise ValueError('Expected aligned nonempty binary outcomes and targeting mask')
    if value < 0 or cost < 0 or not 0 <= uplift <= 1:
        raise ValueError('Invalid campaign assumptions')
    reached = ((y == 0) & target).sum()
    return {'profit_per_1000': 1000*(uplift*value*reached-cost*target.sum())/len(y),
            'share_targeted': target.mean(),
            'non_returners_reached': reached/max(1,(y==0).sum()),
            'wasted_incentives': ((y==1)&target).sum()/max(1,target.sum())}


def campaign_curve(y, p, thresholds, **kwargs):
    return pd.DataFrame([{'threshold':float(t), **campaign(y,np.asarray(p)<t,**kwargs)}
                         for t in thresholds]).set_index('threshold')


def gains(y,p):
    """Expected capture within tied score groups (no outcome-dependent tie breaking)."""
    y,p=np.asarray(y),np.asarray(p,float)
    if len(y)!=len(p) or not np.isfinite(p).all() or not (y==0).any():
        raise ValueError('Gains requires aligned finite scores and non-returners')
    d=pd.DataFrame({'score':p,'churn':y==0}).groupby('score',sort=True).churn.agg(['size','sum'])
    return np.r_[0,d['size'].cumsum()/len(y)], np.r_[0,d['sum'].cumsum()/(y==0).sum()]


def check_oof(oof, X, y, dates, folds):
    """Guard against stale artifacts or a changed development split/order."""
    pos=oof.position.to_numpy(dtype=int)
    if oof.position.duplicated().any() or not np.array_equal(np.sort(pos),np.sort(np.concatenate([v for _,v in folds]))):
        raise ValueError('OOF positions differ from current temporal folds')
    np.testing.assert_array_equal(oof.y.to_numpy(),y.iloc[pos].to_numpy())
    np.testing.assert_array_equal(pd.to_datetime(oof.date).to_numpy(),pd.to_datetime(dates.iloc[pos]).to_numpy())
    for i,(_,va) in enumerate(folds,1):
        np.testing.assert_array_equal(np.sort(oof.loc[oof.fold==i,'position']),np.sort(va))
    if not np.isfinite(oof.probability).all(): raise ValueError('Non-finite OOF probabilities')
    np.testing.assert_array_equal(oof.prediction,(oof.probability>=oof.threshold).astype(int))
