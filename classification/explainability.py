"""Development-only explanations and campaign diagnostics for nb07.

Explanations are in the fitted model's input space (after fold-local preprocessing),
not raw euro/day units. The original prediction function is checked before explaining.
The explanations of the final model (permutation importance, SHAP, LIME) are produced by
main.py with src/explain.py, which this module reuses for the model input.
"""
import numpy as np
import pandas as pd

from src.explain import model_input, model_probability


def model_space(fitted, X, recipe=None):
    """Return numeric feature matrix, names, and a class-1 probability callable.

    Names come from the fitted pipeline (`get_feature_names_out`), so they follow every
    active step (selection, anomaly score, indicators). For SVM, retain the fitted temporal
    sigmoid after the margin calculation. For projected trees, explain the original
    pre-projection features, not components. Voting blends are not supported (one
    preprocessing per member). `recipe` is no longer needed and is kept for old calls.
    """
    Z = model_input(fitted, X)
    probability = model_probability(fitted)
    np.testing.assert_allclose(probability(Z.to_numpy()), fitted.predict_proba(X)[:, 1], atol=1e-8, rtol=1e-7)
    return Z.to_numpy(), list(Z.columns), probability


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
