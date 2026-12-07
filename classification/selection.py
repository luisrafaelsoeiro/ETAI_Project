"""Development-only model selection with nested temporal F1 decisions.

Outer validation labels never enter tuning, threshold fitting or calibration.
The final deployment threshold is a separate estimate from recent outer OOF rows.
"""
from copy import deepcopy
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.base import clone, BaseEstimator, TransformerMixin
from sklearn.metrics import (f1_score, precision_score, recall_score, roc_auc_score,
                             brier_score_loss, log_loss, accuracy_score,
                             balanced_accuracy_score, average_precision_score)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from src.evaluate import recent_window_start
from src.tuning import inner_temporal_folds, tune_pipeline
from classification.evaluate import SCORING


def choose_threshold(y, p, dates, months=18):
    """Maximise F1 on recent available OOF dates; deterministic tie -> nearest .5."""
    y, p, dates = np.asarray(y), np.asarray(p, float), pd.DatetimeIndex(dates)
    valid = np.isfinite(p)
    if not valid.any():
        raise ValueError('No OOF probabilities for threshold selection')
    start = recent_window_start(pd.Series(dates[valid]), months)
    mask = valid & (dates >= start)
    y, p = y[mask], p[mask]
    if np.unique(y).size != 2:
        raise ValueError('Recent threshold window needs both classes')
    # All distinct attainable decisions, including predicting everyone/nobody.
    candidates = np.unique(np.r_[0., p, .5, 1.])
    order = np.argsort(p, kind='stable')
    ps, ys = p[order], y[order]
    cumulative = np.r_[0, np.cumsum(ys)]
    ix = np.searchsorted(ps, candidates, side='left')
    tp = cumulative[-1] - cumulative[ix]
    scores = 2 * tp / (len(y) - ix + cumulative[-1])
    tied = candidates[np.isclose(scores, scores.max(), atol=1e-12, rtol=0)]
    threshold = float(sorted(tied, key=lambda x: (abs(x-.5), x))[0])
    return threshold, {'start': str(start.date()), 'end': str(dates[mask].max().date()),
                       'n': int(mask.sum()), 'f1_in_sample': float(scores.max())}


def score_predictions(y, p, pred):
    y, p, pred = np.asarray(y), np.asarray(p), np.asarray(pred)
    both = np.unique(y).size == 2
    return {'f1': f1_score(y, pred, zero_division=0),
            'precision': precision_score(y, pred, zero_division=0),
            'recall': recall_score(y, pred, zero_division=0),
            'accuracy': accuracy_score(y, pred),
            'balanced_accuracy': balanced_accuracy_score(y, pred),
            'roc_auc': roc_auc_score(y, p) if both else np.nan,
            'average_precision': average_precision_score(y, p) if both else np.nan,
            'brier': brier_score_loss(y, p), 'log_loss': log_loss(y, p, labels=[0,1]),
            'floor': f1_score(y, np.ones(len(y), dtype=int), zero_division=0)}


def inner_plan(dates, tuning, gap):
    return inner_temporal_folds(pd.Series(dates), tuning.get('inner_splits', 3), gap,
                                tuning.get('min_inner_train_rows', 200))


def inner_probabilities(pipeline, X, y, folds):
    p = np.full(len(X), np.nan)
    for tr, va in folds:
        p[va] = clone(pipeline).fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[va])[:, 1]
    return p


def evaluate_candidate(pipeline, X, y, dates, folds, task, gap, *, calibration=False,
                       keep_models=False):
    """Shared by notebook and main. Optional calibration is diagnostic only."""
    dates = pd.Series(pd.to_datetime(dates).to_numpy(), index=X.index)
    tuning = task['tuning']; kind = task['model']['type']
    enabled = tuning.get('enabled', False) and kind != 'dummy'
    policy = task.get('threshold_policy', {})
    months = policy.get('months', 18)
    optimize = policy.get('mode', 'fixed') == 'recent_oof'
    rows, parts, models = [], [], []
    for fold, (tr, va) in enumerate(folds, 1):
        print(f'{kind}: outer fold {fold}/{len(folds)}', flush=True)
        xt, yt, dt = X.iloc[tr], y.iloc[tr], dates.iloc[tr]
        inner = inner_plan(dt, tuning, gap) if (enabled or optimize or calibration) else None
        best = clone(pipeline); params = {}; inner_best = np.nan
        if enabled:
            best, study = tune_pipeline(best, xt, yt, inner, SCORING[tuning['metric']],
                tuning['search_spaces'][kind], tuning.get('nested_n_trials', tuning['n_trials']), tuning['random_state'])
            params, inner_best = study.best_params, study.best_value
        threshold = float(task.get('threshold', .5)); info = {}
        if optimize and kind != 'dummy':
            threshold, info = choose_threshold(yt, inner_probabilities(best, xt, yt, inner), dt, months)
        best.set_params(threshold=threshold)
        fitted = clone(best).fit(xt, yt)
        p = fitted.predict_proba(X.iloc[va])[:, 1]
        pred = fitted.predict(X.iloc[va]); train_p = fitted.predict_proba(xt)[:, 1]
        row = {'fold': fold, 'train_n': len(tr), 'validation_n': len(va),
               'train_end': dt.max(), 'validation_start': dates.iloc[va].min(),
               'validation_end': dates.iloc[va].max(), 'threshold': threshold,
               'threshold_n': info.get('n', 0), 'threshold_start': info.get('start'),
               'threshold_end': info.get('end'), 'inner_best': inner_best,
               'best_params': repr(params)}
        row.update({'validation_'+k: v for k,v in score_predictions(y.iloc[va], p, pred).items()})
        row.update({'train_'+k: v for k,v in score_predictions(yt, train_p, fitted.predict(xt)).items()})
        part = pd.DataFrame({'position': va, 'date': dates.iloc[va].to_numpy(), 'fold': fold,
                             'y': y.iloc[va].to_numpy(), 'probability': p, 'prediction': pred,
                             'threshold': threshold})
        if calibration:
            # Disjoint latest inner validation block. Do not compare calibration on its fitting rows.
            a,b = inner[-1]
            base = clone(best).fit(xt.iloc[a], yt.iloc[a])
            calibrated = CalibratedClassifierCV(FrozenEstimator(base), method='sigmoid').fit(xt.iloc[b], yt.iloc[b])
            raw_p = base.predict_proba(X.iloc[va])[:, 1]
            cal_p = calibrated.predict_proba(X.iloc[va])[:, 1]
            row['calibration_raw_brier'] = brier_score_loss(y.iloc[va], raw_p)
            row['calibration_sigmoid_brier'] = brier_score_loss(y.iloc[va], cal_p)
            part['calibration_raw_probability'] = raw_p
            part['calibration_sigmoid_probability'] = cal_p
        rows.append(row); parts.append(part)
        if keep_models:
            models.append(fitted)
    oof = pd.concat(parts, ignore_index=True).sort_values('position').reset_index(drop=True)
    if oof.position.duplicated().any():
        raise ValueError('Outer validation rows must be unique')
    return pd.DataFrame(rows).set_index('fold'), oof, models


def final_configuration(pipeline, X, y, dates, task, gap, oof):
    """Final study on development only; freeze threshold from recent outer OOF."""
    best = clone(pipeline); study = None
    tuning = task['tuning']; kind = task['model']['type']
    if tuning.get('enabled', False) and kind != 'dummy':
        best, study = tune_pipeline(best, X, y, inner_plan(dates, tuning, gap), SCORING[tuning['metric']],
                                    tuning['search_spaces'][kind], tuning['n_trials'], tuning['random_state'])
    threshold = float(task.get('threshold', .5)); info = {}
    policy = task.get('threshold_policy', {})
    if policy.get('mode') == 'recent_oof' and kind != 'dummy':
        threshold, info = choose_threshold(oof.y, oof.probability, oof.date, policy.get('months', 18))
    return best.set_params(threshold=threshold), study, threshold, info


def corrected_pvalue(a, b, train_n, validation_n):
    """Approximate Nadeau-Bengio correction; expanding folds are not iid resamples."""
    d = np.asarray(a)-np.asarray(b); k = len(d)
    if k < 2: return np.nan
    variance = d.var(ddof=1)
    if variance <= 1e-24:
        return 1.0 if np.isclose(d.mean(), 0) else np.nan
    se = np.sqrt((1/k + np.mean(np.asarray(validation_n)/np.asarray(train_n)))*variance)
    return float(2*student_t.sf(abs(d.mean()/se), k-1))


def comparison_table(results, reference='logistic_regression'):
    ref = results[reference][0]; rows=[]
    for name, (scores, oof, _) in results.items():
        if not scores[['train_n','validation_n','validation_start','validation_end']].equals(
                ref[['train_n','validation_n','validation_start','validation_end']]):
            raise ValueError('Model comparison needs identical folds')
        rows.append({'model':name, **{m:scores['validation_'+m].mean() for m in
                     ('f1','precision','recall','roc_auc','brier','floor')},
                     'f1_std':scores.validation_f1.std(ddof=1),
                     'f1_se':scores.validation_f1.std(ddof=1)/np.sqrt(len(scores)),
                     'p_vs_lr':corrected_pvalue(scores.validation_f1, ref.validation_f1, ref.train_n, ref.validation_n)})
    table = pd.DataFrame(rows).set_index('model').sort_values('f1', ascending=False)
    # Holm-adjusted exploratory p-values versus LR (excluding the reference).
    valid = table.drop(index=reference).p_vs_lr.dropna().sort_values()
    adjusted = np.maximum.accumulate(np.minimum(1, valid.to_numpy()*np.arange(len(valid),0,-1)))
    table['p_vs_lr_holm'] = pd.Series(adjusted, index=valid.index)
    return table


def select_one_se(table, simplicity_order):
    """Predeclared complexity order; p-values are evidence, not proof of equivalence."""
    best = table.f1.idxmax(); cutoff = table.loc[best,'f1']-table.loc[best,'f1_se']
    eligible = table.index[table.f1 >= cutoff].tolist()
    chosen = next(name for name in simplicity_order if name in eligible)
    return chosen, best, float(cutoff), eligible


class GapTransform(TransformerMixin, BaseEstimator):
    """Diagnostic transform AFTER imputation, BEFORE scaling; fit cap on train only."""
    def __init__(self, column_index, method='log1p'):
        self.column_index = column_index; self.method = method
    def fit(self, X, y=None):
        values = np.asarray(X, float)[:, self.column_index]
        self.cap_ = float(np.nanquantile(values, .99))
        return self
    def transform(self, X):
        out = np.asarray(X, float).copy(); v = out[:, self.column_index]
        if self.method == 'log1p':
            if np.any(v < 0): raise ValueError('Gap must be nonnegative for log1p')
            out[:, self.column_index] = np.log1p(v)
        elif self.method == 'cap99': out[:, self.column_index] = np.minimum(v, self.cap_)
        else: raise ValueError(self.method)
        return out


class FirstPurchaseInteraction(TransformerMixin, BaseEstimator):
    """Append a flag × scaled current purchase value interaction after preprocessing."""
    def __init__(self, value_index, flag_index):
        self.value_index = value_index; self.flag_index = flag_index
    def fit(self, X, y=None): return self
    def transform(self, X):
        x = X.toarray() if hasattr(X, 'toarray') else np.asarray(X)
        return np.column_stack([x, x[:, self.value_index]*x[:, self.flag_index]])
