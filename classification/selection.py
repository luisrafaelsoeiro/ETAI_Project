"""Development-only model selection with nested temporal F1 decisions.

Outer validation labels never enter tuning, threshold fitting or calibration.
The final deployment threshold is a separate estimate from recent outer OOF rows.
"""
from copy import deepcopy
import numpy as np
import pandas as pd
from sklearn.base import clone, BaseEstimator, TransformerMixin
from sklearn.metrics import (f1_score, precision_score, recall_score, roc_auc_score,
                             brier_score_loss, log_loss, accuracy_score,
                             balanced_accuracy_score, average_precision_score)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from src.evaluate import corrected_ttest, holm_adjust, recent_window_start
from src.tuning import inner_temporal_folds, tune_pipeline
from classification.evaluate import SCORING


THRESHOLD_MODES = ("fixed", "recent_oof", "oof")


def threshold_window(policy):
    """Months of out-of-fold rows a threshold policy reads: None = all of them.

    fixed: no threshold is learned (classification.threshold is used as it is);
    recent_oof: the most recent `months` calendar months of out-of-fold rows;
    oof: every out-of-fold row.
    """
    mode = (policy or {}).get('mode', 'fixed')
    if mode not in THRESHOLD_MODES:
        raise ValueError(f"Unknown threshold_policy.mode {mode!r}. Options: {list(THRESHOLD_MODES)}")
    return (policy or {}).get('months', 18) if mode == 'recent_oof' else None


def choose_threshold(y, p, dates, months=18):
    """Maximise F1 on the available OOF rows (the most recent `months` calendar months, or
    all of them when `months` is None); deterministic tie -> nearest .5."""
    y, p, dates = np.asarray(y), np.asarray(p, float), pd.DatetimeIndex(dates)
    valid = np.isfinite(p)
    if not valid.any():
        raise ValueError('No OOF probabilities for threshold selection')
    start = (recent_window_start(pd.Series(dates[valid]), months) if months is not None
             else dates[valid].min())
    mask = valid & (dates >= start)
    y, p = y[mask], p[mask]
    if np.unique(y).size != 2:
        raise ValueError('Threshold window needs both classes')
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


def tuned_fold_model(pipeline, xt, yt, dt, task, gap, need_inner=False):
    """One outer fold's model choice, from its training rows only: the inner temporal folds
    (when tuning, a learned threshold or calibration needs them) and, with tuning enabled,
    the Optuna study on those inner folds. Returns (unfitted best pipeline, inner folds,
    best params, best inner score)."""
    tuning = task['tuning']; kind = task['model']['type']
    enabled = tuning.get('enabled', False) and kind != 'dummy'
    inner = inner_plan(dt, tuning, gap) if (enabled or need_inner) else None
    best = clone(pipeline); params = {}; inner_best = np.nan
    if enabled:
        best, study = tune_pipeline(best, xt, yt, inner, SCORING[tuning['metric']],
            tuning['search_spaces'][kind], tuning.get('nested_n_trials', tuning['n_trials']), tuning['random_state'])
        params, inner_best = study.best_params, study.best_value
    return best, inner, params, inner_best


def evaluate_candidate(pipeline, X, y, dates, folds, task, gap, *, calibration=False,
                       keep_models=False):
    """Shared by notebook and main. Optional calibration is diagnostic only."""
    dates = pd.Series(pd.to_datetime(dates).to_numpy(), index=X.index)
    kind = task['model']['type']
    policy = task.get('threshold_policy', {})
    months = threshold_window(policy)
    optimize = policy.get('mode', 'fixed') != 'fixed'
    rows, parts, models = [], [], []
    for fold, (tr, va) in enumerate(folds, 1):
        print(f'{kind}: outer fold {fold}/{len(folds)}', flush=True)
        xt, yt, dt = X.iloc[tr], y.iloc[tr], dates.iloc[tr]
        best, inner, params, inner_best = tuned_fold_model(pipeline, xt, yt, dt, task, gap,
                                                           need_inner=optimize or calibration)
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
    """Final study on development only; freeze the threshold from the outer OOF rows that
    `threshold_policy` names (none for mode fixed)."""
    best = clone(pipeline); study = None
    tuning = task['tuning']; kind = task['model']['type']
    if tuning.get('enabled', False) and kind != 'dummy':
        best, study = tune_pipeline(best, X, y, inner_plan(dates, tuning, gap), SCORING[tuning['metric']],
                                    tuning['search_spaces'][kind], tuning['n_trials'], tuning['random_state'])
    threshold = float(task.get('threshold', .5)); info = {}
    policy = task.get('threshold_policy', {})
    if policy.get('mode', 'fixed') != 'fixed' and kind != 'dummy':
        threshold, info = choose_threshold(oof.y, oof.probability, oof.date, threshold_window(policy))
    return best.set_params(threshold=threshold), study, threshold, info


def compare_threshold_policies(pipeline, X, y, dates, folds, task, gap, policies):
    """Nested test of decision-threshold policies, on the development set only.

    In every outer fold the hyperparameters are tuned once (as in `evaluate_candidate`) and
    the inner out-of-fold probabilities are computed once, from the fold's training rows.
    Each policy then takes its threshold from those inner rows only and is scored on the
    outer validation block, so no threshold sees the labels it is scored on. All policies
    share the same fitted model in a fold: the differences come from the threshold alone.

    `policies`: {name: threshold_policy}; a fixed policy may carry its own `threshold`
    (default classification.threshold). Each fold also reports 'hindsight', the best
    threshold on the validation block itself: an upper bound, not a policy.
    Returns one row per (fold, policy) with the threshold, the decision counts and scores.
    """
    dates = pd.Series(pd.to_datetime(dates).to_numpy(), index=X.index)
    windows = {name: threshold_window(policy) for name, policy in policies.items()}
    learned = any(policy.get('mode', 'fixed') != 'fixed' for policy in policies.values())
    rows = []
    for fold, (tr, va) in enumerate(folds, 1):
        print(f"threshold policies: outer fold {fold}/{len(folds)}", flush=True)
        xt, yt, dt = X.iloc[tr], y.iloc[tr], dates.iloc[tr]
        best, inner, params, _ = tuned_fold_model(pipeline, xt, yt, dt, task, gap, need_inner=learned)
        inner_p = inner_probabilities(best, xt, yt, inner) if learned else None
        p = clone(best).fit(xt, yt).predict_proba(X.iloc[va])[:, 1]
        yv = y.iloc[va].to_numpy()
        decisions = {}
        for name, policy in policies.items():
            if policy.get('mode', 'fixed') == 'fixed':
                decisions[name] = (float(policy.get('threshold', task.get('threshold', .5))), {})
            else:
                decisions[name] = choose_threshold(yt, inner_p, dt, windows[name])
        hindsight, _ = choose_threshold(yv, p, dates.iloc[va], None)
        decisions['hindsight'] = (hindsight, {})
        for name, (threshold, info) in decisions.items():
            pred = (p >= threshold).astype(int)
            tp = int(((pred == 1) & (yv == 1)).sum()); fp = int(((pred == 1) & (yv == 0)).sum())
            fn = int(((pred == 0) & (yv == 1)).sum())
            rows.append({'fold': fold, 'policy': name, 'threshold': threshold,
                         'window_n': info.get('n', 0), 'window_start': info.get('start'),
                         'validation_start': dates.iloc[va].min(), 'train_n': len(tr), 'validation_n': len(va),
                         'positive_rate': yv.mean(), 'predicted_positive_rate': pred.mean(),
                         'tp': tp, 'fp': fp, 'fn': fn, 'best_params': repr(params),
                         **{m: v for m, v in score_predictions(yv, p, pred).items()
                            if m in ('f1', 'precision', 'recall', 'accuracy', 'floor')}})
    return pd.DataFrame(rows)


def threshold_policy_summary(per_fold, reference):
    """Mean and pooled F1 of each policy from `compare_threshold_policies`, with the paired
    comparison against `reference` on the same folds (mean gain, folds better, corrected
    p-value). Pooled F1 = F1 of all validation rows together, as a single test period is scored."""
    ref = per_fold[per_fold.policy == reference].set_index('fold')
    rows = []
    for name, group in per_fold.groupby('policy', sort=False):
        g = group.set_index('fold').loc[ref.index]
        tp, fp, fn = g.tp.sum(), g.fp.sum(), g.fn.sum()
        rows.append({'policy': name, 'mean_f1': g.f1.mean(), 'std_f1': g.f1.std(ddof=1),
                     'pooled_f1': 2 * tp / (2 * tp + fp + fn), 'mean_threshold': g.threshold.mean(),
                     'mean_accuracy': g.accuracy.mean(), 'mean_recall': g.recall.mean(),
                     'mean_precision': g.precision.mean(), 'floor_f1': g.floor.mean(),
                     f'gain_vs_{reference}': (g.f1 - ref.f1).mean(),
                     'folds_better': int((g.f1 > ref.f1 + 1e-12).sum()),
                     'folds_worse': int((g.f1 < ref.f1 - 1e-12).sum()),
                     'p_corrected': (corrected_pvalue(g.f1, ref.f1, ref.train_n, ref.validation_n)
                                     if name != reference else np.nan)})
    table = pd.DataFrame(rows).set_index('policy')
    others = table.drop(index=[reference, 'hindsight'], errors='ignore')     # hindsight is a bound, not a policy
    table['p_corrected_holm'] = pd.Series(holm_adjust(others.p_corrected), index=others.index)
    return table


def corrected_pvalue(a, b, train_n, validation_n):
    """The p-value of the project's corrected t-test (`src.evaluate.corrected_ttest`), with the
    mean validation/training ratio of the folds' `train_n` / `validation_n`."""
    ratio = float(np.mean(np.asarray(validation_n, dtype=float) / np.asarray(train_n, dtype=float)))
    return corrected_ttest(np.asarray(a, dtype=float), np.asarray(b, dtype=float), test_train_ratio=ratio)['p_value']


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
    others = table.drop(index=reference)
    table['p_vs_lr_holm'] = pd.Series(holm_adjust(others.p_vs_lr), index=others.index)
    return table


def select_one_se(table, simplicity_order):
    """Rule of our first notebook-07 version (one naive SE = std/sqrt(k));
    kept so that recorded run can be reproduced. `select_model` (strict rule of 9-11 December)
    corrects the variance for overlapping folds; see docs/evaluation_corrections.md, section 5."""
    best = table.f1.idxmax(); cutoff = table.loc[best,'f1']-table.loc[best,'f1_se']
    eligible = table.index[table.f1 >= cutoff].tolist()
    chosen = next(name for name in simplicity_order if name in eligible)
    return chosen, best, float(cutoff), eligible


def select_model(results, simplicity_order, alpha=0.05, metric='f1'):
    """The strict decision rule of 9-11 December (the same as notebook 03), kept to reproduce the
    experiments of that period; the final rule (docs/evaluation_corrections.md, section 5) weighs the
    p-value together with the mean, consistency, gain size and simplicity.
    a more complex option replaces a simpler one only with a real gain -- a higher mean
    outer-fold score AND a Nadeau-Bengio corrected p-value below `alpha` on the same folds.
    Otherwise the simpler option stays: no proven gain, no extra complexity.

    Walks the predeclared `simplicity_order` (simplest first) and returns the first candidate
    that no other candidate beats in that way. `results`: {name: (fold scores, oof, models)}
    from `evaluate_candidate` on identical folds. Returns (chosen, highest mean, evidence):
    evidence holds, for every other candidate, its mean gain over the chosen one, the folds
    it wins and the corrected p-value.
    """
    names = [name for name in simplicity_order if name in results]
    missing = sorted(set(results) - set(names))
    if missing:
        raise ValueError(f'Candidates missing from the simplicity order: {missing}')
    scores = {name: results[name][0] for name in names}
    keys = ['train_n', 'validation_n', 'validation_start', 'validation_end']
    if any(not scores[name][keys].equals(scores[names[0]][keys]) for name in names):
        raise ValueError('Model comparison needs identical folds')
    column = 'validation_' + metric

    def gain(a, b):
        sa, sb = scores[a][column], scores[b][column]
        return sa.mean() - sb.mean(), corrected_pvalue(sa, sb, scores[b].train_n, scores[b].validation_n)

    def beaten(candidate):
        return any(gain(other, candidate)[0] > 0 and gain(other, candidate)[1] < alpha
                   for other in names if other != candidate)

    chosen = next((name for name in names if not beaten(name)), None)
    if chosen is None:                    # possible only with intransitive results: keep the best mean
        chosen = max(names, key=lambda name: scores[name][column].mean())
    best = max(names, key=lambda name: scores[name][column].mean())
    evidence = pd.DataFrame([{'model': other, f'mean_gain_vs_{chosen}': gain(other, chosen)[0],
                              'folds_better': int((scores[other][column].to_numpy() > scores[chosen][column].to_numpy()).sum()),
                              'p_corrected': gain(other, chosen)[1]}
                             for other in names if other != chosen]).set_index('model') if len(names) > 1 else pd.DataFrame()
    return chosen, best, evidence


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
