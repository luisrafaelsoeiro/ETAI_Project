"""
Nested algorithm comparison for classification on the adopted recipe (config.yaml ->
classification.preprocessing: target + minmax + log1p), development set only.

    python -m classification.model_comparison [--models logistic_regression svm ...]
                                              [--out docs/experiments/model_comparison_20261212]
    python -m classification.model_comparison --summarize [--out ...]

Recipe: config.yaml's classification recipe without the calendar columns (they were adopted after this
comparison, see classification.calendar_study); --with-calendar keeps them, --seed changes the
random_state of the randomised models.

Protocol (the notebook 07 protocol, unchanged): the same 5 expanding temporal folds with a
90-day gap on the development rows; the locked historical holdout is never read. In every
outer fold, Optuna tunes ROC-AUC on inner temporal folds of the fold's training rows
(`tuning.nested_n_trials`), and the decision threshold is chosen from inner out-of-fold
probabilities of those training rows only. Each threshold policy in
`classification.threshold_policy_candidates` (fixed 0.5, F1-best on the last 18 months of
inner OOF rows, F1-best on all inner OOF rows) is then scored on the untouched outer block,
with the same fitted model. 'hindsight' (best threshold on the outer block itself) is an
upper bound, reported only for reference and never used to choose.

Each model writes <model>_per_fold.csv and <model>_oof.csv (outer probabilities), so the
summary can be rebuilt without refitting. `--summarize` applies the strict rule of 9-11 December
(`classification.selection.select_model`: a more complex candidate wins only with a higher
mean F1 and a Nadeau-Bengio corrected p < 0.05) to every policy separately. The final choice
(12 December) weighed these results with the final rule (docs/evaluation_corrections.md §9).
"""
import argparse
import json
import platform
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.base import clone

from classification import model as cm
from classification.selection import (choose_threshold, corrected_pvalue, inner_probabilities,
                                      score_predictions, select_model, threshold_window,
                                      tuned_fold_model)
from src.evaluate import temporal_folds
from src.pipeline import prepare_task_data

# notebook 07 section 2 candidates, plus the two boosting models the registry supports.
MODELS = ['logistic_regression', 'svm', 'oblique_tree', 'random_forest', 'extra_trees',
          'hist_gradient_boosting', 'xgboost', 'oblique_random_forest', 'blend_lr_svm_et']
# Predeclared simplicity order (simplest first), as in notebook 07; the boosting models sit
# after the single forests and before the oblique forest and the three-model blend.
SIMPLICITY = ['logistic_regression', 'oblique_tree', 'svm', 'random_forest', 'extra_trees',
              'hist_gradient_boosting', 'xgboost', 'oblique_random_forest', 'blend_lr_svm_et']
DEFAULT_OUT = Path('docs/experiments/model_comparison_20261212')


# The 7 purchase-date parts adopted with the final model on 2026-12-12 (classification.calendar_study).
# This comparison ran before that decision, so by default it removes them again (--with-calendar keeps them).
CALENDAR = ['purchase_month', 'purchase_weekday', 'purchase_quarter', 'purchase_month_sin',
            'purchase_month_cos', 'purchase_month_end', 'purchase_holiday_season']


def variant(config, calendar, seed=None):
    """A copy of config with or without the calendar columns and, optionally, another
    random_state for the randomised models (the tuning seed is unchanged)."""
    config = deepcopy(config)
    recipe = config['classification'].setdefault('preprocessing', {})
    extra = [c for c in recipe.get('extra_numeric_features', []) if c not in CALENDAR]
    recipe['extra_numeric_features'] = extra + (CALENDAR if calendar else [])
    if seed is not None:
        for params in config['classification']['model_defaults'].values():
            if isinstance(params, dict) and 'random_state' in params:
                params['random_state'] = seed
    return config


def load(config_path, calendar=False, seed=None):
    with open(config_path, encoding='utf-8') as file:
        config = variant(yaml.safe_load(file), calendar, seed)
    assert not config['test_set']['evaluate'] and not config['test_set']['refit_on_all_rows'], \
        'Development only: keep test_set.evaluate and refit_on_all_rows false'
    data = prepare_task_data(config, 'classification')
    date, gap = config['data']['date_column'], config['cv']['gap_days']
    dates = pd.Series(pd.to_datetime(data['extras_dev'][date]).to_numpy(), index=data['X_dev'].index)
    folds = temporal_folds(data['extras_dev'][date], config['cv']['n_splits'], gap)
    return config, data, dates, folds, date, gap


def candidate(config, kind, recipe, date, gap):
    task = deepcopy(config['classification'])
    task['model'] = {'type': kind, 'params': {}}
    task.pop('frozen_params', None); task.pop('frozen_model_type', None)
    spec = cm.resolve_model_config(task)
    return cm.build_configured_pipeline(recipe, spec, task, date, gap), task


def run_model(kind, config, data, dates, folds, date, gap, out):
    X, y = data['X_dev'], data['y_dev']
    pipeline, task = candidate(config, kind, data['preprocessing_config'], date, gap)
    policies = task['threshold_policy_candidates']
    rows, parts = [], []
    start = time.time()
    for fold, (tr, va) in enumerate(folds, 1):
        print(f'{kind}: outer fold {fold}/{len(folds)}', flush=True)
        xt, yt, dt = X.iloc[tr], y.iloc[tr], dates.iloc[tr]
        best, inner, params, inner_best = tuned_fold_model(pipeline, xt, yt, dt, task, gap, need_inner=True)
        inner_p = inner_probabilities(best, xt, yt, inner)          # training rows of this fold only
        fitted = clone(best).fit(xt, yt)
        p = fitted.predict_proba(X.iloc[va])[:, 1]
        yv = y.iloc[va].to_numpy()
        decisions = {}
        for name, policy in policies.items():
            if policy.get('mode', 'fixed') == 'fixed':
                decisions[name] = (float(policy.get('threshold', task.get('threshold', .5))), {})
            else:
                decisions[name] = choose_threshold(yt, inner_p, dt, threshold_window(policy))
        decisions['hindsight'] = (choose_threshold(yv, p, dates.iloc[va], None)[0], {})
        for name, (threshold, info) in decisions.items():
            pred = (p >= threshold).astype(int)
            rows.append({'model': kind, 'fold': fold, 'policy': name, 'threshold': threshold,
                         'threshold_window_n': info.get('n', 0), 'threshold_window_start': info.get('start'),
                         'train_n': len(tr), 'validation_n': len(va),
                         'train_end': dt.max(), 'validation_start': dates.iloc[va].min(),
                         'validation_end': dates.iloc[va].max(), 'inner_best_roc_auc': inner_best,
                         'best_params': repr(params),
                         **{'validation_' + m: v for m, v in score_predictions(yv, p, pred).items()}})
        parts.append(pd.DataFrame({'position': va, 'date': dates.iloc[va].to_numpy(), 'fold': fold,
                                   'y': yv, 'probability': p,
                                   **{f'threshold_{n}': t for n, (t, _) in decisions.items()
                                      if n != 'hindsight'}}))
    per_fold = pd.DataFrame(rows)
    oof = pd.concat(parts, ignore_index=True)
    per_fold.to_csv(out / f'{kind}_per_fold.csv', index=False)
    oof.to_csv(out / f'{kind}_oof.csv', index=False)
    print(f'{kind}: done in {time.time() - start:.0f}s', flush=True)
    return per_fold


def summarize(out, config):
    files = sorted(f for f in out.glob('*_per_fold.csv') if f.name != 'all_per_fold.csv')
    per_fold = pd.concat([pd.read_csv(f, parse_dates=['train_end', 'validation_start', 'validation_end'])
                          for f in files], ignore_index=True)
    models = [m for m in SIMPLICITY if m in set(per_fold.model)]
    policies = [p for p in per_fold.policy.unique() if p != 'hindsight']
    always = per_fold[(per_fold.model == models[0]) & (per_fold.policy == policies[0])].validation_floor.mean()
    tables, decisions = [], {}
    for policy in policies + ['hindsight']:
        part = per_fold[per_fold.policy == policy]
        results = {}
        for m in models:
            s = part[part.model == m].set_index('fold').sort_index()
            results[m] = (s, None, None)
        lr = results['logistic_regression'][0] if 'logistic_regression' in results else None
        for m in models:
            s = results[m][0]
            tables.append({'policy': policy, 'model': m, 'mean_f1': s.validation_f1.mean(),
                           'std_f1': s.validation_f1.std(ddof=1), 'mean_threshold': s.threshold.mean(),
                           'precision': s.validation_precision.mean(), 'recall': s.validation_recall.mean(),
                           'roc_auc': s.validation_roc_auc.mean(), 'brier': s.validation_brier.mean(),
                           'floor_f1': s.validation_floor.mean(),
                           'gain_vs_lr': (s.validation_f1 - lr.validation_f1).mean() if lr is not None else np.nan,
                           'folds_better_than_lr': int((s.validation_f1 > lr.validation_f1 + 1e-12).sum()) if lr is not None else np.nan,
                           'p_vs_lr': (corrected_pvalue(s.validation_f1, lr.validation_f1, lr.train_n, lr.validation_n)
                                       if lr is not None and m != 'logistic_regression' else np.nan)})
        if policy != 'hindsight':
            chosen, best, evidence = select_model(results, models)
            decisions[policy] = {'chosen': chosen, 'highest_mean': best,
                                 'evidence': evidence.reset_index().to_dict(orient='records')}
    table = pd.DataFrame(tables)
    table.to_csv(out / 'comparison.csv', index=False)
    per_fold.to_csv(out / 'all_per_fold.csv', index=False)
    # Policy comparison within each model (paired by fold, against fixed 0.5).
    rows = []
    ref_name = policies[0]
    for m in models:
        ref = per_fold[(per_fold.model == m) & (per_fold.policy == ref_name)].set_index('fold').sort_index()
        for policy in policies[1:]:
            s = per_fold[(per_fold.model == m) & (per_fold.policy == policy)].set_index('fold').sort_index()
            rows.append({'model': m, 'policy': policy, 'mean_f1': s.validation_f1.mean(),
                         f'gain_vs_{ref_name}': (s.validation_f1 - ref.validation_f1).mean(),
                         'folds_better': int((s.validation_f1 > ref.validation_f1 + 1e-12).sum()),
                         'folds_worse': int((s.validation_f1 < ref.validation_f1 - 1e-12).sum()),
                         'p_corrected': corrected_pvalue(s.validation_f1, ref.validation_f1, ref.train_n, ref.validation_n)})
    pd.DataFrame(rows).to_csv(out / 'threshold_policy_by_model.csv', index=False)
    (out / 'decisions.json').write_text(json.dumps({'always_returns_f1': always, **decisions}, indent=2, default=str),
                                        encoding='utf-8')
    return table, decisions, always


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--models', nargs='*', default=MODELS)
    parser.add_argument('--summarize', action='store_true')
    parser.add_argument('--with-calendar', action='store_true', help='keep the calendar columns (default: the recipe of this comparison, without them)')
    parser.add_argument('--seed', type=int, help='random_state of the randomised models (default: config, 42)')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        with open(args.config, encoding='utf-8') as file:
            config = yaml.safe_load(file)
        table, decisions, always = summarize(args.out, config)
        print(f'Always-returns F1: {always:.4f}')
        print(table.round(4).to_string(index=False))
        print(json.dumps({k: {'chosen': v['chosen'], 'highest_mean': v['highest_mean']} for k, v in decisions.items()}, indent=2))
        return
    config, data, dates, folds, date, gap = load(args.config, args.with_calendar, args.seed)
    task = config['classification']
    settings = {'recipe': task['preprocessing'], 'tuning': {k: task['tuning'][k] for k in
                ('enabled', 'metric', 'nested_n_trials', 'inner_splits', 'min_inner_train_rows', 'random_state')},
                'threshold_policies': task['threshold_policy_candidates'], 'models': MODELS,
                'simplicity_order': SIMPLICITY, 'development_rows': len(data['X_dev']),
                'folds': [{'fold': i, 'train_n': len(tr), 'validation_n': len(va),
                           'train_end': str(dates.iloc[tr].max().date()),
                           'validation_start': str(dates.iloc[va].min().date()),
                           'validation_end': str(dates.iloc[va].max().date())}
                          for i, (tr, va) in enumerate(folds, 1)],
                'gap_days': gap, 'n_features': len(data['preprocessing_config']['numeric_features']),
                'python': platform.python_version(), 'sklearn': sklearn.__version__}
    (args.out / 'settings.yaml').write_text(yaml.safe_dump(settings, sort_keys=False), encoding='utf-8')
    (args.out / 'experiment_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    for kind in args.models:
        run_model(kind, config, data, dates, folds, date, gap, args.out)


if __name__ == '__main__':
    main()
