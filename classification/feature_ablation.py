"""
Feature ablation for classification (12 December 2026), development set only.

    python -m classification.feature_ablation [<variant> ...]    # default: every variant
    python -m classification.feature_ablation --summarize

Base: the classification recipe of config.yaml *before* the final model choice, that is, logistic
regression and no calendar columns (`classification.model_comparison.variant(config, calendar=False)`),
target encoding + MinMax + log1p. Protocol: the notebook 07 / main.py one (`evaluate_candidate`):
Optuna on ROC-AUC with 20 trials per outer fold on 3 inner temporal folds, threshold fixed at 0.5,
the 5 expanding temporal folds with a 90-day gap; the locked holdout is never read. Each variant
only changes the feature lists of a private copy of the configuration: it adds a group, re-adds a
column that config.yaml excludes, or drops one.

The ablation ran before the final model was chosen and is one input to that choice: the calendar
group was its only promising result (+0.008 F1, 4/5 folds, corrected p 0.46), which led to
`classification.calendar_study`. No variant has a corrected p below 0.27 (Holm: 1.0 for all).

Outputs (docs/experiments/feature_ablation_20261212/): <variant>.csv (per-fold scores) and
summary.csv (one row per variant against the baseline on the same folds).
"""
import argparse
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from classification.model_comparison import CALENDAR, variant
from classification.selection import corrected_pvalue, evaluate_candidate
from src.evaluate import temporal_folds
from src.pipeline import prepare_task_data
from src.tasks import get_task

DEFAULT_OUT = Path('docs/experiments/feature_ablation_20261212')

CUST_SAFE = ['years_as_customer', 'customer_since_before_records']           # derived from the purchase date
CUST_SNAPSHOT_NUM = ['profile_completeness']                                  # static master data (snapshot)
CUST_SNAPSHOT_CAT = ['country_or_region', 'commercial_region']
BEHAV = ['overdue_ratio', 'purchase_rate', 'count_share_90d', 'spend_trend', 'gap_variability',
         'spend_share_30d', 'spend_share_90d', 'ticket_vs_usual']
FIN = ['margin', 'margin_rate', 'discount_rate', 'avg_line_value', 'tax_rate']
EXCL_NUM = ['shipping_cost', 'invoice_count_current_purchase', 'global_discount_total']
EXCL_CAT = ['document_series', 'commercial_zone', 'warehouse']


def V(add_num=(), add_cat=(), readd=(), drop=()):
    return dict(add_num=list(add_num), add_cat=list(add_cat), readd=list(readd), drop=list(drop))


VARIANTS = {
    'baseline': V(),
    '+calendar': V(add_num=CALENDAR),
    '+customers_time_safe': V(add_num=CUST_SAFE),
    '+customers_with_snapshot': V(add_num=CUST_SAFE + CUST_SNAPSHOT_NUM, add_cat=CUST_SNAPSHOT_CAT),
    '+behaviour_ratios': V(add_num=BEHAV),
    '+financial_ratios': V(add_num=FIN),
    '+all_ratios': V(add_num=BEHAV + FIN),
    **{f'+excluded:{c}': V(readd=[c]) for c in EXCL_NUM + EXCL_CAT},
    '+all_excluded': V(readd=EXCL_NUM + EXCL_CAT),
    '-active_windows': V(drop=['active_windows']),
    '-is_first_purchase': V(drop=['is_first_purchase']),
    '-has_gap_history': V(drop=['has_gap_history']),
    '-both_flags': V(drop=['is_first_purchase', 'has_gap_history']),
    '+calendar+customers_safe+ratios': V(add_num=CALENDAR + CUST_SAFE + BEHAV + FIN),
    '+all_groups': V(add_num=CALENDAR + CUST_SAFE + CUST_SNAPSHOT_NUM + BEHAV + FIN, add_cat=CUST_SNAPSHOT_CAT,
                     readd=EXCL_NUM + EXCL_CAT),
}


def base_config(config):
    """The pre-decision recipe: logistic regression, no calendar columns, threshold fixed at 0.5."""
    config = variant(config, calendar=False)
    task = config['classification']
    task['model'] = {'type': 'logistic_regression', 'params': {}}
    task['threshold_policy'] = {'mode': 'fixed'}
    task['threshold'] = 0.5
    return config


def variant_config(base, spec):
    cfg = deepcopy(base)
    shared, task = cfg['preprocessing'], cfg['classification'].setdefault('preprocessing', {})
    for c in spec['readd']:
        for lst in (shared.setdefault('exclude_features', []), task.setdefault('exclude_features', [])):
            if c in lst:
                lst.remove(c)
    task['extra_numeric_features'] = list(task.get('extra_numeric_features', [])) + spec['add_num']
    task['extra_categorical_features'] = list(task.get('extra_categorical_features', [])) + spec['add_cat']
    task['exclude_features'] = list(task.get('exclude_features', [])) + spec['drop']
    return cfg


def file_name(name):
    return name.replace(':', '_') + '.csv'


def run(name, config_path, out):
    with open(config_path, encoding='utf-8') as file:
        config = yaml.safe_load(file)
    assert not config['test_set']['evaluate'] and not config['test_set']['refit_on_all_rows']
    cfg = variant_config(base_config(config), VARIANTS[name])
    package = get_task('classification')
    task = cfg['classification']
    task['model'] = package.model.resolve_model_config(task)
    data = prepare_task_data(cfg, 'classification')
    prep, X, y = data['preprocessing_config'], data['X_dev'], data['y_dev']
    date, gap = cfg['data']['date_column'], cfg['cv']['gap_days']
    dates = data['extras_dev'][date]
    folds = temporal_folds(dates, cfg['cv']['n_splits'], gap)
    pipe = package.model.build_configured_pipeline(prep, task['model'], task, date, gap)
    start = time.time()
    scores, _, _ = evaluate_candidate(pipe, X, y, dates, folds, task, gap)
    n_features = len(prep['numeric_features']) + len(prep['categorical_features']) + len(prep.get('flag_features', []))
    scores = scores.assign(variant=name, n_features=n_features, n_dev=len(X), seconds=time.time() - start)
    out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out / file_name(name))
    print(name, round(scores.validation_f1.mean(), 4), flush=True)
    return scores


def summarize(out):
    frames = {name: pd.read_csv(out / file_name(name)) for name in VARIANTS if (out / file_name(name)).exists()}
    if 'baseline' not in frames:
        raise SystemExit(f'No baseline.csv in {out}: run the baseline variant first.')
    base = frames['baseline']
    rows = []
    for name, s in frames.items():
        assert (s.train_n.to_numpy() == base.train_n.to_numpy()).all()
        assert (s.validation_n.to_numpy() == base.validation_n.to_numpy()).all()
        d = s.validation_f1.to_numpy() - base.validation_f1.to_numpy()
        rows.append({'variant': name, 'n_features': s.n_features.iloc[0],
                     'f1_mean': s.validation_f1.mean(), 'f1_std': s.validation_f1.std(ddof=1),
                     'delta_f1': d.mean(), 'folds_won': int((d > 1e-12).sum()), 'folds_lost': int((d < -1e-12).sum()),
                     'precision': s.validation_precision.mean(), 'recall': s.validation_recall.mean(),
                     'roc_auc': s.validation_roc_auc.mean(),
                     'p_corrected': (np.nan if name == 'baseline' else
                                     corrected_pvalue(s.validation_f1, base.validation_f1, base.train_n, base.validation_n)),
                     'fold_f1': ' '.join(f'{v:.3f}' for v in s.validation_f1)})
    table = pd.DataFrame(rows).set_index('variant')
    valid = table.p_corrected.dropna().sort_values()           # Holm step-down over the variants
    table['p_holm'] = pd.Series(np.maximum.accumulate(np.minimum(1, valid.to_numpy() * np.arange(len(valid), 0, -1))),
                                index=valid.index)
    table = table.sort_values('delta_f1', ascending=False)
    table.to_csv(out / 'summary.csv')
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('variants', nargs='*', choices=list(VARIANTS) + [[]], default=[])
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--summarize', action='store_true')
    args = parser.parse_args()
    if not args.summarize:
        for name in args.variants or list(VARIANTS):
            run(name, args.config, args.out)
    table = summarize(args.out)
    pd.set_option('display.width', 250)
    print(table.drop(columns='fold_f1').round(4).to_string())


if __name__ == '__main__':
    main()
