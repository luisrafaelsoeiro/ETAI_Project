"""
The 2 x 2 comparison that chose the final classifier (2026-12-12): model (logistic regression,
oblique random forest) x calendar columns (without, with), development set only.

    python -m classification.calendar_study [--arms lr lr_calendar orf orf_calendar] [--seeds 42 1 2 3]
    python -m classification.calendar_study --summarize

Every arm uses `classification.model_comparison.run_model`: the notebook 07 protocol (5 expanding
temporal folds, 90-day gap, Optuna on inner temporal folds of each outer training set, thresholds
from inner out-of-fold rows only), scored at the fixed threshold 0.5 and with the learned-threshold
policies for reference. The oblique random forest is randomised, so it runs with 4 seeds (42, the
project seed, plus 1, 2, 3); logistic regression is deterministic and runs once. The locked holdout
is never read.

This comparison was motivated by results already seen (the algorithm comparison, the seed check of
the oblique forest and a feature ablation on logistic regression), so it is exploratory. The summary
reports the mean and range over seeds, the folds won against logistic regression, the three most
recent folds and the Nadeau-Bengio corrected p-value as supporting evidence.

Outputs (docs/experiments/model_comparison_20261212/calendar_study/): <arm>_seed<k>_per_fold.csv,
<arm>_seed<k>_oof.csv, summary.csv, per_fold_mean.csv.
"""
import argparse
from pathlib import Path

import pandas as pd

from classification.model_comparison import load, run_model
from classification.selection import corrected_pvalue

ARMS = {'lr': ('logistic_regression', False), 'lr_calendar': ('logistic_regression', True),
        'orf': ('oblique_random_forest', False), 'orf_calendar': ('oblique_random_forest', True)}
SEEDS = [42, 1, 2, 3]
DEFAULT_OUT = Path('docs/experiments/model_comparison_20261212/calendar_study')


def seeds_for(arm, seeds):
    return [42] if ARMS[arm][0] == 'logistic_regression' else seeds


def run(config_path, arms, seeds, out):
    out.mkdir(parents=True, exist_ok=True)
    for arm in arms:
        kind, calendar = ARMS[arm]
        for seed in seeds_for(arm, seeds):
            config, data, dates, folds, date, gap = load(config_path, calendar, seed)
            per_fold = run_model(kind, config, data, dates, folds, date, gap, out)
            # run_model names its files after the model: give them the arm and seed.
            for suffix in ('per_fold', 'oof'):
                (out / f'{kind}_{suffix}.csv').replace(out / f'{arm}_seed{seed}_{suffix}.csv')
            print(f"{arm} seed {seed}: F1 {per_fold[per_fold.policy == 'fixed_0.5'].validation_f1.mean():.4f}", flush=True)


def summarize(out, policy='fixed_0.5'):
    scores = {}
    for path in sorted(out.glob('*_seed*_per_fold.csv')):
        arm, seed = path.name[:-len('_per_fold.csv')].rsplit('_seed', 1)
        d = pd.read_csv(path)
        scores[(arm, int(seed))] = d[d.policy == policy].set_index('fold').sort_index()
    if ('lr', 42) not in scores:
        raise SystemExit(f'No lr_seed42_per_fold.csv in {out}: run the lr arm there, then --summarize.')
    reference = scores[('lr', 42)]
    rows = []
    for (arm, seed), s in scores.items():
        gain = s.validation_f1 - reference.validation_f1
        rows.append({'arm': arm, 'seed': seed, 'mean_f1': s.validation_f1.mean(),
                     'gain_vs_lr': gain.mean(), 'folds_won_vs_lr': int((gain > 1e-12).sum()),
                     'p_corrected_vs_lr': (corrected_pvalue(s.validation_f1, reference.validation_f1,
                                                            reference.train_n, reference.validation_n)
                                           if arm != 'lr' else float('nan')),
                     'recent_3_folds_f1': s.validation_f1.iloc[-3:].mean(),
                     'last_fold_f1': s.validation_f1.iloc[-1]})
    table = pd.DataFrame(rows)
    order = list(ARMS)
    summary = (table.groupby('arm').agg(seeds=('seed', 'count'), mean_f1=('mean_f1', 'mean'),
                                        min_f1=('mean_f1', 'min'), max_f1=('mean_f1', 'max'),
                                        gain_vs_lr=('gain_vs_lr', 'mean'),
                                        recent_3_folds_f1=('recent_3_folds_f1', 'mean'),
                                        last_fold_f1=('last_fold_f1', 'mean'))
               .reindex([a for a in order if a in set(table.arm)]))
    per_fold = pd.DataFrame({arm: pd.concat([s.validation_f1 for (a, _), s in scores.items() if a == arm], axis=1).mean(axis=1)
                             for arm in summary.index})
    table.to_csv(out / 'by_seed.csv', index=False)
    summary.to_csv(out / 'summary.csv')
    per_fold.to_csv(out / 'per_fold_mean.csv')
    return table, summary, per_fold


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--arms', nargs='*', default=list(ARMS), choices=list(ARMS))
    parser.add_argument('--seeds', nargs='*', type=int, default=SEEDS)
    parser.add_argument('--summarize', action='store_true')
    args = parser.parse_args()
    if not args.summarize:
        run(args.config, args.arms, args.seeds, args.out)
        if 'lr' not in args.arms and not (args.out / 'lr_seed42_per_fold.csv').exists():
            return                     # a partial run (e.g. in parallel): summarise once all arms are in one folder
    table, summary, per_fold = summarize(args.out)
    print(table.round(4).to_string(index=False))
    print(summary.round(4).to_string())
    print(per_fold.round(4).to_string())


if __name__ == '__main__':
    main()
