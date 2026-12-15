"""Finalise a completed classification run, without CV, Optuna or threshold selection.

    python finalize_classification.py --run-dir results/<run> [--check-only]

`--run-dir` is the archive of the run that chose the model: the folder `main.py` writes for
a tuned classifier (results/classification_<model>_<run>/) or a notebook-07 run
(results/nb07_projection_v2_<run>/). Both hold experiment_config.yaml, frozen_config.yaml,
comparison.csv, <model>_oof.csv, selected_fold_<i>.joblib and, when the experiment tuned the
model, final_optuna_trials.csv. A run with tuning off (a learned threshold only) has no study:
its frozen parameters are empty and the model must be the configured one.

The final model is fit on every eligible labelled row (data["X_labelled"]: development, gap
and locked-test rows), the same rows as `main.py --refit-on-all-rows`.

Nothing about the run is written in this script: the model, its parameters and threshold
come from the archived frozen_config.yaml, and are checked against the rest of the archive
(the Optuna study, the out-of-fold predictions, the saved fold models and the threshold
policy recomputed from those predictions). Run from the repository root. The root
config.yaml and the archived files are never modified.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from shutil import copy2

import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone

from classification import model as cm
from classification.explainability import check_oof
from classification.selection import choose_threshold, score_predictions, threshold_window
from src.evaluate import temporal_folds
from src.pipeline import (prepare_task_data, save_pipeline, load_pipeline,
                          predict_new_records)
from src.results import save_predictions

FROZEN_PROTOCOL = 'projection_v2_frozen_deployment'


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding='utf-8'))


def validate_frozen(frozen, original, trials):
    """Reject wrong runs/config edits rather than silently tuning or defaulting a parameter.

    Returns (model type, frozen parameters). With tuning on in the experiment, the frozen
    parameters must be exactly the parameters of the archived final study (`trials`) and match
    one of its best trials. With tuning off there is no study (`trials` may be None): the
    frozen parameters must be empty and the model the experiment's configured model.
    The two holdout flags (test_set.evaluate, refit_on_all_rows) are run options: they must be
    false here and may differ from the experiment."""
    task = frozen['classification']
    selected = task.get('frozen_model_type')
    if (not selected or task['model']['type'] != selected
            or task.get('experiment_protocol') != FROZEN_PROTOCOL
            or task['threshold_policy']['mode'] != 'fixed'
            or task['tuning']['enabled'] is not False
            or not 0 <= float(task['threshold']) <= 1):
        raise ValueError('Not a frozen deployment configuration.')
    if frozen['test_set']['evaluate'] or frozen['test_set']['refit_on_all_rows']:
        raise ValueError('Keep both holdout flags false in the archived frozen config.')
    params = task.get('frozen_params') or {}
    if original['classification'].get('tuning', {}).get('enabled', False):
        if trials is None:
            raise ValueError('The experiment tuned the model but final_optuna_trials.csv is missing.')
        searched = {c[len('params_'):] for c in trials.columns if c.startswith('params_')}
        if not params or set(params) != searched or any(v is None for v in params.values()):
            raise ValueError('Missing or invalid final Optuna parameters; do not use default values.')
        expected_trials = original['classification']['tuning'].get('n_trials')
        if len(trials) != expected_trials:
            raise ValueError(f'Expected the archived {expected_trials}-trial final study, found {len(trials)}.')
        complete = trials.loc[trials['state'].eq('COMPLETE')].dropna(subset=['value'])
        best = complete.loc[complete.value.eq(complete.value.max())]

        def same(column, value):
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return np.isclose(pd.to_numeric(best[column]), value, atol=1e-12, rtol=1e-10)
            return best[column].astype(str).eq(str(value)).to_numpy()
        if complete.empty or not np.logical_and.reduce([same(f'params_{k}', v) for k, v in params.items()]).any():
            raise ValueError('Frozen parameters do not match an optimal trial of the final study.')
    else:
        if params:
            raise ValueError('The experiment did not tune the model: frozen parameters must be empty.')
        if task['model'] != cm.resolve_model_config(original['classification']):
            raise ValueError('Without tuning the frozen model must be the experiment\'s configured model.')
    # Freezing changes only these fields. All remaining settings (including preprocessing,
    # data, splits, defaults, regression) must agree with the experiment.
    expected = deepcopy(original)
    t = expected['classification']
    for key in ('model', 'frozen_model_type', 'frozen_params', 'threshold', 'experiment_protocol'):
        t[key] = deepcopy(task[key])
    t['threshold_policy']['mode'] = 'fixed'
    t['tuning']['enabled'] = False
    expected['test_set']['evaluate'] = expected['test_set']['refit_on_all_rows'] = False
    if expected != frozen:
        raise ValueError('Frozen config differs from the original experiment beyond the allowed fields.')
    return selected, params


def check_threshold(original, frozen, oof):
    """The frozen threshold must be what the experiment's threshold policy gives on the
    archived out-of-fold predictions (or the configured value for a fixed policy)."""
    policy = original['classification'].get('threshold_policy', {})
    threshold = float(frozen['classification']['threshold'])
    if policy.get('mode', 'fixed') == 'fixed':
        expected = float(original['classification'].get('threshold', .5))
    else:
        expected, _ = choose_threshold(oof.y, oof.probability, oof.date, threshold_window(policy))
    if not np.isclose(threshold, expected, atol=1e-12, rtol=0):
        raise ValueError(f'Frozen threshold {threshold} is not the policy threshold {expected} of the archive.')
    return threshold


def check_comparison(comparison, selected, run):
    """The selected model is in the comparison and its mean F1 is its archived fold scores'."""
    if selected not in comparison.index:
        raise ValueError(f'{selected} is not in the archived model comparison.')
    scores_path = run / f'{selected}_fold_scores.csv'
    if scores_path.exists():
        scores = pd.read_csv(scores_path, index_col='fold', float_precision='round_trip')
        if not np.isclose(comparison.loc[selected, 'f1'], scores['validation_f1'].mean(), atol=1e-10, rtol=0):
            raise ValueError('Archived model comparison does not match the archived fold scores.')


def reserve_holdout(out, digest):
    """Exclusive local guard; no automatic retry after holdout scoring starts."""
    out.mkdir(parents=True, exist_ok=True)
    marker = out / 'locked_test_evaluation_started.json'
    with marker.open('x', encoding='utf-8') as f:
        json.dump({'started_utc': datetime.now(timezone.utc).isoformat(),
                   'frozen_config_sha256': digest}, f, indent=2)


def final_comparison(comparison, metrics, threshold, n, selected):
    table = comparison.reset_index().rename(columns={'index':'model'})
    table.insert(0, 'evaluation', 'Development — nested mean')
    table['threshold'] = np.nan  # fold-specific thresholds, not deployment threshold
    row = {'evaluation':'Locked test — frozen model', 'model':selected,
           'threshold':threshold, 'n':n, **metrics}
    return pd.concat([table, pd.DataFrame([row])], ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run-dir', type=Path, required=True,
                        help='Archive of the run that chose the model (see above).')
    parser.add_argument('--check-only', action='store_true', help='Validate archive and split; do not fit or evaluate.')
    args = parser.parse_args()
    run = args.run_dir.resolve()
    out = run / 'final_deployment'
    frozen_path = run / 'frozen_config.yaml'
    frozen = read_yaml(frozen_path)
    original = read_yaml(run / 'experiment_config.yaml')
    trials_path = run / 'final_optuna_trials.csv'
    trials = pd.read_csv(trials_path, float_precision='round_trip') if trials_path.exists() else None
    selected, params = validate_frozen(frozen, original, trials)
    comparison = pd.read_csv(run / 'comparison.csv', index_col=0, float_precision='round_trip')
    check_comparison(comparison, selected, run)
    data = prepare_task_data(frozen, 'classification')
    X, y = data['X_dev'], data['y_dev']
    counts = (len(X), len(data['X_test']), len(data['X_kaggle']), len(data['X_labelled']))
    task = frozen['classification']; cfg = frozen['data']; date = cfg['date_column']
    gap = frozen['cv']['gap_days']; dates = data['extras_dev'][date]
    folds = temporal_folds(dates, frozen['cv']['n_splits'], gap)
    oof = pd.read_csv(run / f'{selected}_oof.csv', parse_dates=['date'], float_precision='round_trip')
    check_oof(oof, X, y, dates, folds)          # same development rows, labels, dates and folds
    threshold = check_threshold(original, frozen, oof)
    # Check that the selected saved estimators still match the archive (no holdout labels).
    indexed = oof.set_index('position')
    for i, (_, va) in enumerate(folds, 1):
        model = load_pipeline(run / f'selected_fold_{i}.joblib')
        np.testing.assert_allclose(model.predict_proba(X.iloc[va])[:,1], indexed.loc[va,'probability'].to_numpy(), atol=1e-7, rtol=1e-6)
    pipe = cm.build_configured_pipeline(data['preprocessing_config'], cm.resolve_model_config(task), task, date, gap)
    applied = pipe.get_params(deep=True)
    if any(applied.get(name) != value for name, value in params.items()) or pipe.threshold != threshold:
        raise ValueError('Frozen parameters or threshold were not applied.')
    print(f'Validated {run.name}: {selected}, counts (development, locked test, test.csv, final fit)={counts}, '
          f'params={params}, threshold={threshold}')
    if args.check_only:
        print('Check only: no fitting, no locked-test evaluation, no submission.')
        return
    if (out/'locked_test_evaluation_started.json').exists():
        raise FileExistsError(f'Locked-test evaluation already started: {out}. Do not repeat; inspect the saved report.')
    # Freeze all decisions before the holdout; no CV or Optuna in this command.
    dev_model = clone(pipe).fit(X, y)
    digest = hashlib.sha256(frozen_path.read_bytes()).hexdigest()
    reserve_holdout(out, digest)
    p = dev_model.predict_proba(data['X_test'])[:,1]
    pred = (p >= threshold).astype(int)
    metrics = score_predictions(data['y_test'], p, pred)
    row = {'evaluation':'Locked test — frozen model','model':selected,
           'n':counts[1], 'threshold':threshold, **metrics}
    pd.DataFrame([row]).to_csv(out/'locked_test_metrics.csv', index=False)
    final_comparison(comparison, metrics, threshold, counts[1], selected).to_csv(out/'final_comparison.csv', index=False)
    print(pd.DataFrame([row]).to_string(index=False), flush=True)
    # Do NOT use metrics to make further decisions. The following fit uses the
    # identical unfitted template, on every eligible labelled row (development, gap and
    # locked-test rows), as main.py --refit-on-all-rows does.
    final = clone(pipe).fit(data['X_labelled'], data['y_labelled'])
    model_path = save_pipeline(final, out/'classification_pipeline.joblib')
    loaded = load_pipeline(model_path)
    predictions = loaded.predict(data['X_kaggle'])
    np.testing.assert_array_equal(predictions, final.predict(data['X_kaggle']))
    np.testing.assert_array_equal(predictions[:1], predict_new_records(data['kaggle_raw'].head(1), frozen, 'classification', loaded, data['clientes']))
    submission = out/'submission.csv'
    saved = save_predictions(submission, data['extras_kaggle'][cfg['id_column']], predictions,
                             cfg['submission_id_column'], task['target'], cfg['sample_submission_path'])
    # Preserve the frozen config byte-for-byte, including both false holdout flags.
    copy2(frozen_path, out/'config_classification_final.yaml')
    manifest = {'source_run':run.name,'model':selected,'frozen_params':params,'threshold':threshold,
                'development_n':counts[0],'locked_test_n':counts[1], 'final_fit_n':counts[3],
                'kaggle_n':counts[2], 'predicted_returners':int(saved[task['target']].sum()),
                'frozen_config_sha256':digest,'submission_sha256':hashlib.sha256(submission.read_bytes()).hexdigest()}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    report = '# Final classification — frozen deployment\n\n' + (
        f'Source: `{run.name}`. {selected}, parameters {params!r}, threshold={threshold!r}. '
        'No further tuning or model selection. The historical workflow previously inspected this holdout; it is not an untouched independent test.\n\n'
        '| Evaluation | F1 | Precision | Recall | ROC-AUC | Brier | Always-returns F1 |\n|---|---:|---:|---:|---:|---:|---:|\n')
    for title, m in [('Development (nested mean)',comparison.loc[selected]),('Locked test (frozen model)',metrics)]:
        report += '| '+title+' | '+' | '.join(f'{m[k]:.4f}' for k in ['f1','precision','recall','roc_auc','brier','floor'])+' |\n'
    report += f'\nFinal fit: {manifest["final_fit_n"]} eligible labelled rows (development, gap and locked-test rows). Kaggle: {len(saved)} binary predictions, sample IDs and order checked; {manifest["predicted_returners"]} predicted returners. No Kaggle score is available from the local run.\n'
    (out/'final_report.md').write_text(report,encoding='utf-8')
    doc = Path('docs/experiments/final_classification.md'); doc.parent.mkdir(parents=True,exist_ok=True)
    doc.write_text(report,encoding='utf-8')
    print(f'Final Kaggle file: {submission}\nSaved model: {model_path}\nReport: {doc}')


if __name__ == '__main__':
    main()
