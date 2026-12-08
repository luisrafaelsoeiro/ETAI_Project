"""Finalise the completed notebook-07 run, without CV, Optuna or threshold selection.

Run from the repository root. The archived frozen_config.yaml is authoritative.
The root config.yaml and original experiment files are never modified.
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
from classification.selection import score_predictions
from src.evaluate import temporal_folds
from src.pipeline import (prepare_task_data, save_pipeline, load_pipeline,
                          predict_new_records)
from src.results import save_predictions

SOURCE_RUN = 'nb07_projection_v2_20261207_114809_768751'
SELECTED = 'logistic_regression'
THRESHOLD = 0.3677463359032722
COUNTS = (5024, 1286, 986)


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding='utf-8'))


def validate_frozen(frozen, original, trials):
    """Reject wrong runs/config edits rather than silently tuning or defaulting C."""
    task = frozen['classification']
    if (task['model']['type'] != SELECTED or task.get('frozen_model_type') != SELECTED
            or task.get('experiment_protocol') != 'projection_v2_frozen_deployment'
            or task['threshold_policy']['mode'] != 'fixed'
            or task['tuning']['enabled'] is not False
            or not np.isclose(float(task['threshold']), THRESHOLD, atol=1e-12, rtol=0)):
        raise ValueError('Not the selected notebook-07 frozen configuration.')
    if frozen['test_set']['evaluate'] or frozen['test_set']['refit_on_all_rows']:
        raise ValueError('Keep both holdout flags false in the archived frozen config.')
    params = task.get('frozen_params') or {}
    if set(params) != {'estimator__model__C'} or not np.isfinite(params['estimator__model__C']) or params['estimator__model__C'] <= 0:
        raise ValueError('Missing or invalid final Optuna C; do not use a default value.')
    if len(trials) != 40:
        raise ValueError('Expected the archived 40-trial final study.')
    complete = trials.loc[trials['state'].eq('COMPLETE')].dropna(subset=['value'])
    if complete.empty or not np.isclose(complete.loc[complete.value.eq(complete.value.max()), 'params_estimator__model__C'], params['estimator__model__C'], atol=1e-12, rtol=1e-10).any():
        raise ValueError('Frozen C does not match an optimal ROC-AUC trial.')
    # Notebook 07 changed only these fields when freezing. All remaining settings
    # (including preprocessing, data, splits, defaults, regression) must agree.
    expected = deepcopy(original)
    t = expected['classification']
    for key in ('model', 'frozen_model_type', 'frozen_params', 'threshold', 'experiment_protocol'):
        t[key] = deepcopy(task[key])
    t['threshold_policy']['mode'] = 'fixed'
    t['tuning']['enabled'] = False
    if expected != frozen:
        raise ValueError('Frozen config differs from the original experiment beyond the allowed fields.')
    return params


def reserve_holdout(out, digest):
    """Exclusive local guard; no automatic retry after holdout scoring starts."""
    out.mkdir(parents=True, exist_ok=True)
    marker = out / 'locked_test_evaluation_started.json'
    with marker.open('x', encoding='utf-8') as f:
        json.dump({'started_utc': datetime.now(timezone.utc).isoformat(),
                   'frozen_config_sha256': digest}, f, indent=2)


def final_comparison(comparison, metrics, threshold, n):
    table = comparison.reset_index().rename(columns={'index':'model'})
    table.insert(0, 'evaluation', 'Development — nested mean')
    table['threshold'] = np.nan  # fold-specific thresholds, not deployment threshold
    row = {'evaluation':'Locked test — frozen model', 'model':SELECTED,
           'threshold':threshold, 'n':n, **metrics}
    return pd.concat([table, pd.DataFrame([row])], ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=Path('results') / SOURCE_RUN)
    parser.add_argument('--check-only', action='store_true', help='Validate archive and split; do not fit or evaluate.')
    args = parser.parse_args()
    run = args.run_dir.resolve()
    out = run / 'final_deployment'
    if run.name != SOURCE_RUN:
        raise ValueError(f'Expected the selected run {SOURCE_RUN}')
    frozen_path = run / 'frozen_config.yaml'
    frozen = read_yaml(frozen_path)
    original = read_yaml(run / 'experiment_config.yaml')
    trials = pd.read_csv(run / 'final_optuna_trials.csv', float_precision='round_trip')
    params = validate_frozen(frozen, original, trials)
    comparison = pd.read_csv(run / 'comparison.csv', index_col=0, float_precision='round_trip')
    if comparison.f1.idxmax() != SELECTED or not np.isclose(comparison.loc[SELECTED,'f1'], 0.7392262783394996, atol=1e-8, rtol=0):
        raise ValueError('Archived model comparison does not match the completed notebook.')
    data = prepare_task_data(frozen, 'classification')
    X, y = data['X_dev'], data['y_dev']
    counts = (len(X), len(data['X_test']), len(data['X_kaggle']))
    if counts != COUNTS:
        raise ValueError(f'Data counts changed: {counts}; expected {COUNTS}.')
    task = frozen['classification']; cfg = frozen['data']; date = cfg['date_column']
    gap = frozen['cv']['gap_days']; dates = data['extras_dev'][date]
    folds = temporal_folds(dates, frozen['cv']['n_splits'], gap)
    oof = pd.read_csv(run / f'{SELECTED}_oof.csv', parse_dates=['date'], float_precision='round_trip')
    check_oof(oof, X, y, dates, folds)
    # Check that the selected saved estimators still match the archive (no holdout labels).
    indexed = oof.set_index('position')
    for i, (_, va) in enumerate(folds, 1):
        model = load_pipeline(run / f'selected_fold_{i}.joblib')
        np.testing.assert_allclose(model.predict_proba(X.iloc[va])[:,1], indexed.loc[va,'probability'].to_numpy(), atol=1e-7, rtol=1e-6)
    pipe = cm.build_configured_pipeline(data['preprocessing_config'], cm.resolve_model_config(task), task, date, gap)
    if pipe.get_params(deep=True)['estimator__model__C'] != params['estimator__model__C']:
        raise ValueError('Frozen C was not applied.')
    print(f'Validated {run.name}: counts={counts}, C={params}, threshold={task["threshold"]}')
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
    pred = (p >= task['threshold']).astype(int)
    metrics = score_predictions(data['y_test'], p, pred)
    row = {'evaluation':'Locked test — frozen model','model':SELECTED,
           'n':counts[1], 'threshold':task['threshold'], **metrics}
    pd.DataFrame([row]).to_csv(out/'locked_test_metrics.csv', index=False)
    final_comparison(comparison, metrics, task['threshold'], counts[1]).to_csv(out/'final_comparison.csv', index=False)
    print(pd.DataFrame([row]).to_string(index=False), flush=True)
    # Do NOT use metrics to make further decisions. The following fit uses the
    # identical unfitted template, on development + locked rows, not gap rows.
    final = clone(pipe).fit(pd.concat([X,data['X_test']]), pd.concat([y,data['y_test']]))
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
    manifest = {'source_run':run.name,'model':SELECTED,'frozen_params':params,'threshold':task['threshold'],
                'development_n':counts[0],'locked_test_n':counts[1], 'final_fit_n':sum(counts[:2]),
                'kaggle_n':counts[2], 'predicted_returners':int(saved[task['target']].sum()),
                'frozen_config_sha256':digest,'submission_sha256':hashlib.sha256(submission.read_bytes()).hexdigest()}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    report = '# Final classification — frozen deployment\n\n' + (
        f'Source: `{run.name}`. Logistic Regression, C={params["estimator__model__C"]!r}, threshold={task["threshold"]!r}. '
        'No further tuning or model selection. The historical workflow previously inspected this holdout; it is not an untouched independent test.\n\n'
        '| Evaluation | F1 | Precision | Recall | ROC-AUC | Brier | Always-returns F1 |\n|---|---:|---:|---:|---:|---:|---:|\n')
    for title, m in [('Development (nested mean)',comparison.loc[SELECTED]),('Locked test (frozen model)',metrics)]:
        report += '| '+title+' | '+' | '.join(f'{m[k]:.4f}' for k in ['f1','precision','recall','roc_auc','brier','floor'])+' |\n'
    report += f'\nFinal fit: {manifest["final_fit_n"]} eligible labelled rows (embargoed rows excluded). Kaggle: {len(saved)} binary predictions, sample IDs and order checked; {manifest["predicted_returners"]} predicted returners. No Kaggle score is available from the local run.\n'
    (out/'final_report.md').write_text(report,encoding='utf-8')
    doc = Path('docs/experiments/final_classification.md'); doc.parent.mkdir(parents=True,exist_ok=True)
    doc.write_text(report,encoding='utf-8')
    print(f'Final Kaggle file: {submission}\nSaved model: {model_path}\nReport: {doc}')


if __name__ == '__main__':
    main()
