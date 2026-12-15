"""Regenerate explanations from a main.py run, without training or tuning."""
import argparse
from pathlib import Path
import pandas as pd
import yaml
from src.pipeline import prepare_task_data, load_pipeline
from src.evaluate import temporal_folds
from classification.automated_explainability import run_explanations, development_fingerprint


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--shap-only', action='store_true')
    parser.add_argument('--lime-only', action='store_true')
    args=parser.parse_args()
    if args.shap_only and args.lime_only: parser.error('Choose at most one override.')
    run=args.run_dir; config=yaml.safe_load((run/'config.yaml').read_text(encoding='utf-8'))
    task=config['classification']; cfg=dict(task.get('explainability',{}))
    if args.shap_only: cfg.update(shap=True,lime=False)
    if args.lime_only: cfg.update(shap=False,lime=True)
    data=prepare_task_data(config,'classification'); X,y=data['X_dev'],data['y_dev']; dates=data['extras_dev'][config['data']['date_column']]
    folds=temporal_folds(dates,config['cv']['n_splits'],config['cv']['gap_days']); archive=run/'explainability_models'
    if (archive/'development.sha256').read_text(encoding='utf-8') != development_fingerprint(X,y,dates,folds):
        raise ValueError('Development data or preprocessing inputs changed. Run main.py again with the new recipe.')
    oof=pd.read_csv(archive/'oof.csv',parse_dates=['date'],float_precision='round_trip')
    models=[load_pipeline(archive/f'fold_{i}.joblib') for i in range(1,len(folds)+1)]
    out=run_explanations(run,X,y,dates,folds,models,oof,cfg,task['model']['type'])
    print(f'Explainability: {out}')


if __name__=='__main__': main()
