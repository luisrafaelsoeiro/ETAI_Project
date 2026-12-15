"""Predict test.csv with a saved classifier and its matching run config; never fit.

python -m scripts.replay_classification --model models/classification_...joblib --config results/.../config.yaml --output results/predictions/replayed.csv
"""
import argparse
from pathlib import Path
import yaml
import numpy as np
from src.data import load_data
from src.cleaning import prepare_table
from src.pipeline import load_pipeline
from src.tasks import get_task
from src.results import save_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', default='results/predictions/replayed.csv')
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    task = config['classification']; cfg = config['data']
    model = load_pipeline(args.model)
    if not hasattr(model, 'threshold') or not np.isclose(model.threshold, task['threshold'], rtol=0, atol=1e-12):
        raise ValueError('Saved estimator and config thresholds differ; use the matching run config.')
    tokens = config['diagnostics'].get('placeholder_tokens')
    raw = load_data(cfg['test_path'], tokens); customers = load_data(cfg['clientes_path'], tokens)
    table,_ = prepare_table(raw, config, customers)
    X, _, extras = get_task('classification').preprocessing.prepare_features(table, config)
    pred = model.predict(X)
    if len(pred)!=len(raw): raise ValueError('A test.csv row was lost')
    save_predictions(Path(args.output), extras[cfg['id_column']], pred, cfg['submission_id_column'],
                     task['target'], cfg['sample_submission_path'])
    print(f'Saved {len(pred)} predictions to {args.output} at threshold {model.threshold}')

if __name__ == '__main__':
    main()
