"""Optional OOF SHAP/LIME for the exact models evaluated by the classifier pipeline.

Never fits a model. Only development training rows supply explanation backgrounds;
validation rows are explained using the exact corresponding original fold estimator.
Ensembles use member-specific transformed coordinates and the original voting weights.
"""
from pathlib import Path
import json
import hashlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.ensemble import VotingClassifier
from classification.probability import TemporalCalibratedClassifier
from classification.explainability import check_oof

OOF_SCOPE = 'development OOF: original fold models, validation rows'


def _matrix(z):
    z = np.asarray(z.toarray() if hasattr(z, 'toarray') else z, dtype=float)
    if z.ndim != 2 or not np.isfinite(z).all():
        raise ValueError('Explainability needs a finite two-dimensional transformed matrix.')
    return z


def _member_space(member, X):
    calibrated = isinstance(member, TemporalCalibratedClassifier)
    pipe = member.estimator_ if calibrated else member
    if not isinstance(pipe, Pipeline):
        raise TypeError('Expected a fitted preprocessing/model pipeline.')
    z = _matrix(pipe[:-1].transform(X)) if len(pipe.steps) > 1 else _matrix(X)
    try:
        if 'prep' in pipe.named_steps:
            # Start at the ColumnTransformer; history helpers need not expose names.
            prep_index = [name for name, _ in pipe.steps].index('prep')
            names = pipe[prep_index:-1].get_feature_names_out()
        elif len(pipe.steps) > 1:
            names = pipe[:-1].get_feature_names_out()
        else:
            names = X.columns
        names = [str(n) for n in names]
        if len(names) != z.shape[1] or len(set(names)) != len(names):
            raise ValueError('Invalid feature names')
    except (AttributeError, ValueError, TypeError, NotImplementedError):
        # Never invent a mapping to raw features for an unknown future transformer.
        names = [f'transformed_{i}' for i in range(z.shape[1])]
    estimator = pipe.steps[-1][1]
    def probability(a):
        a = _matrix(a)
        if calibrated:
            margins = estimator.decision_function(a).reshape(-1, 1)
            return member.calibrator_.predict_proba(margins)[:, 1]
        return estimator.predict_proba(a)[:, 1]
    return z, names, probability


def explanation_space(fitted, X):
    """Coordinates immediately before the model(s), with exact probability callable.

    For voting, concatenate each member's coordinates, with names member::feature.
    Perturbations may be synthetic hybrids; contributions are not causal or raw-unit
    effects. The callable explains the full weighted vote, including SVM calibration.
    """
    base = fitted.estimator_
    if isinstance(base, VotingClassifier):
        if base.voting != 'soft':
            raise ValueError('Explainability supports soft voting only.')
        active = [name for name, est in base.estimators if est != 'drop']
        weights = None if base.weights is None else [w for w, (_, est) in zip(base.weights, base.estimators) if est != 'drop']
        spaces = [_member_space(m, X) for m in base.estimators_]
        z = np.column_stack([a for a, _, _ in spaces])
        names = [f'{member}::{name}' for member, (_, cols, _) in zip(active, spaces) for name in cols]
        bounds = np.r_[0, np.cumsum([a.shape[1] for a, _, _ in spaces])]
        def probability(a):
            a = _matrix(a)
            return np.average(np.column_stack([fn(a[:, bounds[i]:bounds[i+1]]) for i, (_, _, fn) in enumerate(spaces)]), axis=1, weights=weights)
    else:
        z, names, probability = _member_space(base, X)
    np.testing.assert_allclose(probability(z), fitted.predict_proba(X)[:, 1], atol=1e-8, rtol=1e-7,
                               err_msg='Transformed explanation callable differs from original estimator')
    return z, names, probability


def fixed_oof_table(oof, y, dates, folds, models):
    """Use stored CV probabilities and the actual per-fold threshold, no refitting."""
    if len(models) != len(folds):
        raise ValueError('Missing original fold models')
    parts = []
    for i, ((_, va), model) in enumerate(zip(folds, models), 1):
        p = oof.iloc[va].to_numpy(dtype=float)
        t = float(model.threshold)
        parts.append(pd.DataFrame({'position': va, 'date': dates.iloc[va].to_numpy(), 'fold': i,
                                   'y': y.iloc[va].to_numpy(), 'probability': p,
                                   'threshold': t, 'prediction': (p >= t).astype(int)}))
    return pd.concat(parts, ignore_index=True).sort_values('position').reset_index(drop=True)


def verify_models(X, y, dates, folds, models, oof):
    check_oof(oof, X, y, dates, folds)
    if len(models) != len(folds):
        raise ValueError('Expected one original fitted model for each outer fold.')
    indexed = oof.set_index('position')
    for i, ((tr, va), fitted) in enumerate(zip(folds, models), 1):
        if np.intersect1d(tr, va).size or pd.to_datetime(dates.iloc[tr]).max() >= pd.to_datetime(dates.iloc[va]).min():
            raise ValueError(f'Fold {i} is not temporally disjoint.')
        d = indexed.loc[va]
        np.testing.assert_allclose(fitted.predict_proba(X.iloc[va])[:, 1], d.probability, atol=1e-7, rtol=1e-6,
                                   err_msg=f'Original model fold {i} differs from archived OOF')
        np.testing.assert_array_equal(fitted.predict(X.iloc[va]), d.prediction)
        np.testing.assert_allclose(d.threshold, fitted.threshold, atol=1e-12, rtol=0)


def _settings(config):
    defaults = dict(shap=True, lime=True, background_samples=24, explain_samples_per_fold=6,
                    shap_permutations=5, lime_samples_per_fold=3, lime_background_samples=512,
                    lime_num_samples=1500, random_state=42)
    cfg = {**defaults, **config}
    for k in ('background_samples','explain_samples_per_fold','shap_permutations','lime_samples_per_fold','lime_background_samples','lime_num_samples'):
        if not isinstance(cfg[k], int) or isinstance(cfg[k], bool) or cfg[k] < 1:
            raise ValueError(f'explainability.{k} must be a positive integer')
    return cfg


def _status(out, **fields):
    (out/'status.json').write_text(json.dumps({'updated_utc':datetime.now(timezone.utc).isoformat(), **fields}, indent=2), encoding='utf-8')


def development_fingerprint(X, y, dates, folds):
    """Detect changed development values, schema, ordering or fold boundaries on replay."""
    h = hashlib.sha256()
    h.update(repr(list(zip(X.columns, map(str, X.dtypes)))).encode())
    for obj in (X, y, dates):
        h.update(pd.util.hash_pandas_object(obj, index=True).to_numpy().tobytes())
    for tr, va in folds:
        h.update(np.asarray([len(tr),len(va)],dtype='<i8').tobytes())
        h.update(np.asarray(tr,dtype='<i8').tobytes()); h.update(np.asarray(va,dtype='<i8').tobytes())
    return h.hexdigest()


def archive_and_explain(run_dir, X, y, dates, folds, models, oof, config, kind, related=None):
    """Archive original fold estimators first, then calculate optional explanations."""
    from src.pipeline import save_pipeline
    run_dir = Path(run_dir)
    archive = run_dir/'explainability_models'; archive.mkdir(parents=True, exist_ok=True)
    try:
        verify_models(X, y, dates, folds, models, oof)
        for i, fitted in enumerate(models, 1):
            save_pipeline(fitted, archive/f'fold_{i}.joblib')
        oof.to_csv(archive/'oof.csv', index=False)
        (archive/'development.sha256').write_text(development_fingerprint(X,y,dates,folds),encoding='utf-8')
    except Exception as exc:
        out = run_dir/'explainability'; out.mkdir(parents=True, exist_ok=True)
        _status(out, state='failed', model=kind, stage='archive', error=f'{type(exc).__name__}: {exc}')
        raise
    return run_explanations(run_dir, X, y, dates, folds, models, oof, config, kind, related)


def _profile_positions(va, p, threshold, n):
    # Prefer low, near threshold and high, without duplicate observations.
    candidates = [('low', int(np.argmin(p))), ('near_threshold', int(np.argmin(abs(p-threshold)))), ('high', int(np.argmax(p)))]
    candidates += [(f'additional_{j+1}', int(ix)) for j, ix in enumerate(np.argsort(abs(p-threshold), kind='stable'))]
    seen = set(); result = []
    for label, ix in candidates:
        if ix not in seen:
            seen.add(ix); result.append((label, int(va[ix])))
        if len(result) >= min(n, len(va)):
            break
    return result


def run_explanations(run_dir, X, y, dates, folds, models, oof, config, kind, related=None):
    """No fitting or access to holdout data. Fail explicitly on stale probabilities.

    SHAP and LIME run separately: a failure of one keeps the files of the other.
    status.json records each method ('complete', 'failed' with the error, or 'off') and the
    overall state ('complete', 'partial' or 'failed'). Any failure is raised at the end, after
    every file that could be written was written (main.py catches it and carries on).
    `related`: the folder of the same run's final-model explanations, named in README.md."""
    cfg = _settings(config)
    out = Path(run_dir)/'explainability'; out.mkdir(parents=True, exist_ok=True)
    _status(out, state='running', model=kind, settings=cfg)
    try:
        verify_models(X, y, dates, folds, models, oof)
    except Exception as exc:
        _status(out, state='failed', model=kind, settings=cfg, stage='verify', error=f'{type(exc).__name__}: {exc}')
        raise
    indexed = oof.set_index('position')
    methods, errors = {}, {}
    for name, calculate in (('shap', _calculate_shap), ('lime', _calculate_lime)):
        if not cfg[name]:
            methods[name] = 'off'
            continue
        try:
            calculate(out, X, y, folds, models, indexed, cfg, kind)
            methods[name] = 'complete'
        except Exception as exc:
            errors[name] = exc
            methods[name] = f'failed: {type(exc).__name__}: {exc}'
    _write_readme(out, related)
    ran = [m for m in methods.values() if m != 'off']
    state = ('complete' if not errors else 'failed' if len(errors) == len(ran) else 'partial')
    _status(out, state=state, model=kind, settings=cfg, methods=methods, folds=len(folds), scope=OOF_SCOPE,
            final_model_explanations=None if related is None else str(related))
    if errors:
        failed = ', '.join(f'{name} ({type(exc).__name__}: {exc})' for name, exc in errors.items())
        raise RuntimeError(f'OOF explainability failed for {failed}; see {out / "status.json"}') from next(iter(errors.values()))
    return out


def _pyplot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def _calculate_shap(out, X, y, folds, models, indexed, cfg, kind):
    import shap
    plt = _pyplot()
    shap_rows = []
    for i, ((tr, va), fitted) in enumerate(zip(folds, models), 1):
        rng = np.random.default_rng(cfg['random_state']+i)
        print(f'Explainability {kind}: SHAP fold {i}/{len(folds)}', flush=True)
        bg = rng.choice(tr, min(cfg['background_samples'],len(tr)), replace=False)
        sample = rng.choice(va, min(cfg['explain_samples_per_fold'],len(va)), replace=False)
        zbg,names,prob = explanation_space(fitted, X.iloc[bg])
        zs, names2, _ = explanation_space(fitted, X.iloc[sample])
        if names != names2: raise ValueError('Feature coordinates changed between train and validation.')
        exp = shap.Explainer(prob, shap.maskers.Independent(zbg,max_samples=len(zbg)),algorithm='permutation',feature_names=names,seed=cfg['random_state']+i)
        sv = exp(zs,max_evals=cfg['shap_permutations']*(2*len(names)+1),silent=True)
        np.testing.assert_allclose(sv.base_values+sv.values.sum(axis=1),prob(zs),atol=1e-5,rtol=1e-6)
        for j,pos in enumerate(sample):
            for k,name in enumerate(names):
                shap_rows.append({'model':kind,'fold':i,'position':int(pos),'feature':(f'fold_{i}::{name}' if name.split('::')[-1].startswith('transformed_') else name),'value':float(zs[j,k]),'shap':float(sv.values[j,k]),'base_probability':float(sv.base_values[j]),'probability':float(indexed.loc[pos,'probability'])})
    rows=pd.DataFrame(shap_rows).assign(scope=OOF_SCOPE); rows.to_csv(out/'shap_values.csv',index=False)
    # If feature selection changes the available coordinates across folds, report
    # the coverage and mean among available explanations rather than imputing zeros.
    imp=(rows.assign(abs_shap=rows.shap.abs()).groupby('feature').agg(mean_abs_shap=('abs_shap','mean'),n_explanations=('shap','size'),n_folds=('fold','nunique')).sort_values('mean_abs_shap',ascending=False))
    imp.assign(scope=OOF_SCOPE).to_csv(out/'shap_importance.csv')
    top=imp.head(20).iloc[::-1]; fig,ax=plt.subplots(figsize=(10,max(4,len(top)*.32))); ax.barh(top.index,top.mean_abs_shap); ax.set(xlabel='Mean |SHAP| (return probability)',title=f'{kind} — development OOF'); fig.tight_layout(); fig.savefig(out/'shap_summary.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,max(4,len(top)*.35)))
    # A fold-pooled signed contribution strip plot; colour is within-feature rank,
    # avoiding any claim that encoded or scaled values are raw physical units.
    rng=np.random.default_rng(cfg['random_state'])
    for k,name in enumerate(top.index):
        q=rows[rows.feature==name]; ax.scatter(q.shap,k+rng.uniform(-.18,.18,len(q)),c=q.value.rank(pct=True),cmap='coolwarm',vmin=0,vmax=1,s=17,alpha=.8)
    ax.set_yticks(range(len(top)),top.index); ax.axvline(0,color='grey',lw=.8); ax.set(xlabel='SHAP contribution to return probability',title=f'{kind} — OOF contribution distribution'); fig.tight_layout(); fig.savefig(out/'shap_beeswarm.png',dpi=150); plt.close(fig)


def _calculate_lime(out, X, y, folds, models, indexed, cfg, kind):
    from lime.lime_tabular import LimeTabularExplainer
    plt = _pyplot()
    profiles, lime_rows = [], []
    for i, ((tr, va), fitted) in enumerate(zip(folds, models), 1):
        d = indexed.loc[va]
        print(f'Explainability {kind}: LIME fold {i}/{len(folds)}', flush=True)
        lime_rng = np.random.default_rng(cfg['random_state']+100000+i)
        bg = lime_rng.choice(tr,min(cfg['lime_background_samples'],len(tr)),replace=False)
        ztrain,names,prob = explanation_space(fitted,X.iloc[bg])
        le = LimeTabularExplainer(ztrain,feature_names=names,class_names=['no return','return'],mode='classification',discretize_continuous=True,random_state=cfg['random_state']+i)
        def two_class(z):
            p = prob(z); return np.column_stack([1-p,p])
        t = float(d.threshold.iloc[0]); folder=out/'lime_profiles'; folder.mkdir(exist_ok=True)
        for label,pos in _profile_positions(va,d.probability.to_numpy(),t,cfg['lime_samples_per_fold']):
            z,names2,_ = explanation_space(fitted,X.iloc[[pos]])
            if names != names2: raise ValueError('Feature coordinates changed between train and validation.')
            e = le.explain_instance(z[0],two_class,labels=(1,),num_features=min(10,len(names)),num_samples=cfg['lime_num_samples'])
            profiles.append({'model':kind,'fold':i,'profile':label,'position':pos,'date':str(indexed.loc[pos,'date']),'truth':int(y.iloc[pos]),'probability':float(prob(z)[0]),'threshold':t,'fidelity_r2':float(e.score)})
            for rule,weight in e.as_list(label=1): lime_rows.append({'model':kind,'fold':i,'profile':label,'position':pos,'rule':rule,'weight':float(weight)})
            fig=e.as_pyplot_figure(label=1); fig.tight_layout(); fig.savefig(folder/f'fold_{i}_{label}.png',dpi=150); plt.close(fig)
    pd.DataFrame(profiles).assign(scope=OOF_SCOPE).to_csv(out/'lime_profiles.csv',index=False)
    pd.DataFrame(lime_rows).assign(scope=OOF_SCOPE).to_csv(out/'lime_explanations.csv',index=False)


def _write_readme(out, related=None):
    other = (f'\n\nThe explanations of the saved (final) model of this run, a different scope, are in `{related}`.\n'
             if related else '\n\nThe explanations of the saved (final) model, when explain.enabled, are in results/explain_<run>/: a different scope.\n')
    (out/'README.md').write_text('''# Automated explainability\n\nOriginal fitted outer-fold models only; background rows from the respective outer training set; explained rows from its validation set. No tuning, refit or locked-test explanations. SHAP is permutation-based and explains the class-1 probability, not the thresholded label. LIME is a local surrogate; inspect fidelity_r2. Features are transformed coordinates, not raw units; voting ensembles use member::feature coordinates and explain the full weighted probability. Synthetic feature perturbations can create combinations absent from real data; results are not causal. A transformed_N label means the active transformer does not expose a reliable feature name; do not infer its raw meaning. Unnamed SHAP coordinates are kept separate by fold. SHAP importance is conditional on availability when fold-level feature selection differs (see n_folds). The signed contribution plot uses within-feature value ranks.'''+other,encoding='utf-8')
