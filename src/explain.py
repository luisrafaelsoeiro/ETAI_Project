"""
Explaining the final classifier (notebook 14): permutation importance, SHAP and LIME.

`main.py` calls `explain_final_model` on the SAVED model (the one that predicts test.csv: the
development refit, or the delivery refit with `refit_on_all_rows`) when `explain.enabled`,
after the model, predictions and report are saved, and writes every plot and table to
`results/explain_<run>/`. Scopes, stated in the report, README.md and a `scope` column:
  - SHAP and LIME: the saved model, on development rows it was trained on (in-sample);
  - permutation importance: copies refit on each fold's training rows, scored on that fold's
    validation rows (fold models, not the saved model).
The out-of-fold explanations of the original fold models are a separate system
(`classification/automated_explainability.py`, `results/classification_<model>_<run>/explainability/`).

Where each method looks (notebook 14, section 2):
  - permutation importance and LIME call the whole pipeline, so they speak in the ORIGINAL
    columns (`input_columns`);
  - SHAP opens the model, so it sees the features AFTER preprocessing (`model_input`): one
    per numeric / categorical (target-encoded) / flag column, plus the missingness indicator.

Two adaptations to this project's pipeline:
  - the first step (`history`, `CustomerHistoryFiller`) fills a gap from the customer's
    earlier purchases. Shuffling a column would move gaps around and the step would fill them
    again, hiding part of the column's importance. So the validation rows are filled first,
    with the fold's own fitted history step, and the shuffled rows go through the rest of the
    pipeline (`fill_history` / `without_history`). LIME uses the same filled rows;
  - the classifier is wrapped (`ThresholdClassifier`, and for the SVM a temporal sigmoid
    calibration): `unwrap` finds the preprocessing pipeline and the probability the wrapper
    returns, so SHAP explains exactly what `predict_proba` gives. A voting blend has one
    preprocessing per member and is not supported by SHAP here (explain its members).
"""
import json
import os
import warnings
from copy import deepcopy

import matplotlib
matplotlib.use("Agg")                     # save the plots without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import get_scorer
from sklearn.pipeline import Pipeline


# --- the model inside the wrappers --------------------------------------------------------

def unwrap(fitted):
    """(preprocessing + model Pipeline, calibrator or None) of a fitted classifier. Goes
    through `estimator_` (ThresholdClassifier, TemporalCalibratedClassifier); the calibrator is
    the temporal sigmoid of the SVM wrapper."""
    node, calibrator = fitted, None
    while not isinstance(node, Pipeline):
        if hasattr(node, "calibrator_"):
            calibrator = node.calibrator_
        if not hasattr(node, "estimator_"):
            if hasattr(node, "estimators_"):
                raise NotImplementedError("A voting blend has its own preprocessing in every member: "
                                          "SHAP here explains one model at a time (explain each member).")
            raise TypeError(f"Cannot find the fitted pipeline inside {type(node).__name__}.")
        node = node.estimator_
    return node, calibrator


def fitted_pipelines(fitted) -> list:
    """Every fitted preprocessing + model Pipeline inside `fitted` (one, or one per member of
    a voting blend)."""
    if isinstance(fitted, Pipeline):
        return [fitted]
    found = []
    for name in ("estimator_", "estimators_"):
        child = getattr(fitted, name, None)
        for item in (child if isinstance(child, list) else [child] if child is not None else []):
            found += fitted_pipelines(item)
    return found


def fill_history(fitted, X: pd.DataFrame) -> pd.DataFrame:
    """The rows after the fitted pipeline's own history step (gaps filled from the customer's
    earlier purchases, as the model sees them); unchanged when the pipeline has no history step."""
    for pipeline in fitted_pipelines(fitted):
        if "history" in pipeline.named_steps:
            return pipeline.named_steps["history"].transform(X)
    return X


def without_history(fitted):
    """A copy of the fitted classifier whose history step is skipped: give it rows that
    `fill_history` already filled."""
    copy = deepcopy(fitted)
    for pipeline in fitted_pipelines(copy):
        pipeline.steps = [(name, "passthrough" if name == "history" else step) for name, step in pipeline.steps]
    return copy


def _readable(name: str) -> str:
    name = name.split("__", 1)[-1]
    return f"{name[len('missingindicator_'):]}_was_missing" if name.startswith("missingindicator_") else name


def input_columns(preprocessing_config: dict) -> list:
    """The original columns the model is given: numeric, categorical and flag features. The
    missingness indicator (`mnar_indicator_sources`) is made inside the pipeline from its
    source column, so shuffling the source shuffles its gaps too."""
    return (list(preprocessing_config["numeric_features"]) + list(preprocessing_config["categorical_features"])
            + list(preprocessing_config.get("flag_features", [])))


def model_input(fitted, X: pd.DataFrame) -> pd.DataFrame:
    """The rows as the model receives them (every step before the model applied), with the
    names `get_feature_names_out` gives, without the transformer prefix."""
    pipeline, _ = unwrap(fitted)
    Z = pipeline[:-1].transform(X)
    Z = Z.toarray() if hasattr(Z, "toarray") else np.asarray(Z, dtype=float)
    names = [_readable(name) for name in pipeline[:-1].get_feature_names_out()]
    return pd.DataFrame(Z, columns=names, index=X.index)


def model_probability(fitted):
    """f(model input) -> probability of class 1, exactly what `fitted.predict_proba` returns."""
    pipeline, calibrator = unwrap(fitted)
    model = pipeline[-1]
    if calibrator is not None:
        return lambda Z: calibrator.predict_proba(
            np.asarray(model.decision_function(np.asarray(Z, dtype=float))).reshape(-1, 1))[:, 1]
    return lambda Z: model.predict_proba(np.asarray(Z, dtype=float))[:, 1]


# --- permutation importance ---------------------------------------------------------------

def permutation_importances(pipeline, X, y, folds, scoring: str, columns: list, groups: dict = None,
                            n_repeats: int = 5, random_state=None) -> pd.DataFrame:
    """
    How much `scoring` drops when one original column (or a group of columns, shuffled
    together with the same permutation) is shuffled, on the validation rows of each fold, by a
    copy of the pipeline fitted on that fold's training rows. Mean and std over the folds.
    The validation rows are filled by the fold's history step before shuffling (module notes).
    Correlated columns share their importance: a group shows what the set carries together.
    """
    scorer = get_scorer(scoring)
    items = {**{c: [c] for c in columns}, **(groups or {})}
    unknown = sorted({c for cols in items.values() for c in cols} - set(X.columns))
    if unknown:
        raise ValueError(f"Permutation importance columns not in X: {unknown}")
    rng = np.random.default_rng(random_state)
    drops = []
    for train, validation in folds:
        fitted = clone(pipeline).fit(X.iloc[train], y.iloc[train])
        X_val, y_val = fill_history(fitted, X.iloc[validation]), y.iloc[validation]
        model = without_history(fitted)
        base = scorer(model, X_val, y_val)
        fold = {}
        for name, cols in items.items():
            scores = []
            for _ in range(n_repeats):
                order = rng.permutation(len(X_val))
                shuffled = X_val.copy()
                for c in cols:
                    shuffled[c] = X_val[c].to_numpy()[order]
                scores.append(scorer(model, shuffled, y_val))
            fold[name] = base - np.mean(scores)
        drops.append(fold)
    drops = pd.DataFrame(drops)
    table = pd.DataFrame({"importance": drops.mean(), "std": drops.std(ddof=1),
                          "kind": ["group" if name in (groups or {}) else "column" for name in drops.columns]})
    return table.sort_values("importance", ascending=False)


# --- SHAP ---------------------------------------------------------------------------------

def shap_explanation(fitted, X, X_background, n_background: int = 100, random_state=None):
    """
    SHAP values of the probability of class 1 for the rows of `X`: per row, the base value (the
    average probability over the background rows) plus the contributions equals the model's
    probability. Tree models use TreeExplainer (exact, fast); other models (logistic
    regression, SVM, k-NN) use SHAP's model-agnostic permutation explainer on the same
    probability, which keeps that additivity exactly. Units: probability.
    """
    import shap
    background_rows = X_background.sample(min(n_background, len(X_background)), random_state=random_state)
    Z, background = model_input(fitted, X), model_input(fitted, background_rows)
    pipeline, calibrator = unwrap(fitted)
    explanation = None
    if calibrator is None:
        try:
            explanation = shap.TreeExplainer(pipeline[-1], data=background, model_output="probability")(Z)
        except Exception:                                   # not a tree model
            explanation = None
    if explanation is None:
        explainer = shap.Explainer(model_probability(fitted), background.to_numpy(), algorithm="permutation",
                                   feature_names=list(Z.columns), seed=random_state)
        explanation = explainer(Z.to_numpy())
    if explanation.values.ndim == 3:                        # one set of values per class: keep class 1
        explanation = explanation[:, :, 1]
    return explanation


def additivity_error(fitted, X, explanation) -> float:
    """Largest |base value + contributions - model probability| over the explained rows."""
    total = explanation.base_values + explanation.values.sum(axis=1)
    return float(np.max(np.abs(total - fitted.predict_proba(X)[:, 1])))


# --- LIME ---------------------------------------------------------------------------------

def lime_explanations(fitted, X_background, X_rows, preprocessing_config: dict, num_features: int = 5,
                      random_state=None) -> list:
    """
    One LIME explanation per row of `X_rows`, in the original columns: LIME samples people
    around the row (spread taken from `X_background`), asks the whole pipeline for their
    probabilities and fits a small weighted linear model. `num_features` is how many features
    that model may use. Rows are first filled by the pipeline's history step; LIME can't sample
    the remaining gaps, so they are filled with the median (or the most frequent category).
    The row's own id, customer and date are kept for every sampled person.
    """
    from lime.lime_tabular import LimeTabularExplainer
    columns = input_columns(preprocessing_config)
    categorical = list(preprocessing_config["categorical_features"]) + list(preprocessing_config.get("flag_features", []))
    background, rows = fill_history(fitted, X_background), fill_history(fitted, X_rows)
    model = without_history(fitted)
    categories = {c: list(pd.Categorical(pd.concat([background[c], rows[c]]).dropna()).categories) for c in categorical}
    modes = {c: background[c].mode(dropna=True).iloc[0] for c in categorical}
    medians = background[[c for c in columns if c not in categorical]].median()

    def encode(frame):                                      # LIME needs numbers: categories become codes
        out = frame[columns].copy()
        for c in categorical:
            out[c] = out[c].fillna(modes[c]).map({v: i for i, v in enumerate(categories[c])}).astype(float)
        return out.fillna(medians).to_numpy(dtype=float)

    explainer = LimeTabularExplainer(
        encode(background), feature_names=columns, class_names=["no repurchase", "repurchase"],
        mode="classification", categorical_features=[columns.index(c) for c in categorical],
        categorical_names={columns.index(c): [str(v) for v in categories[c]] for c in categorical},
        random_state=random_state)
    explanations = []
    for i, encoded in enumerate(encode(rows)):
        template = rows.iloc[[i]]

        def predict_proba(samples, template=template):      # codes back to categories, then the pipeline
            frame = template.loc[template.index.repeat(len(samples))].reset_index(drop=True)
            for j, c in enumerate(columns):
                values = samples[:, j]
                frame[c] = ([categories[c][int(round(v))] for v in values] if c in categorical else values)
            return model.predict_proba(frame)

        explanations.append(explainer.explain_instance(encoded, predict_proba, num_features=num_features))
    return explanations


def lime_top_features(explanation, columns: list, k: int = 3) -> list:
    """The `k` columns with the largest |weight| in a LIME explanation, strongest first."""
    weights = sorted(next(iter(explanation.as_map().values())), key=lambda item: -abs(item[1]))
    return [columns[index] for index, _ in weights[:k]]


# --- plots --------------------------------------------------------------------------------

def plot_rankings(table: pd.DataFrame, metric: str, path) -> None:
    """Saves the two global rankings side by side, in the same feature order: permutation
    importance (mean ± std over folds) and mean |SHAP|."""
    table = table.iloc[::-1]
    fig, (left, right) = plt.subplots(1, 2, sharey=True, figsize=(12, 0.35 * len(table) + 1.6))
    left.barh(table.index, table["importance"].fillna(0), xerr=table["std"].fillna(0), color="#2a78d6")
    left.axvline(0, color="grey", linewidth=0.8)
    left.set_xlabel(f"drop in {metric} when the column is shuffled")
    left.set_title("Permutation importance: helps the model be right")
    right.barh(table.index, table["mean_abs_shap"].fillna(0), color="#eb6834")
    right.set_xlabel("mean |SHAP| (change in the probability)")
    right.set_title("SHAP: moves the predictions")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_person(row_id, probability: float, base_value: float, contributions: pd.Series, values: pd.Series,
                lime, path, max_features: int = 8) -> None:
    """Saves one purchase's SHAP contributions (red up, blue down) and LIME weights (green up,
    red down) side by side. `values` are the purchase's values, by feature."""
    top = contributions.reindex(contributions.abs().sort_values(ascending=False).index)[:max_features][::-1]
    top.index = [f"{name} = {values[name]}" for name in top.index]
    rules = pd.Series(dict(lime.as_list()))[::-1]
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 0.45 * max(len(top), len(rules)) + 1.8))
    bars = left.barh(top.index, top.values, color=np.where(top.values > 0, "#d6336c", "#2a78d6"))
    left.bar_label(bars, fmt="%+.3f", padding=3)
    left.axvline(0, color="grey", linewidth=0.8)
    left.set_xlabel("contribution to the probability")
    left.set_title(f"SHAP: average purchase {base_value:.2f} -> this purchase {probability:.2f}")
    bars = right.barh(rules.index, rules.values, color=np.where(rules.values > 0, "#2f9e44", "#e03131"))
    right.bar_label(bars, fmt="%+.3f", padding=3)
    right.axvline(0, color="grey", linewidth=0.8)
    right.set_xlabel("weight in LIME's local linear model")
    right.set_title(f"LIME: local model {lime.local_pred[0]:.2f}, fidelity R2 {lime.score:.2f}")
    for ax in (left, right):
        ax.margins(x=0.25)
    fig.suptitle(f"Purchase {row_id}: probability of a repurchase {probability:.2f}", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --- what main.py calls -------------------------------------------------------------------

def _fmt(value) -> str:
    if isinstance(value, (float, np.floating)):
        return "missing" if np.isnan(value) else f"{value:.4g}"
    return str(value)


def choose_rows(fitted, X: pd.DataFrame, ids: pd.Series, explain_config: dict) -> pd.DataFrame:
    """The development rows to explain one by one, indexed by their id. `explain.ids` names
    them; when it is empty, the rows whose probability is closest to each quantile in
    `explain.auto_quantiles` (default: one high, one low) are taken. Ids not in the
    development set are skipped."""
    ids = pd.Series(np.asarray(ids), index=X.index)
    wanted = list(explain_config.get("ids") or [])
    if wanted:
        rows = X[ids.isin(wanted).to_numpy()]
    else:
        probability = fitted.predict_proba(X)[:, 1]
        positions = list(dict.fromkeys(int(np.argmin(np.abs(probability - np.quantile(probability, q))))
                                       for q in explain_config.get("auto_quantiles", [0.9, 0.1])))
        rows = X.iloc[positions]
    rows = rows.copy()
    rows.index = ids.loc[rows.index].to_numpy()
    return rows


PERMUTATION_SCOPE = "fold models (a copy refit on each fold's training rows), validation rows"
FINAL_SCOPE = "final model, in-sample development rows"


def _attempt(failures: dict, method: str, action):
    """Runs `action()`. On an error, records it in `failures[method]` (the first error of that
    method is kept), warns, and returns None: one method failing never stops the others."""
    try:
        return action()
    except Exception as exc:                                # explanations are optional
        failures.setdefault(method, f"{type(exc).__name__}: {exc}")
        warnings.warn(f"{method} explanation failed: {type(exc).__name__}: {exc}", RuntimeWarning)
        plt.close("all")
        return None


def explain_global(fitted, X, y, folds, explain_config: dict, preprocessing_config: dict, metric: str,
                   out_dir, failures: dict = None) -> str:
    """
    Saves the global explanations of the fitted pipeline to `out_dir` -- permutation importance
    (per fold, original columns and the configured groups), SHAP bar and beeswarm plots, both
    rankings side by side, and the tables as CSV -- and returns a report comparing the rankings.
    Permutation importance and SHAP run separately: when one fails (recorded in `failures`),
    the other is still saved and reported.
    """
    failures = {} if failures is None else failures
    seed = explain_config.get("random_state")
    os.makedirs(out_dir, exist_ok=True)

    def permutation():
        importances = permutation_importances(fitted, X, y, folds, metric, input_columns(preprocessing_config),
                                              explain_config.get("groups"), explain_config.get("n_repeats", 5), seed)
        columns = importances[importances["kind"] == "column"]
        ax = columns["importance"][::-1].plot.barh(xerr=columns["std"][::-1], color="#2a78d6",
                                                   figsize=(8, 0.3 * len(columns) + 1.5))
        ax.set_xlabel(f"drop in {metric} when the column is shuffled")
        ax.set_title("Permutation importance (validation rows of each fold)")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "permutation_importance.png"), dpi=150)
        plt.close("all")
        importances[importances["kind"] == "group"].assign(scope=PERMUTATION_SCOPE).to_csv(
            os.path.join(out_dir, "permutation_groups.csv"))
        return importances

    def shap_values():
        import shap
        sample = X.sample(min(explain_config.get("n_rows", 1000), len(X)), random_state=seed)
        explanation = shap_explanation(fitted, sample, X, explain_config.get("n_background", 100), seed)
        error = additivity_error(fitted, sample, explanation)
        for name, plot in [("shap_bar", shap.plots.bar), ("shap_beeswarm", shap.plots.beeswarm)]:
            plot(explanation, max_display=15, show=False)
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, f"{name}.png"), dpi=150)
            plt.close("all")
        pd.DataFrame(explanation.values, columns=explanation.feature_names, index=sample.index).assign(
            scope=FINAL_SCOPE).to_csv(os.path.join(out_dir, "shap_values.csv"))
        return explanation, sample, error

    importances = _attempt(failures, "permutation_importance", permutation)
    shap_result = _attempt(failures, "shap", shap_values)
    if importances is None and shap_result is None:
        return ("\nGlobal explanations: none could be computed "
                f"(permutation importance: {failures.get('permutation_importance')}; SHAP: {failures.get('shap')}).\n")

    table = (importances[importances["kind"] == "column"][["importance", "std"]] if importances is not None
             else pd.DataFrame({"importance": pd.Series(dtype=float), "std": pd.Series(dtype=float)}))
    mean_abs_shap = (pd.Series(np.abs(shap_result[0].values).mean(axis=0), index=shap_result[0].feature_names)
                     if shap_result is not None else pd.Series(dtype=float))
    table = (table.join(mean_abs_shap.rename("mean_abs_shap"), how="outer")
             .sort_values("importance", ascending=False, na_position="last"))
    table["rank_permutation"] = table["importance"].rank(ascending=False, method="min")
    table["rank_shap"] = table["mean_abs_shap"].rank(ascending=False, method="min")
    table["permutation_scope"], table["shap_scope"] = PERMUTATION_SCOPE, FINAL_SCOPE

    def rankings():
        plot_rankings(table, metric, os.path.join(out_dir, "rankings.png"))
        table.to_csv(os.path.join(out_dir, "rankings.csv"))         # with both scope columns
    _attempt(failures, "rankings", rankings)

    top = lambda column: ", ".join(table[column].dropna().sort_values(ascending=False).index[:3])
    permutation_line = (f"Permutation importance -- FOLD MODELS, not the saved model: drop in {metric} on the "
                        f"validation rows of each of the {len(folds)} temporal folds (original columns; a copy of the "
                        "pipeline refit on each fold's training rows).\n"
                        if importances is not None else
                        f"Permutation importance: FAILED ({failures['permutation_importance']}).\n")
    shap_line = (f"mean |SHAP| -- SAVED MODEL, in-sample: average change in the probability, on "
                 f"{len(shap_result[1])} development rows (rows the model was trained on) with "
                 f"{min(explain_config.get('n_background', 100), len(X))} background rows "
                 f"(additivity check: largest error {shap_result[2]:.1e}).\n"
                 if shap_result is not None else f"mean |SHAP|: FAILED ({failures['shap']}).\n")
    report = ("\nGlobal explanations (two scopes, side by side in rankings.csv / rankings.png)\n"
              + permutation_line + shap_line
              + "A missingness indicator has no permutation row: shuffling its source column shuffles it too.\n"
              + table.to_string(float_format=lambda v: f"{v:.4f}", na_rep="")
              + (f"\n\nTop 3 by permutation importance: {top('importance')}" if importances is not None else "\n")
              + (f"\nTop 3 by mean |SHAP|: {top('mean_abs_shap')}\n" if shap_result is not None else "\n"))
    groups = importances[importances["kind"] == "group"] if importances is not None else pd.DataFrame()
    if not groups.empty:
        report += ("\nGroups shuffled together (correlated columns share their importance; the group shows "
                   "what the set carries together):\n"
                   + "\n".join(f"  {name:<28s} {row['importance']:+.4f} ± {row['std']:.4f}   (columns: "
                               f"{', '.join(explain_config['groups'][name])})" for name, row in groups.iterrows())
                   + "\n")
    return report + f"Plots and tables: {os.path.relpath(out_dir)} (rankings.png: both rankings side by side)\n"


def explain_rows(fitted, X, rows: pd.DataFrame, explain_config: dict, preprocessing_config: dict, out_dir,
                 failures: dict = None) -> str:
    """
    Explains each row of `rows` (its index names the files) with a SHAP waterfall, a LIME plot
    and both side by side, saved to `out_dir`, and returns a report with both explanations and
    LIME's stability over `explain.lime_seeds`. `X` gives the background: what "an average
    purchase" looks like. SHAP and LIME run separately: when one fails (recorded in
    `failures`), the other is still saved and reported.
    """
    failures = {} if failures is None else failures
    if rows.empty:
        return "\nLocal explanations: none of explain.ids is in the development set.\n"
    seed = explain_config.get("random_state")
    num_features = explain_config.get("lime_num_features", 5)
    os.makedirs(out_dir, exist_ok=True)
    columns = input_columns(preprocessing_config)

    explanation = _attempt(failures, "shap_local", lambda: shap_explanation(
        fitted, rows, X, explain_config.get("n_background", 100), seed))
    limes = _attempt(failures, "lime", lambda: lime_explanations(fitted, X, rows, preprocessing_config, num_features, seed))
    probabilities = fitted.predict_proba(rows)[:, 1]
    shown = fill_history(fitted, rows)                      # the values the model starts from
    threshold = getattr(fitted, "threshold", 0.5)

    def shap_row(i, row_id):
        import shap
        person = explanation[i]
        person.data = np.array([shown.iloc[i].get(name, value) for name, value in zip(person.feature_names, person.data)],
                               dtype=object)
        shap.plots.waterfall(person, max_display=10, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"shap_waterfall_{row_id}.png"), dpi=150)
        plt.close("all")
        contributions = pd.Series(explanation.values[i], index=explanation.feature_names)
        values = pd.Series([_fmt(v) for v in person.data], index=person.feature_names)
        top = contributions.reindex(contributions.abs().sort_values(ascending=False).index)[:5]
        text = (f"  SHAP (base {explanation.base_values[i]:.3f} + contributions = probability):\n"
                + "".join(f"    {name:<32s} {value:+.3f}   (value {values[name]})\n" for name, value in top.items()))
        return text, contributions, values

    def lime_row(i, row_id, lime):
        lime.as_pyplot_figure()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"lime_{row_id}.png"), dpi=150)
        plt.close("all")
        reference = lime_top_features(lime, columns)
        stability = []
        for other in explain_config.get("lime_seeds", []):
            again = lime_explanations(fitted, X, rows.iloc[[i]], preprocessing_config, num_features, other)[0]
            stability.append((other, lime_top_features(again, columns), again.score))
        text = (f"  LIME (local linear model {lime.local_pred[0]:.3f}, fidelity R2 {lime.score:.2f}):\n"
                + "".join(f"    {rule:<45s} {weight:+.3f}\n" for rule, weight in lime.as_list()))
        if stability:
            same = sum(set(features) == set(reference) for _, features, _ in stability)
            text += (f"  LIME stability: top 3 with seed {seed}: {', '.join(reference)}; same set with "
                     f"{same}/{len(stability)} other seeds\n"
                     + "".join(f"    seed {s}: {', '.join(features)} (fidelity {score:.2f})\n"
                               for s, features, score in stability))
        return text

    report = (f"\nLocal explanations of the saved model, in-sample development rows (probability of a "
              f"repurchase within 90 days; decision threshold {threshold:.4f})\n")
    for i, row_id in enumerate(rows.index):
        report += (f"\nPurchase {row_id}: probability {probabilities[i]:.3f} -> predicted "
                   f"{'repurchase' if probabilities[i] >= threshold else 'no repurchase'}\n")
        shap_part = _attempt(failures, "shap_local", lambda: shap_row(i, row_id)) if explanation is not None else None
        lime = limes[i] if limes is not None else None
        lime_text = _attempt(failures, "lime", lambda: lime_row(i, row_id, lime)) if lime is not None else None
        report += shap_part[0] if shap_part is not None else f"  SHAP: FAILED ({failures.get('shap_local')})\n"
        report += lime_text if lime_text is not None else f"  LIME: FAILED ({failures.get('lime')})\n"
        if shap_part is not None and lime is not None:
            _attempt(failures, "shap_lime_plot", lambda: plot_person(
                row_id, probabilities[i], explanation.base_values[i], shap_part[1], shap_part[2], lime,
                os.path.join(out_dir, f"person_{row_id}.png")))
    return report + f"\nPlots: {os.path.relpath(out_dir)} (person_<id>.png: SHAP and LIME side by side)\n"


def explain_final_model(fitted, X, y, folds, ids, explain_config: dict, preprocessing_config: dict, metric: str,
                        out_dir, model_description: str = "the saved model", related: str = None) -> str:
    """
    What main.py calls, after the model, the predictions and the run report are saved: the
    global and local explanations of `fitted`. Never raises. Each method that fails is warned
    about, listed at the end of the returned report and recorded in `out_dir/status.json`
    (state 'complete', 'partial' or 'failed', with the error of each failed method).
    `model_description` says which fit `fitted` is; `related` names the folder of the OOF
    explanations of the same run, when there are any. Both go in the report and README.md.
    """
    failures = {}
    header = (f"\nExplanations of the saved model: {model_description}. SHAP and LIME use development rows, "
              "which this model was trained on (in-sample); permutation importance uses fold models.\n"
              + (f"Out-of-fold explanations of the fold models: {related}\n" if related else ""))
    _attempt(failures, "readme", lambda: _write_final_readme(out_dir, model_description, related))
    report = header + (_attempt(failures, "global", lambda: explain_global(
        fitted, X, y, folds, explain_config, preprocessing_config, metric, out_dir, failures)) or "")
    rows = _attempt(failures, "row_choice", lambda: choose_rows(fitted, X, ids, explain_config))
    if rows is not None:
        report += _attempt(failures, "local", lambda: explain_rows(
            fitted, X, rows, explain_config, preprocessing_config, out_dir, failures)) or ""
    state = "complete" if not failures else ("failed" if not report[len(header):].strip() else "partial")
    if failures:
        report += ("\nExplanation failures (the model, predictions and report were saved before them):\n"
                   + "".join(f"  {method}: {error}\n" for method, error in failures.items()))
    try:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "status.json"), "w", encoding="utf-8") as file:
            json.dump({"state": state, "model": model_description, "shap_lime_scope": FINAL_SCOPE,
                       "permutation_scope": PERMUTATION_SCOPE, "oof_explanations": related,
                       "failures": failures}, file, indent=2)
    except Exception as exc:
        warnings.warn(f"Could not write the explanation status: {type(exc).__name__}: {exc}", RuntimeWarning)
    return report


def _write_final_readme(out_dir, model_description: str, related: str = None) -> None:
    os.makedirs(out_dir, exist_ok=True)
    text = ("# Explanations of the saved model\n\n"
            f"Model: {model_description} (the pipeline that predicts test.csv).\n\n"
            "- `shap_values.csv`, `shap_bar.png`, `shap_beeswarm.png`, `shap_waterfall_<id>.png`, `lime_<id>.png`, "
            "`person_<id>.png`: the saved model, on development rows it was trained on (in-sample). They show what "
            "the model uses, not how well it generalises.\n"
            "- `permutation_importance.png`, `permutation_groups.csv`: fold models (a copy refit on each fold's "
            "training rows), scored on that fold's validation rows. Not the saved model.\n"
            "- `rankings.csv` / `rankings.png`: both side by side; `permutation_scope` and `shap_scope` say which is which.\n"
            "- `status.json`: which methods failed, if any.\n\n"
            + (f"Out-of-fold explanations of the original fold models of this run: `{related}`.\n" if related else
               "This run has no out-of-fold explanations (`classification.explainability.enabled` is off).\n"))
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as file:
        file.write(text)
