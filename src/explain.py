"""
Explaining the final classifier (notebook 14): permutation importance, SHAP and LIME.

`main.py` calls `explain_global` and `explain_rows` on the final pipeline (refit on all
development rows: the model that is saved and predicts test.csv) when `explain.enabled`,
and saves every plot and table to `results/explain_<run>/`.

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
import os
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


def explain_global(fitted, X, y, folds, explain_config: dict, preprocessing_config: dict, metric: str,
                   out_dir) -> str:
    """
    Saves the global explanations of the fitted pipeline to `out_dir` -- permutation importance
    (per fold, original columns and the configured groups), SHAP bar and beeswarm plots, both
    rankings side by side, and the tables as CSV -- and returns a report comparing the rankings.
    """
    import shap
    seed = explain_config.get("random_state")
    os.makedirs(out_dir, exist_ok=True)

    importances = permutation_importances(fitted, X, y, folds, metric, input_columns(preprocessing_config),
                                          explain_config.get("groups"), explain_config.get("n_repeats", 5), seed)
    sample = X.sample(min(explain_config.get("n_rows", 1000), len(X)), random_state=seed)
    explanation = shap_explanation(fitted, sample, X, explain_config.get("n_background", 100), seed)
    error = additivity_error(fitted, sample, explanation)
    mean_abs_shap = pd.Series(np.abs(explanation.values).mean(axis=0), index=explanation.feature_names)

    columns = importances[importances["kind"] == "column"]
    ax = columns["importance"][::-1].plot.barh(xerr=columns["std"][::-1], color="#2a78d6",
                                               figsize=(8, 0.3 * len(columns) + 1.5))
    ax.set_xlabel(f"drop in {metric} when the column is shuffled")
    ax.set_title("Permutation importance (validation rows of each fold)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "permutation_importance.png"), dpi=150)
    plt.close("all")
    for name, plot in [("shap_bar", shap.plots.bar), ("shap_beeswarm", shap.plots.beeswarm)]:
        plot(explanation, max_display=15, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{name}.png"), dpi=150)
        plt.close("all")

    table = (columns[["importance", "std"]].join(mean_abs_shap.rename("mean_abs_shap"), how="outer")
             .sort_values("importance", ascending=False, na_position="last"))
    table["rank_permutation"] = table["importance"].rank(ascending=False, method="min")
    table["rank_shap"] = table["mean_abs_shap"].rank(ascending=False, method="min")
    plot_rankings(table, metric, os.path.join(out_dir, "rankings.png"))
    table.to_csv(os.path.join(out_dir, "rankings.csv"))
    groups = importances[importances["kind"] == "group"]
    groups.to_csv(os.path.join(out_dir, "permutation_groups.csv"))
    pd.DataFrame(explanation.values, columns=explanation.feature_names, index=sample.index).to_csv(
        os.path.join(out_dir, "shap_values.csv"))

    top = lambda column: ", ".join(table[column].dropna().sort_values(ascending=False).index[:3])
    report = ("\nGlobal explanations of the final model\n"
              f"Permutation importance: drop in {metric} on the validation rows of each of the {len(folds)} temporal "
              "folds (original columns; a copy of the pipeline refit on each fold's training rows).\n"
              f"mean |SHAP|: average change in the probability, on {len(sample)} development rows with "
              f"{min(explain_config.get('n_background', 100), len(X))} background rows "
              f"(additivity check: largest error {error:.1e}).\n"
              "A missingness indicator has no permutation row: shuffling its source column shuffles it too.\n"
              + table.to_string(float_format=lambda v: f"{v:.4f}", na_rep="")
              + f"\n\nTop 3 by permutation importance: {top('importance')}\nTop 3 by mean |SHAP|: {top('mean_abs_shap')}\n")
    if not groups.empty:
        report += ("\nGroups shuffled together (correlated columns share their importance; the group shows "
                   "what the set carries together):\n"
                   + "\n".join(f"  {name:<28s} {row['importance']:+.4f} ± {row['std']:.4f}   (columns: "
                               f"{', '.join(explain_config['groups'][name])})" for name, row in groups.iterrows())
                   + "\n")
    return report + f"Plots and tables: {os.path.relpath(out_dir)} (rankings.png: both rankings side by side)\n"


def explain_rows(fitted, X, rows: pd.DataFrame, explain_config: dict, preprocessing_config: dict, out_dir) -> str:
    """
    Explains each row of `rows` (its index names the files) with a SHAP waterfall, a LIME plot
    and both side by side, saved to `out_dir`, and returns a report with both explanations and
    LIME's stability over `explain.lime_seeds`. `X` gives the background: what "an average
    purchase" looks like.
    """
    if rows.empty:
        return "\nLocal explanations: none of explain.ids is in the development set.\n"
    import shap
    seed = explain_config.get("random_state")
    num_features = explain_config.get("lime_num_features", 5)
    os.makedirs(out_dir, exist_ok=True)
    columns = input_columns(preprocessing_config)

    explanation = shap_explanation(fitted, rows, X, explain_config.get("n_background", 100), seed)
    limes = lime_explanations(fitted, X, rows, preprocessing_config, num_features, seed)
    probabilities = fitted.predict_proba(rows)[:, 1]
    shown = fill_history(fitted, rows)                      # the values the model starts from
    threshold = getattr(fitted, "threshold", 0.5)

    report = (f"\nLocal explanations (probability of a repurchase within 90 days; decision threshold "
              f"{threshold:.4f})\n")
    for i, (row_id, lime) in enumerate(zip(rows.index, limes)):
        person = explanation[i]
        person.data = np.array([shown.iloc[i].get(name, value) for name, value in zip(person.feature_names, person.data)],
                               dtype=object)
        shap.plots.waterfall(person, max_display=10, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"shap_waterfall_{row_id}.png"), dpi=150)
        plt.close("all")
        lime.as_pyplot_figure()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"lime_{row_id}.png"), dpi=150)
        plt.close("all")

        contributions = pd.Series(explanation.values[i], index=explanation.feature_names)
        values = pd.Series([_fmt(v) for v in person.data], index=person.feature_names)
        plot_person(row_id, probabilities[i], explanation.base_values[i], contributions, values, lime,
                    os.path.join(out_dir, f"person_{row_id}.png"))
        top = contributions.reindex(contributions.abs().sort_values(ascending=False).index)[:5]
        reference = lime_top_features(lime, columns)
        stability = []
        for other in explain_config.get("lime_seeds", []):
            again = lime_explanations(fitted, X, rows.iloc[[i]], preprocessing_config, num_features, other)[0]
            stability.append((other, lime_top_features(again, columns), again.score))
        report += (f"\nPurchase {row_id}: probability {probabilities[i]:.3f} -> predicted "
                   f"{'repurchase' if probabilities[i] >= threshold else 'no repurchase'}\n"
                   f"  SHAP (base {explanation.base_values[i]:.3f} + contributions = probability):\n"
                   + "".join(f"    {name:<32s} {value:+.3f}   (value {values[name]})\n" for name, value in top.items())
                   + f"  LIME (local linear model {lime.local_pred[0]:.3f}, fidelity R2 {lime.score:.2f}):\n"
                   + "".join(f"    {rule:<45s} {weight:+.3f}\n" for rule, weight in lime.as_list()))
        if stability:
            same = sum(set(features) == set(reference) for _, features, _ in stability)
            report += (f"  LIME stability: top 3 with seed {seed}: {', '.join(reference)}; same set with "
                       f"{same}/{len(stability)} other seeds\n"
                       + "".join(f"    seed {s}: {', '.join(features)} (fidelity {score:.2f})\n"
                                 for s, features, score in stability))
    return report + f"\nPlots: {os.path.relpath(out_dir)} (person_<id>.png: SHAP and LIME side by side)\n"
