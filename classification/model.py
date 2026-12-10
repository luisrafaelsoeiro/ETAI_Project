"""
Classification models (will the customer buy again within 90 days?). Chosen in
config.yaml -> classification.model, built here.
"""
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    BaggingClassifier, ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.random_projection import SparseRandomProjection
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

_MODELS = {
    # always predicts the most frequent class -- the floor every real model must beat
    "dummy": DummyClassifier,
    "logistic_regression": LogisticRegression,
    "knn": KNeighborsClassifier,
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "extra_trees": ExtraTreesClassifier,
    # support vector machine; needs `probability: true` for predict_proba (ROC-AUC, Brier, thresholds)
    "svm": SVC,
    "gradient_boosting": GradientBoostingClassifier,
    "hist_gradient_boosting": HistGradientBoostingClassifier,
    "xgboost": XGBClassifier,
}


def build_model(model_config: dict):
    """Builds the model named by `model_config["type"]` with `model_config["params"]`."""
    model_type = model_config["type"]
    params = model_config.get("params") or {}
    if model_type in OBLIQUE_TYPES:
        return _build_oblique(model_type, params)
    if model_type not in _MODELS:
        raise ValueError(f"Unknown classification model: {model_type}. Options: {list(_MODELS) + list(OBLIQUE_TYPES)}")
    return _MODELS[model_type](**params)


def _build_oblique(kind, params):
    """Class W6 construction: random projection followed by an axis-parallel tree.

    In original feature coordinates the projected splits are generally oblique.
    Bagging clones the entire projection/tree pipeline, including its random seeds.
    Flat config parameters are mapped to native sklearn nested parameter names.
    """
    params = dict(params)
    seed = params.pop("random_state", 42)
    projection = SparseRandomProjection(
        n_components=params.pop("n_components", 20),
        density=params.pop("density", 0.3),
        dense_output=True, random_state=seed)
    tree = DecisionTreeClassifier(
        max_depth=params.pop("max_depth", 6),
        min_samples_leaf=params.pop("min_samples_leaf", 10),
        random_state=seed)
    base = Pipeline([("projection", projection), ("tree", tree)])
    if kind == "oblique_random_forest":
        model = BaggingClassifier(
            estimator=base, n_estimators=params.pop("n_estimators", 300),
            max_samples=params.pop("max_samples", 0.8),
            bootstrap=True, n_jobs=params.pop("n_jobs", -1), random_state=seed)
    else:
        model = base
    # Native nested keys are also accepted, e.g. when freezing Optuna results.
    # Reject obsolete treeple-specific parameters rather than silently ignoring them.
    unknown = set(params) - set(model.get_params(deep=True))
    if unknown:
        raise ValueError(f"Unknown {kind} parameters: {sorted(unknown)}")
    return model.set_params(**params)


# All model types use the standard sklearn dependency.
OBLIQUE_TYPES = ("oblique_tree", "oblique_random_forest")
BLEND_MEMBERS = {
    "blend_lr_et": ("lr", "et"),
    "blend_lr_svm_et": ("lr", "svm", "et"),
}


def resolve_model_config(task_cfg):
    """Merge type-specific defaults and explicit overrides without modifying the config."""
    chosen = task_cfg["model"]
    kind = chosen["type"]
    defaults = (task_cfg.get("model_defaults") or {}).get(kind, {})
    return {**chosen, "params": {**defaults, **(chosen.get("params") or {})}}


def build_configured_pipeline(prep_cfg, model_cfg, task_cfg, date_column, gap_days):
    """Production classifier: same recipe for every member; temporal SVM calibration.

    This is distinct from build_model (the historical notebook's low-level factory).
    """
    from src.pipeline import build_pipeline
    from classification.probability import TemporalCalibratedClassifier, ThresholdClassifier
    from sklearn.ensemble import VotingClassifier

    def individual(spec):
        if spec["type"] == "svm":
            spec = {**spec, "params": {**(spec.get("params") or {}), "probability": False}}
            base = build_pipeline(prep_cfg, build_model(spec))
            return TemporalCalibratedClassifier(
                base, date_column=date_column, gap_days=gap_days,
                n_splits=task_cfg.get("calibration_splits", 3))
        return build_pipeline(prep_cfg, build_model(spec))

    kind = model_cfg["type"]
    if kind in BLEND_MEMBERS:
        params = model_cfg.get("params") or {}
        unknown = set(params) - {"weights", "members"}
        if unknown:
            raise ValueError(f"Unknown blend parameters: {sorted(unknown)}")
        members = {**task_cfg.get("ensemble_members", {}), **(params.get("members") or {})}
        names = BLEND_MEMBERS[kind]
        if set(names) - set(members):
            raise ValueError(f"Missing ensemble_members entries: {set(names) - set(members)}")
        estimators = []
        for name in names:
            spec = members[name]
            defaults = (task_cfg.get("model_defaults") or {}).get(spec["type"], {})
            spec = {**spec, "params": {**defaults, **(spec.get("params") or {})}}
            estimators.append((name, individual(spec)))
        estimator = VotingClassifier(estimators=estimators, voting="soft", weights=params.get("weights"))
    else:
        estimator = individual(model_cfg)
    pipeline = ThresholdClassifier(estimator, threshold=task_cfg.get("threshold", 0.5))
    frozen = task_cfg.get("frozen_params") or {}
    if frozen:
        if "threshold" in frozen or task_cfg.get("frozen_model_type") != kind:
            raise ValueError("Frozen parameters must match the model; threshold belongs in classification.threshold")
        pipeline.set_params(**frozen)
    return pipeline
