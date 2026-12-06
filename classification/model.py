"""
Classification models (will the customer buy again within 90 days?). Chosen in
config.yaml -> classification.model, built here.
"""
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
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
        try:
            from treeple.tree import ObliqueDecisionTreeClassifier
            from treeple import ObliqueRandomForestClassifier
        except ImportError as exc:
            raise ImportError("Oblique models require treeple; install requirements-oblique.txt "
                              "in a compatible environment.") from exc
        cls = {"oblique_tree": ObliqueDecisionTreeClassifier,
               "oblique_random_forest": ObliqueRandomForestClassifier}[model_type]
        return cls(**params)
    if model_type not in _MODELS:
        raise ValueError(f"Unknown classification model: {model_type}. Options: {list(_MODELS) + list(OBLIQUE_TYPES)}")
    return _MODELS[model_type](**params)


# Optional dependency: ordinary models do not require treeple.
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
    return ThresholdClassifier(estimator, threshold=task_cfg.get("threshold", 0.5))
