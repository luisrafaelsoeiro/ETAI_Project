"""
Regression models (how much will a returning customer spend in the next 90 days?).
Chosen in config.yaml -> regression.model, built here.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

# The buyer's rule (notebook 08): purchases in the last year x the customer's average
# purchase / 4, since 90 days is about a quarter of a year.
BUSINESS_RULE = "purchase_count_365d * prior_mean_purchase_value / 4"


def business_rule(X: pd.DataFrame, expression: str = BUSINESS_RULE) -> np.ndarray:
    """The rule on raw purchase rows (NaN where an input is missing)."""
    return pd.to_numeric(X.eval(expression, engine="python"), errors="coerce").to_numpy(dtype=float)


class SpendPipeline(Pipeline):
    """Keep predictions in the support of the EUR target, including in sklearn scoring.

    When the model step is a `RuleBlend`, the prediction is
    (1 - weight) * model + weight * business rule, the rule being computed on the raw rows
    given to the pipeline. A row whose rule cannot be computed uses the training mean spend.
    """

    def fit(self, X, y=None, **params):
        super().fit(X, y, **params)
        if isinstance(self._final_estimator, RuleBlend):
            self.rule_fallback_ = float(np.mean(np.asarray(y, dtype=float)))
        return self

    def predict(self, X, **params):
        return np.maximum(self.predict_unbounded(X, **params), 0.0)

    def predict_unbounded(self, X, **params):
        """Expose the underlying predictions for the clipping audit."""
        prediction = super().predict(X, **params)
        blend = self._final_estimator
        if not isinstance(blend, RuleBlend) or blend.weight == 0:
            return prediction
        return (1 - blend.weight) * prediction + blend.weight * self.rule(X)

    def rule(self, X) -> np.ndarray:
        """The business rule used by the blend, with the training mean where it is missing."""
        values = business_rule(X, self._final_estimator.expression)
        return np.where(np.isfinite(values), values, self.rule_fallback_)


class RuleBlend(RegressorMixin, BaseEstimator):
    """Marks a model whose predictions `SpendPipeline` averages with the business rule.

    The inner model (`regressor`, fitted as `.regressor_`) learns spend as usual; the blend
    happens in the pipeline, which still sees the raw purchase columns the rule needs.
    Averaging a learned model with a simple, stable rule is a forecast combination: the
    rule holds up when spending levels drift between periods, and the model adds what the
    rule ignores (notebook 08, section 3).
    """

    def __init__(self, regressor, weight=0.5, expression=BUSINESS_RULE):
        self.regressor = regressor
        self.weight = weight
        self.expression = expression

    def fit(self, X, y, **fit_params):
        if not 0 <= self.weight <= 1:
            raise ValueError("RuleBlend weight must be between 0 and 1.")
        self.regressor_ = clone(self.regressor).fit(X, y, **fit_params)
        return self

    def predict(self, X):
        return self.regressor_.predict(X)


class Log1pSmearingRegressor(RegressorMixin, BaseEstimator):
    """Learns log(1 + spend) and maps predictions back to the euro mean with Duan's smearing.

    exp(prediction) - 1 estimates the median spend, not the mean: on a skewed target it
    underpredicts the large spenders that dominate RMSE. Duan (1983) multiplies by the mean
    of exp(residual) on the training rows, which estimates E[1 + spend] without assuming
    normal errors. The fitted inner model is `.regressor_`.
    """

    def __init__(self, regressor):
        self.regressor = regressor

    def fit(self, X, y, **fit_params):
        log_target = np.log1p(np.asarray(y, dtype=float))
        self.regressor_ = clone(self.regressor).fit(X, log_target, **fit_params)
        residuals = log_target - self.regressor_.predict(X)
        self.smearing_ = float(np.mean(np.exp(residuals)))
        return self

    def predict(self, X):
        return np.exp(self.regressor_.predict(X)) * self.smearing_ - 1.0


_MODELS = {
    # always predicts the training mean -- the floor every real model must beat
    "dummy": DummyRegressor,
    "ridge": Ridge,
    "decision_tree": DecisionTreeRegressor,
    "random_forest": RandomForestRegressor,
    "gradient_boosting": GradientBoostingRegressor,
    "hist_gradient_boosting": HistGradientBoostingRegressor,
    "xgboost": XGBRegressor,
}


def build_model(model_config: dict):
    """Builds the model named by `model_config["type"]` with `model_config["params"]`.

    `model_config["target_transform"]` is `none`, `log1p` or `log1p_smearing`. With log1p the
    model learns log(1 + spend) and its predictions are mapped back to euros, so every metric
    stays in euros; `log1p_smearing` also applies Duan's smearing so the prediction estimates
    the mean, not the median. The fitted inner model is then `.regressor_`, and tuned params
    need the prefix `regressor__` (e.g. model__regressor__alpha).

    `model_config["rule_blend"]` (optional, {weight, expression}) averages the model with the
    business rule inside `SpendPipeline`: (1 - weight) * model + weight * rule. The model is
    then wrapped in `RuleBlend`, with the same `regressor__` prefix for tuning.
    """
    model_type = model_config["type"]
    params = model_config.get("params") or {}
    if model_type not in _MODELS:
        raise ValueError(f"Unknown regression model: {model_type}. Options: {list(_MODELS)}")
    model = _MODELS[model_type](**params)

    # YAML reads a bare none as the string "none", not as null
    transform = str(model_config.get("target_transform") or "none").lower()
    if transform == "log1p":
        model = TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)
    elif transform == "log1p_smearing":
        model = Log1pSmearingRegressor(model)
    elif transform != "none":
        raise ValueError(f"Unknown target_transform: {transform}. Options: none, log1p, log1p_smearing")

    blend = model_config.get("rule_blend")
    if blend:
        return RuleBlend(model, weight=blend.get("weight", 0.5), expression=blend.get("expression", BUSINESS_RULE))
    return model
