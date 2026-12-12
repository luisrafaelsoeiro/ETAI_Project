"""Optional numeric steps of the recipe (notebook 04):

  - `SkewLog1p`, `Winsorizer`: transforms fitted after imputation/bounds and before scaling;
  - `AnomalyScore`: appends how unusual each row is, after scaling (`preprocessing.anomaly`).
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.utils.validation import check_is_fitted

ANOMALY_METHODS = ("none", "isolation_forest", "lof")


class AnomalyScore(TransformerMixin, BaseEstimator):
    """
    Fitted step: appends one column, `anomaly_score`, to the scaled numeric block -- how
    unusual each row is compared with the training rows (higher = more unusual). Rows are
    never removed. It is the last step of the numeric branch of `build_preprocessor`, so the
    detector sees the imputed, bounded and scaled numeric columns only (not the cross-fitted
    target encodings, which differ between training and scored rows, and not the 0/1 flags).

    `method`:
      - "isolation_forest": the theory's s(x) = -score_samples, about 0.5 for ordinary rows and
        close to 1 for anomalies (no scaling needed);
      - "lof": the Local Outlier Factor, about 1 for ordinary rows (`novelty=True`, so new rows
        can be scored). `n_neighbors` must exceed the largest group of identical rows, or the
        scores explode (notebook 04, section 11.2).

    `fit_transform` (what the Pipeline calls on training rows) gives LOF's training rows their
    proper LOF (`negative_outlier_factor_`), without counting each row as its own neighbour.
    """

    def __init__(self, method: str = "isolation_forest", n_neighbors: int = 20,
                 n_estimators: int = 100, random_state=None):
        self.method = method
        self.n_neighbors = n_neighbors
        self.n_estimators = n_estimators
        self.random_state = random_state

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        if self.method == "isolation_forest":
            self.detector_ = IsolationForest(n_estimators=self.n_estimators, random_state=self.random_state)
        elif self.method == "lof":
            self.detector_ = LocalOutlierFactor(n_neighbors=self.n_neighbors, novelty=True)
        else:
            raise ValueError(f"Unknown anomaly method: {self.method}. Options: isolation_forest, lof")
        self.detector_.fit(X)
        self.n_features_in_ = X.shape[1]
        return self

    def fit_transform(self, X, y=None, **fit_params):
        self.fit(X)
        X = np.asarray(X, dtype=float)
        if self.method == "lof":
            return np.column_stack([X, -self.detector_.negative_outlier_factor_])
        return np.column_stack([X, -self.detector_.score_samples(X)])

    def transform(self, X):
        check_is_fitted(self, "detector_")
        X = np.asarray(X, dtype=float)
        return np.column_stack([X, -self.detector_.score_samples(X)])

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        return np.append(np.asarray(input_features, dtype=object), "anomaly_score")


def build_anomaly_step(anomaly_config: dict, random_state=None):
    """The `AnomalyScore` step described by `preprocessing.anomaly`, or None for `method: none`."""
    config = dict(anomaly_config or {})
    method = config.get("method", "none")
    if method not in ANOMALY_METHODS:
        raise ValueError(f"Unknown anomaly method: {method}. Options: {', '.join(ANOMALY_METHODS)}")
    if method == "none":
        return None
    return AnomalyScore(method=method, n_neighbors=config.get("n_neighbors", 20),
                        n_estimators=config.get("n_estimators", 100),
                        random_state=config.get("random_state", random_state))


class SkewLog1p(TransformerMixin, BaseEstimator):
    """`log1p` on the non-negative columns whose training-fold |skewness| exceeds
    `minimum_skew`. `targets` (optional) limits the candidates to those columns, e.g. the
    money and count columns (notebook 04, section 8); None = every numeric column."""

    def __init__(self, columns, minimum_skew=2, targets=None):
        self.columns = columns
        self.minimum_skew = minimum_skew
        self.targets = targets

    def fit(self, X, y=None):
        frame = pd.DataFrame(np.asarray(X), columns=self.columns)
        candidates = self.columns if self.targets is None else [c for c in self.columns if c in set(self.targets)]
        self.columns_ = [c for c in candidates
                         if frame[c].min() >= 0 and abs(frame[c].skew()) > self.minimum_skew]
        self.positions_ = [list(self.columns).index(c) for c in self.columns_]
        return self

    def transform(self, X):
        check_is_fitted(self, "positions_")
        result = np.asarray(X, dtype=float).copy()
        # The columns were chosen because they are non-negative on the training rows, where this is
        # exactly log1p. A negative value outside that range (an inconsistent new record, or the
        # impossible rows permutation importance builds by shuffling one count against the others)
        # gets sign(x) * log1p(|x|): monotonic and continuous, instead of stopping predict.py.
        values = result[:, self.positions_]
        result[:, self.positions_] = np.sign(values) * np.log1p(np.abs(values))
        return result

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns if input_features is None else input_features)


class Winsorizer(TransformerMixin, BaseEstimator):
    """Clips each column at the `lower`/`upper` quantiles learned on the training fold.
    `targets` (optional) limits the clipping to those columns; the others pass unchanged."""

    def __init__(self, columns, lower=0.01, upper=0.99, targets=None):
        self.columns = columns
        self.lower = lower
        self.upper = upper
        self.targets = targets

    def fit(self, X, y=None):
        if not 0 <= self.lower <= self.upper <= 1:
            raise ValueError("Winsorisation quantiles must satisfy 0 <= lower <= upper <= 1.")
        X = np.asarray(X, dtype=float)
        self.lower_limits_ = np.quantile(X, self.lower, axis=0)
        self.upper_limits_ = np.quantile(X, self.upper, axis=0)
        if self.targets is not None:
            keep = ~np.isin(np.asarray(self.columns, dtype=object), list(self.targets))
            self.lower_limits_[keep], self.upper_limits_[keep] = -np.inf, np.inf
        return self

    def transform(self, X):
        check_is_fitted(self, "lower_limits_")
        return np.clip(np.asarray(X, dtype=float), self.lower_limits_, self.upper_limits_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns if input_features is None else input_features)
