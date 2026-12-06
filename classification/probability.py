"""Cloneable probability/decision wrappers for chronological classification."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.utils.validation import check_is_fitted


class TemporalCalibratedClassifier(ClassifierMixin, BaseEstimator):
    """Fit sigmoid calibration on strictly past-trained, temporal OOF margins.

    The entire preprocessing pipeline is refitted in every calibration fold.
    Refit the base on all authorised training rows afterwards. No outer validation
    labels enter calibration. Calibration does not tune the decision threshold.
    """
    def __init__(self, estimator, date_column="purchase_date", n_splits=3, gap_days=90):
        self.estimator = estimator
        self.date_column = date_column
        self.n_splits = n_splits
        self.gap_days = gap_days

    def fit(self, X, y):
        from src.evaluate import temporal_folds
        y = np.asarray(y)
        if not np.array_equal(np.unique(y), [0, 1]):
            raise ValueError("Temporal calibration requires binary classes 0 and 1.")
        dates = pd.to_datetime(X[self.date_column])
        margins, targets = [], []
        for train, val in temporal_folds(dates, self.n_splits, self.gap_days):
            if np.unique(y[train]).size < 2:
                continue
            # Some very early nested folds may have too few minority examples for
            # the five-fold TargetEncoder. Require both classes to have >= 5 rows.
            if np.bincount(y[train].astype(int), minlength=2).min() < 5:
                continue
            model = clone(self.estimator).fit(X.iloc[train], y[train])
            margins.append(np.asarray(model.decision_function(X.iloc[val])).reshape(-1, 1))
            targets.append(y[val])
        if not targets or np.unique(np.concatenate(targets)).size != 2:
            raise ValueError("Insufficient temporal OOF data for SVM calibration; "
                             "review the number of folds, keeping the temporal gap.")
        self.calibrator_ = LogisticRegression(C=1., max_iter=1000).fit(
            np.concatenate(margins), np.concatenate(targets))
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "estimator_")
        margins = np.asarray(self.estimator_.decision_function(X)).reshape(-1, 1)
        return self.calibrator_.predict_proba(margins)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class ThresholdClassifier(ClassifierMixin, BaseEstimator):
    """Apply one fixed, configured threshold consistently in CV, inference and CSV."""
    def __init__(self, estimator, threshold=0.5):
        self.estimator = estimator
        self.threshold = threshold

    def fit(self, X, y):
        if not 0 <= self.threshold <= 1:
            raise ValueError("classification.threshold must be between 0 and 1.")
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.classes_ = np.asarray(self.estimator_.classes_)
        if not np.array_equal(self.classes_, [0, 1]):
            raise ValueError("Expected binary classes 0 and 1.")
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)
