"""Fold-local purchase history. Query batches never become a history source."""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from src.cleaning import fill_from_customer_history, prepare_table
from src.data import load_data


class HistorySource:
    """The prepared train.csv purchases (`prepare_table` output, before any row is dropped)
    that a `CustomerHistoryFiller` may look up, with every target column removed.

    Built once -- by `prepare_task_data`, or by `task_preprocessing_config` when it is given
    none -- and shared, never copied: deepcopy (recipes, sklearn clone) returns the same
    object, so a fit never reloads or re-prepares a file.
    """

    def __init__(self, table: pd.DataFrame, target_columns=()):
        self.table = table.drop(columns=[c for c in target_columns if c in table.columns])

    @classmethod
    def from_config(cls, config: dict) -> "HistorySource":
        """Load and prepare `data.train_path` -- once, when a recipe is built without one."""
        raw = load_data(config["data"]["train_path"], config["diagnostics"].get("placeholder_tokens"))
        table, _ = prepare_table(raw, config)
        return cls(table, config["data"].get("target_columns", []))

    def __deepcopy__(self, memo):
        return self

    def __eq__(self, other):
        return isinstance(other, HistorySource) and (self is other or self.table.equals(other.table))

    __hash__ = object.__hash__

    def __repr__(self):
        return f"HistorySource({len(self.table)} prepared training purchases)"


class CustomerHistoryFiller(TransformerMixin, BaseEstimator):
    """Freeze prepared train.csv context at the last date passed to fit.

    Earlier unlabelled purchases/non-returners remain usable for regression: the
    reference file supplies predictors, never targets. The temporal training cutoff
    excludes the embargo and validation period, including in nested CV. Dates/IDs
    remain context columns; the subsequent ColumnTransformer selects predictors only.
    The source is `config["source"]`, a `HistorySource` built once with the recipe: fit
    only cuts it at the training cutoff (no file is read); prediction uses the stored
    target-free history only.
    """

    def __init__(self, config):
        self.config = config

    def fit(self, X, y=None):
        cfg = self.config
        rules = cfg["diagnostics"]["customer_history"]
        date = rules["date_column"]
        if X.empty or X[date].isna().any():
            raise ValueError("History fitting requires non-missing training dates.")
        source = cfg.get("source")
        if not isinstance(source, HistorySource):
            raise ValueError("No history source: build the recipe with task_preprocessing_config, "
                             "or put a HistorySource under customer_history['source'].")
        self.cutoff_ = X[date].max()
        columns = list(dict.fromkeys([
            cfg["data"]["id_column"], rules["key"], date, rules["order_column"],
            *rules.get("last_observed_columns", []),
            *([rules["previous_purchase_gap"]] if rules.get("previous_purchase_gap") else []),
        ]))
        table = source.table
        self.history_ = table.loc[table[date] <= self.cutoff_, columns].copy()
        self.feature_names_in_ = X.columns.to_numpy()
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "history_")
        return fill_from_customer_history(
            X, self.history_, self.config["diagnostics"], self.config["data"]["id_column"],
        )[0]

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_ if input_features is None else input_features
