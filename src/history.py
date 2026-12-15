"""Fold-local purchase history and past labels. Query batches never become a history source.

Both steps answer nb13's question -- "at the moment of this prediction, could we have known
this?" -- with a date rule:
  - `CustomerHistoryFiller`: a customer's earlier PREDICTORS (never targets) from train.csv;
  - `PastLabelFeatures`: a customer's earlier LABELS, only once their 90-day window is over.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from src.cleaning import fill_from_customer_history, fill_gaps_from_bounds, prepare_table
from src.data import load_data

HISTORY_POLICIES = ("frozen", "growing")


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
    """Fills gaps from the same customer's strictly earlier train.csv purchases (predictors only).

    `diagnostics.customer_history.policy` decides how far the source reaches:
      - "frozen" (default): up to the last training date + `lookahead_days`. With
        `lookahead_days` = the CV gap, the gap (embargo) rows are history but not training
        rows (nb13 §2: their labels are incomplete, their predictors are known), and every
        validation row sees the history known at the start of its block -- the situation of
        test.csv, whose rows may only use train.csv as context. 0 = stop at the last training date.
      - "growing": every train.csv purchase, so each row uses all of its own past, including
        earlier validation / locked-test purchases (nb13 §4: a business that scores purchases
        as they happen knows them). For test.csv both policies give the whole train.csv.
    Every lookup still needs the same customer and a strictly earlier date, so no policy lets
    a row see its own future. Earlier unlabelled purchases / non-returners remain usable for
    regression: the reference file supplies predictors, never targets. Dates/IDs remain context
    columns; the subsequent ColumnTransformer selects predictors only.
    The source is `config["source"]`, a `HistorySource` built once with the recipe: fit only
    cuts it by the policy above (no file is read); prediction uses the stored target-free
    history only.
    """

    def __init__(self, config):
        self.config = config

    def fit(self, X, y=None):
        cfg = self.config
        rules = cfg["diagnostics"]["customer_history"]
        date = rules["date_column"]
        policy = rules.get("policy", "frozen")
        if policy not in HISTORY_POLICIES:
            raise ValueError(f"Unknown customer_history policy: {policy}. Options: {list(HISTORY_POLICIES)}")
        if X.empty or X[date].isna().any():
            raise ValueError("History fitting requires non-missing training dates.")
        source = cfg.get("source")
        if not isinstance(source, HistorySource):
            raise ValueError("No history source: build the recipe with task_preprocessing_config, "
                             "or put a HistorySource under customer_history['source'].")
        self.cutoff_ = X[date].max()                                   # last training date
        self.history_end_ = (self.cutoff_ + pd.Timedelta(days=rules.get("lookahead_days", 0))
                             if policy == "frozen" else None)          # None: no end (growing)
        columns = list(dict.fromkeys([
            cfg["data"]["id_column"], rules["key"], date, rules["order_column"],
            *rules.get("last_observed_columns", []),
            *([rules["previous_purchase_gap"]] if rules.get("previous_purchase_gap") else []),
        ]))
        table = source.table
        kept = table[date].notna() if self.history_end_ is None else table[date] <= self.history_end_
        self.history_ = table.loc[kept, columns].copy()
        self.feature_names_in_ = X.columns.to_numpy()
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "history_")
        out = fill_from_customer_history(
            X, self.history_, self.config["diagnostics"], self.config["data"]["id_column"],
        )[0]
        # what the history could not recover: the gap columns from the row's own window counts
        bounds = self.config["diagnostics"].get("gap_bounds") or {}
        if bounds.get("use", False):
            out = fill_gaps_from_bounds(out, bounds)[0]
        return out

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_ if input_features is None else input_features


PAST_LABEL_FEATURES = ["past_labelled_purchases", "past_return_rate"]


class PastLabelFeatures(TransformerMixin, BaseEstimator):
    """The customer's own return history, from labels that were already known (nb13 §7-8).

    A purchase's label ("bought again within `horizon_days`?") is only known `horizon_days`
    after its date. `fit` stores the (customer, date, label) of the TRAINING rows; `transform`
    gives each row the labels of the same customer's training purchases dated strictly before
    (row date - `horizon_days`) -- a "shift by the horizon" -- and adds:
      - `past_labelled_purchases`: how many such purchases (0 when none);
      - `past_return_rate`: the share of them that were followed by a return (NaN when none:
        the pipeline's imputer fills it, `past_labelled_purchases` = 0 marks it).
    A row never sees its own label, a later label or a validation label. Fitted inside the
    Pipeline, so each fold uses its own training labels only.
    """

    def __init__(self, key="customer_id", date_column="purchase_date", horizon_days=90):
        self.key = key
        self.date_column = date_column
        self.horizon_days = horizon_days

    def fit(self, X, y):
        if y is None:
            raise ValueError("PastLabelFeatures needs the training labels.")
        labels = pd.DataFrame({"_key": pd.to_numeric(X[self.key], errors="coerce").astype("float64").to_numpy(),
                               "_date": pd.to_datetime(X[self.date_column]).astype("datetime64[ns]").to_numpy(),
                               "_label": pd.to_numeric(pd.Series(np.asarray(y)), errors="coerce").to_numpy()})
        labels = labels.dropna().sort_values(["_key", "_date"], kind="mergesort")
        group = labels.groupby("_key", sort=False)["_label"]
        labels["_count"] = group.cumcount() + 1
        labels["_sum"] = group.cumsum()
        # one row per (customer, date): the cumulative totals after that day's purchases
        self.labels_ = (labels.drop_duplicates(["_key", "_date"], keep="last")
                        .sort_values("_date", kind="mergesort")[["_key", "_date", "_count", "_sum"]]
                        .reset_index(drop=True))
        self.feature_names_in_ = X.columns.to_numpy()
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "labels_")
        queries = pd.DataFrame({
            "_key": pd.to_numeric(X[self.key], errors="coerce").astype("float64").to_numpy(),
            "_date": (pd.to_datetime(X[self.date_column]).astype("datetime64[ns]")
                      - pd.Timedelta(days=self.horizon_days)).to_numpy(),
            "_row": np.arange(len(X)),
        }).dropna(subset=["_key", "_date"]).sort_values("_date", kind="mergesort")
        count = np.zeros(len(X))
        total = np.full(len(X), np.nan)
        if len(queries) and len(self.labels_):
            known = pd.merge_asof(queries, self.labels_, on="_date", by="_key", direction="backward",
                                  allow_exact_matches=False)              # label window closed BEFORE the row
            rows = known["_row"].to_numpy()
            count[rows] = known["_count"].fillna(0).to_numpy()
            total[rows] = known["_sum"].to_numpy()
        out = X.copy()
        out["past_labelled_purchases"] = count
        out["past_return_rate"] = np.where(count > 0, total / np.where(count > 0, count, 1), np.nan)
        return out

    def get_feature_names_out(self, input_features=None):
        names = list(self.feature_names_in_ if input_features is None else input_features)
        return np.asarray(names + PAST_LABEL_FEATURES, dtype=object)
