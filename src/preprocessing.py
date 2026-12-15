"""
From a cleaned table to a model-ready matrix, shared by both tasks:

  - `split_features_target`: (X, y, extras), with y None on data without labels;
  - `split_dev_test`: the locked temporal test set;
  - `build_preprocessor`: the fitted recipe -- imputation, missing indicators, rare-category
    grouping, encoding and scaling in one ColumnTransformer. It lives inside the model's
    Pipeline (src/pipeline.py), so it is fitted on the training rows of every fold only.
    - `build_selector`: the optional feature-selection step that follows the recipe inside the
    same Pipeline (`preprocessing.selection` in config.yaml; `none` adds no step)

Feature lists and choices come from config.yaml (`preprocessing` and `<task>.preprocessing`).
"""
import re
from functools import partial
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401 -- makes IterativeImputer importable
from sklearn.feature_selection import (
    SelectFromModel, SelectKBest, VarianceThreshold, mutual_info_classif, mutual_info_regression,
)
from sklearn.impute import IterativeImputer, KNNImputer, MissingIndicator, SimpleImputer
from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler, TargetEncoder,
)

from src.outliers import SkewLog1p, build_anomaly_step


def split_features_target(df: pd.DataFrame, data_config: dict, target: str):
    """
    Returns (X, y, extras).
      - y is None when the target column is absent (test.csv) -- nothing needs it.
      - extras keeps id / customer_id / purchase_date row-aligned with X: needed for the
        temporal split, grouping and the submission file. These columns also accompany X
        as history lookup context, but the explicit recipe excludes them from model inputs.
      - every target column is removed from X, so neither task can see the other's label.
    Missingness indicators are not added here: the `indicators` step of
    `build_preprocessor` creates them inside the pipeline.
    """
    y = df[target] if target in df.columns else None

    extras_cols = [c for c in data_config.get("extras_columns", []) if c in df.columns]
    extras = df[extras_cols].copy()

    # IDs/dates accompany X as lookup context. build_preprocessor's explicit feature
    # lists exclude them from the model matrix; the history step needs them per fold.
    always_drop = set(data_config.get("drop_columns", [])) | set(data_config["target_columns"])
    X = df[[c for c in df.columns if c not in always_drop]]
    return X, y, extras


def split_dev_test(X, y, extras, test_set_config: dict, date_column: str = None):
    """
    Sets the locked test set aside. Never used to fit, tune, compare or choose anything.

    strategy "temporal" (default): the latest `size` share of purchases becomes the test
    set, because test.csv itself lies strictly after train.csv in time -- a random split
    would let the model see the future of the very customers it is evaluated on.
    `gap_days` leaves out the development rows of the last days before the test period:
    their 90-day labels are measured inside it.
    strategy "stratified": a random stratified split (kept for comparison only).
    """
    strategy = test_set_config.get("strategy", "temporal")
    size = test_set_config["size"]

    if strategy == "temporal":
        dates = extras[date_column]
        cutoff = dates.quantile(1 - size)
        is_test = (dates > cutoff).to_numpy()
        is_dev = (dates <= cutoff - pd.Timedelta(days=test_set_config.get("gap_days", 0))).to_numpy()
        return X[is_dev], X[is_test], y[is_dev], y[is_test], extras[is_dev], extras[is_test]

    if strategy == "stratified":
        return train_test_split(
            X, y, extras, test_size=size, random_state=test_set_config["random_state"], stratify=y,
        )
    raise ValueError(f"Unknown test_set strategy: {strategy}. Options: ['temporal', 'stratified']")


def task_preprocessing_config(config: dict, task: str, history: pd.DataFrame = None) -> dict:
    """The shared `preprocessing` section, overridden by `<task>.preprocessing` (each task
    keeps the encoder/scaler pair, imputation and extra features its own comparisons
    chose). `extra_numeric_features` / `extra_categorical_features` are appended to the
    shared feature lists; `imputation` keys override the shared ones. Columns named in
    `exclude_features` (the shared list plus the task's own) are then removed from every
    feature list by `drop_features`: the analysis of notebook 06 decided they carry no
    signal. A name that is not in the task's lists is an error (a typo would silently
    keep the column).

    With customer history on, the recipe carries its source (`customer_history['source']`,
    a `HistorySource`): `history`, the prepared train.csv table, when given (as
    `prepare_task_data` does), otherwise train.csv is prepared once here. The history step
    of every pipeline built from the recipe only cuts that source at its training cutoff."""
    shared = config["preprocessing"]
    override = dict(config[task].get("preprocessing") or {})
    merged = {**shared, **override}
    merged["numeric_features"] = shared["numeric_features"] + override.pop("extra_numeric_features", [])
    merged["categorical_features"] = shared["categorical_features"] + override.pop("extra_categorical_features", [])
    merged["imputation"] = {**shared.get("imputation", {}), **override.get("imputation", {})}
    merged.pop("extra_numeric_features", None)
    merged.pop("extra_categorical_features", None)
    excluded = list(dict.fromkeys(list(shared.get("exclude_features", [])) + list(override.get("exclude_features", []))))
    merged.pop("exclude_features", None)
    if excluded:
        listed = set(merged["numeric_features"]) | set(merged["categorical_features"]) | set(merged.get("flag_features", []))
        unknown = sorted(set(excluded) - listed)
        if unknown:
            raise ValueError(f"exclude_features {unknown} are not in the feature lists of the {task} recipe")
        merged = drop_features(merged, excluded)
    past_labels = config[task].get("past_labels") or {}
    if past_labels.get("use", False):
        # made inside the pipeline by PastLabelFeatures; numeric, imputed like the others
        from src.history import PAST_LABEL_FEATURES
        merged["numeric_features"] = merged["numeric_features"] + PAST_LABEL_FEATURES
        merged["past_labels"] = {"key": config["data"]["group_column"], "date_column": config["data"]["date_column"],
                                 "horizon_days": past_labels.get("horizon_days", 90)}
    if config["diagnostics"].get("customer_history", {}).get("use", False):
        if config["test_set"].get("strategy", "temporal") != "temporal":
            raise ValueError("Fold-local history requires temporal splits; disable history for random-split diagnostics.")
        from src.history import HistorySource          # history imports cleaning; keep this module light
        merged["customer_history"] = {key: config[key] for key in
                                      ("data", "diagnostics", "customers", "schema", "dtypes") if key in config}
        merged["customer_history"]["source"] = (
            HistorySource.from_config(config) if history is None
            else HistorySource(history, config["data"].get("target_columns", [])))
    return merged


def drop_features(recipe: dict, names) -> dict:
    """
    A copy of `recipe` without the columns `names`. They leave the numeric, categorical and
    flag lists and the missingness-indicator sources. An imputation setting that reads a
    dropped column goes with it, because it can't use a column the recipe no longer has: a
    `row_bounds` expression (other limits on that side stay), a `fit_rows` rule, a `column_imputers` estimate --
    and every setting keyed on a dropped column, including categorical overrides. Names that are not in the recipe are
    ignored.
    """
    names = set(names)
    reads_dropped = lambda setting: bool(_referenced_names(setting) & names)
    imputation = recipe.get("imputation", {})
    row_bounds = {}
    for column, limits in imputation.get("row_bounds", {}).items():
        if column in names:
            continue
        kept_limits = {}
        for side, limit in limits.items():
            expressions = limit if isinstance(limit, list) else [limit]
            remaining = [e for e in expressions if not reads_dropped(e)]
            if remaining:
                kept_limits[side] = remaining if isinstance(limit, list) else remaining[0]
        row_bounds[column] = kept_limits
    kept = lambda setting: {column: spec for column, spec in imputation.get(setting, {}).items()
                            if column not in names and not reads_dropped(spec)}
    lists = ["numeric_features", "categorical_features", "flag_features", "mnar_indicator_sources"]
    return {**recipe, **{key: [c for c in recipe.get(key, []) if c not in names] for key in lists},
            "imputation": {**imputation, "row_bounds": {c: limits for c, limits in row_bounds.items() if limits},
                           "fit_rows": kept("fit_rows"), "column_imputers": kept("column_imputers"),
                           **({"categorical_overrides": {c: spec for c, spec in imputation["categorical_overrides"].items()
                                                        if c not in names}}
                              if "categorical_overrides" in imputation else {})}}


_SCALERS = {"none": "passthrough", "standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}


class CountEncoder(BaseEstimator, TransformerMixin):
    """
    Count encoding (`encoder: count`): each category becomes the number of TRAINING rows that
    have it, column by column. A category never seen in training -- or a missing value --
    becomes 0, which is exactly what "seen 0 times" means. Replaces
    `category_encoders.CountEncoder(handle_unknown=0, handle_missing=0)`, whose library is not
    on the allowed list (nb03 14). It sits in the categorical branch of the Pipeline (impute ->
    group rare -> encode), so it is refitted on each fold's training rows and validation or
    test rows never influence their own codes.
    """

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        if all(isinstance(c, str) for c in X.columns):
            self.feature_names_in_ = X.columns.to_numpy(dtype=object)
        self.n_features_in_ = X.shape[1]
        self.counts_ = [X.iloc[:, j].astype("object").value_counts(dropna=True) for j in range(X.shape[1])]
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"CountEncoder was fitted on {self.n_features_in_} columns, got {X.shape[1]}.")
        return np.column_stack([
            X.iloc[:, j].astype("object").map(self.counts_[j]).astype(float).fillna(0.0).to_numpy()
            for j in range(X.shape[1])
        ]) if X.shape[1] else np.empty((len(X), 0))

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_
        return np.asarray([f"x{j}" for j in range(self.n_features_in_)], dtype=object)


# Each entry takes a random_state (only the target encoders use it). sklearn's TargetEncoder
# cross-fits during fit -- a training row is encoded with category means from the OTHER
# internal folds, never its own label -- and with target_type="auto" it works for both the
# binary (classification) and the continuous (regression) target.
# Time check (notebook 11): the internal folds only change how TRAINING rows are encoded; a
# validation row is encoded from the training labels, never a validation label, so the
# shuffle is not a time leak. "target_blocked" (contiguous time blocks on the date-ordered
# development rows) was measured and is worse for both tasks: shuffled folds give training
# encodings like the ones seen at prediction time (from all training periods), blocked folds
# leave the row's own period out.
_ENCODERS = {
    "onehot": lambda seed: OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": lambda seed: OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    "count": lambda seed: CountEncoder(),
    "target": lambda seed: TargetEncoder(target_type="auto", cv=5, shuffle=True, random_state=seed),
    "target_blocked": lambda seed: TargetEncoder(target_type="auto", cv=5, shuffle=False),
}


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """
    Fitted step: learns, from the training rows only, which categories of each column have
    at least `min_count` rows; every other category -- rare in training, or never seen --
    becomes `label` at transform time. `min_count=0` disables it.
    """

    def __init__(self, min_count: int = 0, label: str = "rare"):
        self.min_count = min_count
        self.label = label

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.frequent_ = [set(X[c].value_counts()[lambda s: s >= self.min_count].index) for c in X.columns]
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        if self.min_count:
            for c, frequent in zip(X.columns, self.frequent_):
                X[c] = X[c].where(X[c].isin(frequent), self.label)
        return X.to_numpy(dtype=object)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def _referenced_names(expression: str) -> set:
    text = str(expression)
    names = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text))
    functions = set(re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", text))
    return names - functions


class _ColumnEstimate:
    """
    One column's own estimate, fitted on the training rows (`column_imputers` of
    RowBoundedImputer). `spec["strategy"]`:
      - "formula": `expression` evaluated on the row (e.g. 365-day purchase count x mean
        purchase value). Nothing is learned; a row whose inputs are missing stays NaN;
      - "iterative": an IterativeImputer restricted to the column and its related `columns`
        (standardised inside), so the estimate comes from the columns that explain it;
      - "group_median": the median of the column per band of `by` (`bins`), learned from the
        observed rows that meet `fit_rows`; a band without training rows uses their overall median.
    """

    def __init__(self, column, spec):
        self.column = column
        self.spec = spec

    def fit(self, X):
        strategy = self.spec["strategy"]
        if strategy == "iterative":
            self.columns_ = [self.column] + [c for c in self.spec["columns"] if c != self.column]
            self.scaler_ = StandardScaler().fit(X[self.columns_])
            self.model_ = IterativeImputer(
                max_iter=self.spec.get("max_iter", 10), random_state=self.spec.get("random_state", 0),
            ).fit(self.scaler_.transform(X[self.columns_]))
        elif strategy == "group_median":
            rows = X[self.column].notna()
            if self.spec.get("fit_rows"):
                rows &= X.eval(self.spec["fit_rows"]).astype(bool)
            bands = pd.cut(X[self.spec["by"]], self.spec["bins"], right=False)
            self.medians_ = X.loc[rows, self.column].groupby(bands[rows], observed=True).median()
            self.overall_ = float(X.loc[rows, self.column].median())
        elif strategy != "formula":
            raise ValueError(f"Unknown column imputer for {self.column}: {strategy}. "
                             "Options: formula, iterative, group_median")
        return self

    def estimate(self, X) -> pd.Series:
        strategy = self.spec["strategy"]
        if strategy == "formula":
            return X.eval(str(self.spec["expression"])).astype("float64")
        if strategy == "iterative":
            filled = self.scaler_.inverse_transform(self.model_.transform(self.scaler_.transform(X[self.columns_])))
            return pd.Series(filled[:, 0], index=X.index)
        bands = pd.cut(X[self.spec["by"]], self.spec["bins"], right=False)
        return bands.map(self.medians_).astype("float64").fillna(self.overall_)


class RowBoundedImputer(BaseEstimator, TransformerMixin):
    """
    Fitted step for the numeric columns, in three parts (observed values are never changed):

      1. `column_imputers` ({column: spec}, see `_ColumnEstimate`): a column with its own
         estimate from related columns of the same row (e.g. 365-day spend from the 365-day
         purchase count x the mean purchase value) fills its gaps first;
      2. `imputer` fills whatever is left. `fit_rows` ({column: condition}): that column's
         statistic is learned only from the training rows meeting the condition -- e.g.
         without first purchases, whose 0 is a structural "no history", not a value;
      3. `bounds` ({column: {"min": expression or list, "max": expression or list}}, evaluated on the imputed
         row with DataFrame.eval): an IMPUTED value is moved to its row's limit when it falls
         outside (e.g. 365-day spend between the 180-day spend and all prior spend). A limit
         that can't be computed for a row (NaN) is skipped; every available limit applies,
         so the largest minimum and smallest maximum win. Columns are bounded in config
         order: bound a historical maximum before a spend limit that depends on it.
         `max` wins if the limits cross.

    `scaler` (KNN / iterative / random-forest imputation): the base imputer works in scaled
    space, so large-valued columns don't dominate distances, then returns to the original units
    so the limits can be compared -- the pipeline's own scaler follows this step.

    `helper_features` (`imputation.categorical_helpers`): categorical columns the base imputer
    may also SEE, one-hot encoded (gaps as "Missing", categories under `helper_min_frequency`
    training rows grouped), appended after the numeric columns. They only inform the guesses:
    the step still outputs the numeric columns alone. A model-based imputer is only as good
    as the columns it can see.
    """

    def __init__(self, imputer, feature_names, bounds=None, scaler=None, column_imputers=None, fit_rows=None,
                 helper_features=None, helper_min_frequency=20):
        self.imputer = imputer
        self.feature_names = feature_names
        self.bounds = bounds
        self.scaler = scaler
        self.column_imputers = column_imputers
        self.fit_rows = fit_rows
        self.helper_features = helper_features
        self.helper_min_frequency = helper_min_frequency

    def _split(self, X):
        """(numeric frame in float64, helper frame as text with "Missing" for gaps)."""
        numeric, helpers = list(self.feature_names), list(self.helper_features or [])
        frame = pd.DataFrame(X)
        frame.columns = numeric + helpers
        helper_frame = frame[helpers].astype(object)
        return frame[numeric].astype("float64"), helper_frame.where(helper_frame.notna(), "Missing").astype(str)

    def _base_input(self, numeric, helpers):
        """What the base imputer sees: the numeric columns (scaled if requested) + encoded helpers."""
        values = numeric.to_numpy() if self.scaler_ is None else self.scaler_.transform(numeric)
        if self.helper_encoder_ is None:
            return values
        return np.hstack([values, self.helper_encoder_.transform(helpers)])

    def fit(self, X, y=None):
        X, helpers = self._split(X)
        self.estimates_ = [_ColumnEstimate(c, spec).fit(X) for c, spec in (self.column_imputers or {}).items()]
        base = X.copy()
        for column, condition in (self.fit_rows or {}).items():
            base.loc[~X.eval(condition).astype(bool), column] = np.nan  # not learned from these rows
        self.scaler_ = clone(self.scaler).fit(X) if self.scaler is not None else None
        self.helper_encoder_ = (OneHotEncoder(handle_unknown="infrequent_if_exist", sparse_output=False,
                                              min_frequency=self.helper_min_frequency).fit(helpers)
                                if self.helper_features else None)
        self.imputer_ = clone(self.imputer).fit(self._base_input(base, helpers))
        self.n_features_in_ = X.shape[1] + helpers.shape[1]
        return self

    def transform(self, X):
        X, helpers = self._split(X)
        missing = X.isna()
        partial = X.copy()
        for estimate in self.estimates_:
            partial[estimate.column] = partial[estimate.column].fillna(estimate.estimate(X))
        filled = self.imputer_.transform(self._base_input(partial, helpers))[:, :X.shape[1]]
        if self.scaler_ is not None:
            filled = self.scaler_.inverse_transform(filled)
        filled = pd.DataFrame(filled, columns=X.columns, index=X.index)
        out = partial.fillna(filled).where(missing, X)  # observed: exact
        for column, limits in (self.bounds or {}).items():
            for side in ("min", "max"):
                if side not in limits:
                    continue
                expressions = limits[side] if isinstance(limits[side], list) else [limits[side]]
                for expression in expressions:
                    limit = out.eval(str(expression))
                    beyond = out[column] < limit if side == "min" else out[column] > limit
                    beyond &= missing[column] & limit.notna()
                    out.loc[beyond, column] = limit[beyond]
        return out.to_numpy()

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names, dtype=object)


# Numeric fallback imputers, one per `imputation.numeric_strategy` (like _SCALERS and _ENCODERS).
# Each takes the `imputation` section and a seed. "iterative" is MICE with one completed dataset
# (each gap = the regression's best guess; `sample_posterior: true` draws around it instead, which
# is what `n_imputations` > 1 uses); "random_forest" is the missForest idea: the same loop with a
# random forest predicting each column from the others. All of them learn from the feature columns
# only, never from the target, so they run unchanged in cross-validation and on new records.
# keep_empty_features: a column with no usable training value (possible on a very small fold,
# e.g. the first inner fold of nested CV, once `fit_rows` removes the structural rows) is kept
# and filled with 0 instead of being silently dropped, which would break RowBoundedImputer's shape.
_NUMERIC_IMPUTERS = {
    "median": lambda cfg, seed: SimpleImputer(strategy="median", keep_empty_features=True),
    "mean": lambda cfg, seed: SimpleImputer(strategy="mean", keep_empty_features=True),
    "constant": lambda cfg, seed: SimpleImputer(strategy="constant", fill_value=cfg.get("numeric_fill_value", 0),
                                                keep_empty_features=True),
    "knn": lambda cfg, seed: KNNImputer(n_neighbors=cfg.get("n_neighbors", 5), weights=cfg.get("knn_weights", "uniform")),
    "iterative": lambda cfg, seed: IterativeImputer(max_iter=cfg.get("max_iter", 10), random_state=seed,
                                                    sample_posterior=cfg.get("sample_posterior", False)),
    "random_forest": lambda cfg, seed: IterativeImputer(
        estimator=RandomForestRegressor(n_estimators=cfg.get("n_estimators", 50), min_samples_leaf=5,
                                        random_state=seed, n_jobs=-1),
        max_iter=cfg.get("max_iter", 10), random_state=seed),
}
# imputers that model one column from the others: they work in scaled space and can use helpers
MODEL_BASED_IMPUTERS = ("knn", "iterative", "random_forest")


def _numeric_imputer(imputation: dict):
    strategy = imputation.get("numeric_strategy", "median")
    if strategy not in _NUMERIC_IMPUTERS:
        raise ValueError(f"Unknown numeric_strategy: {strategy}. Options: {list(_NUMERIC_IMPUTERS)}")
    return _NUMERIC_IMPUTERS[strategy](imputation, imputation.get("random_state", 0))


def check_feature_lists(preprocessing_config: dict, available_columns=None) -> None:
    """
    Raises ValueError when the feature lists of a preprocessing config are inconsistent:
      - a feature listed twice, or in more than one group (numeric / categorical / flags);
      - a missingness-indicator source that is not itself a numeric or categorical feature;
      - (when `available_columns` is given) a listed feature that doesn't exist in the data.
    """
    groups = {
        "numeric_features": list(preprocessing_config["numeric_features"]),
        "categorical_features": list(preprocessing_config["categorical_features"]),
        "flag_features": list(preprocessing_config.get("flag_features", [])),
    }
    problems = []
    context = set(preprocessing_config.get("customer_history", {}).get("data", {}).get("extras_columns", []))
    model_context = sorted(context & set().union(*groups.values()))
    if model_context:
        problems.append(f"history context columns {model_context} must not be model features")
    for name, features in groups.items():
        repeated = sorted({f for f in features if features.count(f) > 1})
        if repeated:
            problems.append(f"{name} lists {repeated} more than once")
    names = list(groups)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            overlap = sorted(set(groups[first]) & set(groups[second]))
            if overlap:
                problems.append(f"{overlap} are in both {first} and {second}")
    indicator_sources = preprocessing_config.get("mnar_indicator_sources", [])
    unknown_overrides = sorted(set(preprocessing_config.get("imputation", {}).get("categorical_overrides", {}))
                               - set(groups["categorical_features"]))
    if unknown_overrides:
        problems.append(f"categorical_overrides {unknown_overrides} are not categorical features")
    orphan = sorted(set(indicator_sources) - set(groups["numeric_features"]) - set(groups["categorical_features"]))
    if orphan:
        problems.append(f"mnar_indicator_sources {orphan} are not numeric or categorical features")
    imputation = preprocessing_config.get("imputation", {})
    for setting in ("row_bounds", "column_imputers", "fit_rows"):
        for column, spec in imputation.get(setting, {}).items():
            if setting == "row_bounds":
                expressions = [e for limit in spec.values()
                               for e in (limit if isinstance(limit, list) else [limit])]
            elif setting == "fit_rows":
                expressions = [spec]
            else:
                expressions = [spec.get("expression", ""), spec.get("by", ""), spec.get("fit_rows", ""), *spec.get("columns", [])]
            names = {column}.union(*(_referenced_names(e) for e in expressions))
            outside = sorted(names - set(groups["numeric_features"]))
            if outside:
                problems.append(f"{setting} of {column} use {outside}, which are not numeric features")
    if available_columns is not None:
        absent = sorted(set().union(*groups.values()) - set(available_columns))
        if absent:
            problems.append(f"features not found in the data: {absent}")
    if problems:
        raise ValueError("Invalid preprocessing feature lists: " + "; ".join(problems))


def build_categorical_imputer(imputation: dict, categorical_features):
    """Optional per-column overrides keep purchase-category experiments separate from
    customer-profile imputation. Output order and names stay the same as the input."""
    default_strategy = imputation.get("categorical_strategy", "most_frequent")
    default_fill = imputation.get("categorical_fill_value", "Missing")
    overrides = imputation.get("categorical_overrides", {})

    def imputer(spec):
        strategy = spec.get("strategy", default_strategy)
        if strategy not in ("most_frequent", "constant"):
            raise ValueError("Categorical imputation supports most_frequent or constant.")
        return SimpleImputer(strategy=strategy, keep_empty_features=True,
                             fill_value=spec.get("fill_value", default_fill) if strategy == "constant" else None)

    if not overrides:
        return imputer({})
    return ColumnTransformer([
        (f"column_{i}", imputer(overrides.get(column, {})), [column])
        for i, column in enumerate(categorical_features)
    ], verbose_feature_names_out=False)


NUMERIC_TRANSFORMS = ("none", "log1p")


def build_numeric_transform(numeric_transform, numeric_features):
    """The numeric step between imputation and scaling (`preprocessing.numeric_transform`):
    "none" / None -> passthrough; "log1p" -> `SkewLog1p`, which picks, on the training rows
    only, the non-negative columns with skewness above 2 (heavy-tailed amounts, counts and gaps) and
    logs them, so their extreme values no longer set the scale. An estimator is cloned as is."""
    if numeric_transform is None or numeric_transform == "none":
        return "passthrough"
    if numeric_transform == "log1p":
        return SkewLog1p(list(numeric_features))
    if isinstance(numeric_transform, str):
        raise ValueError(f"Unknown numeric_transform: {numeric_transform}. Options: {list(NUMERIC_TRANSFORMS)}")
    return clone(numeric_transform)


def build_preprocessor(preprocessing_config: dict) -> ColumnTransformer:
    """
    Factory: the leak-safe ColumnTransformer described by config.yaml's `preprocessing`
    section. Nothing is fitted here -- it is fitted later, inside the model's Pipeline, on
    training rows only. Every encoder tolerates categories never seen in training.

    Numeric: `RowBoundedImputer` (impute with `_NUMERIC_IMPUTERS[numeric_strategy]` --
    "median" / "mean" / "constant" directly, "knn" / "iterative" / "random_forest" in scaled
    space so distances / regressions are not dominated by the large-valued columns, optionally
    also seeing the categorical columns (`categorical_helpers`) -- then keep imputed values
    within their row's limits, `imputation.row_bounds`), optional numeric transform, then
    scale, then the optional anomaly score (`preprocessing.anomaly`: one more column,
    `anomaly_score`). All formulas/bounds run in original units. Categorical: impute, group
    rare categories, encode.
    Indicators: `MissingIndicator` on the raw (not yet imputed) MNAR/MAR columns.
    """
    check_feature_lists(preprocessing_config)
    numeric_features = preprocessing_config["numeric_features"]
    categorical_features = preprocessing_config["categorical_features"]
    mnar_indicator_sources = preprocessing_config.get("mnar_indicator_sources", [])
    flag_features = preprocessing_config.get("flag_features", [])
    imputation = preprocessing_config.get("imputation", {})

    scaler_factory = _SCALERS[preprocessing_config["scaler"]]
    scaler = scaler_factory() if callable(scaler_factory) else scaler_factory
    encoder = _ENCODERS[preprocessing_config["encoder"]](preprocessing_config.get("random_state"))

    model_based = imputation.get("numeric_strategy", "median") in MODEL_BASED_IMPUTERS
    scale_before_imputing = model_based and scaler != "passthrough"
    # the categorical columns are extra inputs of a model-based numeric imputer (it still outputs
    # the numeric columns only); a median has no use for them
    helpers = list(categorical_features) if model_based and imputation.get("categorical_helpers", False) else []
    numeric_steps = [
        ("impute", RowBoundedImputer(
            _numeric_imputer(imputation), list(numeric_features), imputation.get("row_bounds", {}),
            scaler=clone(scaler) if scale_before_imputing else None,
            column_imputers=imputation.get("column_imputers", {}), fit_rows=imputation.get("fit_rows", {}),
            helper_features=helpers, helper_min_frequency=imputation.get("helper_min_frequency", 20),
        )),
        # Formulas/bounds above must see euros, days and counts in their original units.
        ("outlier_transform", build_numeric_transform(preprocessing_config.get("numeric_transform"), numeric_features)),
        ("scale", scaler),
    ]
    # optional anomaly score (`preprocessing.anomaly`, notebook 04 section 11): one more column,
    # learned from the scaled numeric block of the training rows; `method: none` adds no step
    anomaly = build_anomaly_step(preprocessing_config.get("anomaly"), preprocessing_config.get("random_state"))
    if anomaly is not None:
        numeric_steps.append(("anomaly", anomaly))
    numeric_pipeline = Pipeline(numeric_steps)

    categorical_pipeline = Pipeline([
        ("impute", build_categorical_imputer(imputation, categorical_features)),
        ("group_rare", RareCategoryGrouper(min_count=preprocessing_config.get("rare_category_min_count", 0))),
        ("encode", encoder),
    ])

    # every transformer sees the ORIGINAL columns, so the indicators see the gaps before
    # the numeric/categorical imputers fill them
    return ColumnTransformer([
        ("numeric", numeric_pipeline, list(numeric_features) + helpers),
        ("categorical", categorical_pipeline, categorical_features),
        ("indicators", MissingIndicator(features="all"), mnar_indicator_sources),
        ("flags", "passthrough", flag_features),
    ])

SELECTION_METHODS = ("none", "variance", "l1", "forest", "kbest")


def build_selector(selection_config: dict, classification: bool, random_state: int = None):
    """
    Factory for the feature-selection step (`preprocessing.selection`), or None when
    the method is "none". It works on the columns the recipe produces (after encoding and
    scaling) and is meant to sit between the recipe and the model in ONE Pipeline, so what it
    learns (variances, coefficients, importances, scores) comes from the training rows of
    each fold only.

    `classification` picks the estimator behind the selector (the task decides: L1 logistic
    regression vs Lasso, forest classifier vs regressor, mutual information for a class vs for
    a number). Nothing is fitted here. Raises ValueError on an unknown method.
    """
    config = dict(selection_config or {})
    method = config.get("method", "none")
    seed = config.get("random_state", random_state)
    if method not in SELECTION_METHODS:
        raise ValueError(f"Unknown selection method: {method}. Options: {list(SELECTION_METHODS)}")

    if method == "none":
        return None
    if method == "variance":
        return VarianceThreshold(threshold=config.get("threshold", 0.0))
    if method == "l1":
        if classification:
            estimator = LogisticRegression(penalty="l1", solver="liblinear", C=config.get("C", 0.1),
                                           max_iter=2000, random_state=seed)
        else:
            estimator = Lasso(alpha=config.get("alpha", 10.0), max_iter=20000)
        return SelectFromModel(estimator, threshold=config.get("threshold", 1e-5))
    if method == "forest":
        forest = RandomForestClassifier if classification else RandomForestRegressor
        estimator = forest(n_estimators=config.get("n_estimators", 200),
                           min_samples_leaf=config.get("min_samples_leaf", 5), n_jobs=-1, random_state=seed)
        return SelectFromModel(estimator, threshold=config.get("threshold", "mean"))
    score = mutual_info_classif if classification else mutual_info_regression
    return SelectKBest(partial(score, random_state=seed), k=config.get("k", 20))
