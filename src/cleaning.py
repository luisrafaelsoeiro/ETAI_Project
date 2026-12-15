"""
Cleaning rules shared by both tasks -- the diagnosis of preprocessing.ipynb turned into code:

  - stateless rules (`clean_dataset`, `add_customer_features`, both run by `prepare_table`):
    impossible values -> NaN, consistency rules, exact recovery from identities, structural
    fill, flags, date parts, ratios, redundant columns, the customer-table join. They learn
    nothing from the data and keep every row, so they run on train.csv AND test.csv.
  - history rule (`fill_from_customer_history`, run after `prepare_table`): gaps filled from
    the same customer's earlier purchases in an explicit training source, then the ratios
    that read a filled column are recomputed. Prediction rows never supply history to one
    another. Nothing is fitted here, and every row is kept.
  - training-data decision (`drop_training_rows`): removes almost-empty rows, rows without a
    valid date or label, and duplicates from the labelled training file only, before the
    dev/test split, judged on the raw rows.

All rules come from config.yaml (`diagnostics`, `customers`, `schema`, `dtypes`).
Row expressions use the pandas Python engine explicitly to avoid platform-dependent
NumExpr evaluation of mixed datetime/numeric expressions.
"""
import re

import numpy as np
import pandas as pd

from src.customers import prepare_customers
from src.data import load_data, standardize_columns, standardize_dtypes, validate_schema


def flag_invalid_values(df: pd.DataFrame, diagnostics_config: dict) -> pd.DataFrame:
    """
    Converts impossible values to NaN **in place**: negative amounts/counts/intervals, and
    the `1,000,000,000` placeholder found in two historical-spend columns. Returns a report
    of how many values were converted per column.
    """
    report = []
    for col in diagnostics_config.get("non_negative_columns", []):
        if col in df.columns:
            mask = df[col].lt(0)
            report.append({"step": "negative -> NaN", "column": col, "values": int(mask.sum())})
            df.loc[mask, col] = np.nan

    placeholders = diagnostics_config.get("placeholder_values", [])
    for col in diagnostics_config.get("placeholder_columns", []):
        if col in df.columns:
            mask = df[col].isin(placeholders)
            report.append({"step": "placeholder -> NaN", "column": col, "values": int(mask.sum())})
            df.loc[mask, col] = np.nan
    return pd.DataFrame(report)


def _referenced_columns(expression: str, columns) -> list:
    return [c for c in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", expression) if c in columns]


def apply_consistency_rules(df: pd.DataFrame, rules: list) -> pd.DataFrame:
    """
    Checks logical rules between columns of the same row (e.g. 30-day spend <= 90-day
    spend). A rule is only checked on rows where every column it uses is observed. When a
    rule names a column to `invalidate`, that column is set to NaN **in place** on the
    violating rows -- the value is impossible, so it is treated as missing (and may then be
    recovered by `apply_recompute_rules`). Rules without `invalidate` are report-only.
    Returns one report row per rule.
    """
    report = []
    for rule in rules:
        expression = rule["rule"]
        used = _referenced_columns(expression + " " + rule.get("when", ""), df.columns)
        checked = df[used].notna().all(axis=1)
        if "when" in rule:
            checked &= df.eval(rule["when"], engine="python").fillna(False).astype(bool)
        # Evaluate only the rows to which the rule applies: e.g. sqrt(n - 1)
        # is defined for a purchase history only when n >= 2.
        violations = pd.Series(False, index=df.index)
        violations.loc[checked] = ~df.loc[checked].eval(expression, engine="python").fillna(False).astype(bool)
        column = rule.get("invalidate")
        if column:
            df.loc[violations, column] = np.nan
        report.append({"step": f"inconsistent -> NaN ({column})" if column else "consistency check (report only)",
                       "column": column or "", "rule": expression,
                       "rows_checked": int(checked.sum()), "values": int(violations.sum())})
    return pd.DataFrame(report)


def apply_recompute_rules(df: pd.DataFrame, rules: list) -> pd.DataFrame:
    """
    Fills NaN **in place** with values that follow from an exact identity between columns
    (e.g. prior mean purchase value = prior total spend / prior purchase count). Each rule
    only reads the same row, so nothing is learned from other rows. Returns a report.
    """
    report = []
    for rule in rules:
        col = rule["column"]
        condition = df.eval(rule["when"], engine="python") if "when" in rule else pd.Series(True, index=df.index)
        values = df.eval(rule["expression"], engine="python")
        mask = df[col].isna() & condition.fillna(False).astype(bool) & values.notna()
        report.append({"step": "recomputed from identity", "column": col, "values": int(mask.sum())})
        df.loc[mask, col] = values[mask]
    return pd.DataFrame(report)


def apply_structural_fill(df: pd.DataFrame, rules: list) -> pd.DataFrame:
    """
    Fills **in place** the values that are missing because they cannot exist ("not
    applicable"): a first purchase has no previous purchase, a standard deviation needs at
    least two values, and so on. This is a rule from the column definitions, not a fitted
    statistic. Returns a report.
    """
    report = []
    for rule in rules:
        condition = df.eval(rule["when"], engine="python").fillna(False).astype(bool)
        for col in rule["columns"]:
            mask = df[col].isna() & condition
            report.append({"step": f"structural fill ({rule['when']})", "column": col, "values": int(mask.sum())})
            df.loc[mask, col] = rule["value"]
    return pd.DataFrame(report)


def add_flags(df: pd.DataFrame, flags: dict) -> pd.DataFrame:
    """Adds 0/1 columns defined by a boolean expression, e.g. is_first_purchase."""
    out = df.copy()
    for name, expression in flags.items():
        out[name] = out.eval(expression, engine="python").fillna(False).astype(int)
    return out


_DATE_PARTS = {
    "month": lambda d: d.dt.month,
    "quarter": lambda d: d.dt.quarter,
    "weekday": lambda d: d.dt.weekday,
    # month on a circle: December (12) and January (1) are neighbours, not 11 apart
    "month_sin": lambda d: np.sin(2 * np.pi * (d.dt.month - 1) / 12),
    "month_cos": lambda d: np.cos(2 * np.pi * (d.dt.month - 1) / 12),
    # the last 7 days of the month (paydays, month-end ordering); NaN date -> NaN
    "month_end": lambda d: (d.dt.days_in_month - d.dt.day < 7).astype("float64").where(d.notna()),
    # December: the holiday season
    "holiday_season": lambda d: (d.dt.month == 12).astype("float64").where(d.notna()),
}


def add_date_features(df: pd.DataFrame, date_column: str, parts: list) -> pd.DataFrame:
    """`purchase_month`, `purchase_weekday`, ... -- the date itself, so known at the moment of
    the purchase (nb13 §7 calendar ideas)."""
    out = df.copy()
    for part in parts:
        out[f"purchase_{part}"] = _DATE_PARTS[part](out[date_column])
    return out


def add_derived_features(df: pd.DataFrame, features: dict) -> pd.DataFrame:
    """New columns from expressions on the same row (margin, discount rate, ...).
    A spec may be an expression string or {expression, when}; the optional condition
    defines valid rows (false/missing -> NaN). Divisions by zero become NaN, never +/-inf.
    No statistics or target-dependent quantities are fitted here."""
    out = df.copy()
    for name, spec in features.items():
        if isinstance(spec, str):
            values = out.eval(spec, engine="python")
        else:
            # Python engine handles boolean arithmetic and nullable pandas dtypes.
            values = out.eval(spec["expression"], engine="python").astype(float)
            if "when" in spec:
                valid = out.eval(spec["when"], engine="python").fillna(False).astype(bool)
                values = values.where(valid)
        out[name] = values.replace([np.inf, -np.inf], np.nan)
    return out


def add_customer_features(df: pd.DataFrame, clientes: pd.DataFrame, customers_config: dict, report: list = None) -> pd.DataFrame:
    """
    Prepares the customer table (`src/customers.py` -> `prepare_customers`) and left-joins it to
    the purchases on the customer id. Stateless and row-preserving (same rows, same order): a
    customer missing from clientes simply gets NaN, which the fitted imputers handle.
    `derived_features` are computed after the join, at the moment of each purchase (e.g. years
    as a customer), then checked with `consistency_rules` (e.g. no purchase before the customer
    existed). Appends the customer report rows to `report` when a list is given.
    """
    if not customers_config.get("use", False):
        return df
    key = customers_config["key"]
    customers, customer_report = prepare_customers(clientes, customers_config)
    out = df.join(customers.set_index(key), on=key)
    unknown = out[key].notna() & ~out[key].isin(customers[key])
    out = add_derived_features(out, customers_config.get("derived_features", {}))
    join_report = apply_consistency_rules(out, customers_config.get("consistency_rules", []))
    out = out.drop(columns=[c for c in customers_config.get("drop_after_derive", []) if c in out.columns])
    if len(out) != len(df) or not out.index.equals(df.index):
        raise AssertionError("add_customer_features must keep every row, in the same order.")
    if report is not None:
        report.extend(customer_report.to_dict("records"))
        report.append({"step": "customers: purchases whose customer is not in clientes.csv", "column": key,
                       "values": int(unknown.sum()), "rule": ""})
        report.extend({**r, "step": f"customers: {r['step']}"} for r in join_report.to_dict("records"))
    return out


# names inside a derived-feature expression that are not columns
_EXPRESSION_WORDS = {"abs", "sqrt", "log", "log1p", "exp", "and", "or", "not", "True", "False", "dt", "year"}


def fill_from_customer_history(df: pd.DataFrame, history: pd.DataFrame, diagnostics_config: dict,
                               id_column: str = "id"):
    """
    Fills gaps from the SAME customer's EARLIER purchases (`diagnostics.customer_history`):
      - `last_observed_columns`: the customer's last observed value before this purchase
        (a carry-forward estimate, not an exact recovery for changing categories);
      - `previous_purchase_gap`: the date difference to the customer's previous purchase, when
        that purchase is in the data and is the immediately previous one (its prior purchase
        count is exactly one lower);
    then `recompute_rules` run again, so values that follow from a filled one (the mean gap
    between purchases) are recovered too, and the `derived_features` that read a changed
    column (overdue_ratio, gap_variability, ...) are recomputed on the filled row.

    `history` is the explicit, authorised source, prepared by `prepare_table` and not yet
    filled: train.csv only for Kaggle/new predictions. `df` is never added to that source.
    Training rows can themselves be passed as history when preparing train.csv. Every lookup
    requires the same customer and a strictly earlier date (not the same day); no target is
    read. Rows without a customer/date are neither filled nor used. With history=None there
    is no cross-row fill. Keeps every row and its order, independently of the prediction batch.
    Returns (df, report).
    """
    rules = diagnostics_config.get("customer_history", {})
    out = df.copy()
    if not rules.get("use", False):
        return out, pd.DataFrame(columns=["step", "column", "values", "rule"])
    key, date, order = rules["key"], rules["date_column"], rules["order_column"]
    columns = [c for c in rules.get("last_observed_columns", []) if c in out.columns]
    gap_column = rules.get("previous_purchase_gap")
    needed = [id_column, key, date, order] + columns + ([gap_column] if gap_column else [])

    pool = out[needed].iloc[:0] if history is None else history[needed]
    pool = (pool.drop_duplicates(subset=id_column, keep="last").dropna(subset=[key, date])
            .sort_values([date, key, order], kind="mergesort"))
    queries = out[[key, date]].copy()
    queries["_row_position"] = np.arange(len(out))
    queries = queries.dropna(subset=[key, date]).sort_values(date, kind="mergesort")

    def earlier(rows):
        """One independent backward lookup per query; query rows never supply values."""
        if rows.empty or queries.empty:
            matched = rows.iloc[:0].reindex(range(len(out)))
        else:
            matched = pd.merge_asof(queries, rows, on=date, by=key, direction="backward",
                                    allow_exact_matches=False)
            matched = matched.set_index("_row_position").reindex(range(len(out)))
        return matched.set_axis(out.index)

    report = []

    for column in columns:
        # Each column may have a different last non-missing value in training history.
        fill = earlier(pool.loc[pool[column].notna(), [key, date, column]])[column]
        mask = out[column].isna() & fill.notna()
        was_category = isinstance(out[column].dtype, pd.CategoricalDtype)
        values = out[column].astype(object)
        values[mask] = fill[mask]
        out[column] = values.astype("category") if was_category else values
        report.append({"step": "filled from the customer's last earlier purchase", "column": column,
                       "values": int(mask.sum()), "rule": "last observed value, past purchases only"})

    if gap_column:
        previous = earlier(pool[[key, date, order]].assign(_previous_date=pool[date]))
        consecutive = (out[order] - previous[order]) == 1
        fill = (out[date] - previous["_previous_date"]).dt.days.where(consecutive)
        mask = out[gap_column].isna() & fill.notna()
        out.loc[mask, gap_column] = fill[mask]
        report.append({"step": "filled from the customer's previous purchase date", "column": gap_column,
                       "values": int(mask.sum()), "rule": "purchase_date - previous purchase_date (count one lower)"})

    names = lambda rule: re.findall(r"[A-Za-z_][A-Za-z0-9_]*", " ".join([rule["column"], rule["expression"], rule.get("when", "")]))
    usable = [r for r in diagnostics_config.get("recompute_rules", []) if set(names(r)) <= set(out.columns)]
    recomputed = apply_recompute_rules(out, usable)
    report = pd.concat([pd.DataFrame(report), recomputed.assign(step="recomputed after the history fill")],
                       ignore_index=True)

    # Ratios were computed by clean_dataset before this fill: recompute those that read a
    # column the fill just changed (e.g. overdue_ratio, gap_variability), on the same row.
    changed = set(report.loc[report["values"] > 0, "column"])
    stale = {}
    for name, spec in diagnostics_config.get("derived_features", {}).items():
        expression = spec if isinstance(spec, str) else " ".join([spec["expression"], spec.get("when", "")])
        used = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", expression))
        if name in out.columns and used & changed and not used - _EXPRESSION_WORDS - set(out.columns):
            stale[name] = spec
    if stale:
        before = out[list(stale)].copy()
        out = add_derived_features(out, stale)
        derived = [{"step": "derived feature recomputed after the history fill", "column": name,
                    "values": int((~(out[name].eq(before[name]) | (out[name].isna() & before[name].isna()))).sum()),
                    "rule": stale[name] if isinstance(stale[name], str) else stale[name]["expression"]}
                   for name in stale]
        report = pd.concat([report, pd.DataFrame(derived)], ignore_index=True)
    if len(out) != len(df) or not out.index.equals(df.index):
        raise AssertionError("fill_from_customer_history must keep every row, in the same order.")
    return out, report[report["values"] > 0].reset_index(drop=True)


def gap_bounds(df: pd.DataFrame, rules: dict) -> tuple:
    """
    Limits on the days since the previous purchase that a row's own columns imply
    (`diagnostics.gap_bounds`), for purchases with at least two earlier purchases. With n earlier
    purchases on distinct days, T days of tenure and c_w earlier purchases in the last w days:
      - lower = 1; a window with no purchase means the last one is older: lower >= w + 1;
      - upper = T - n + 1 (the n purchases fit into T days); a window with c_w > 0 purchases
        holds the last one at most w - c_w + 1 days back: upper <= w - c_w + 1.
    A purchase exactly w days back counts in the w-day window. Returns (lower, upper) as float
    arrays; NaN where an input is missing or n < 2.
    """
    days, tenure, count = rules["last_gap"], rules["tenure"], rules["count"]
    n = df[count].to_numpy(float)
    lower = np.ones(len(df))
    upper = df[tenure].to_numpy(float) - n + 1
    unknown = np.isnan(n) | np.isnan(upper) | (n < 2)
    for window, column in rules["windows"].items():
        c = df[column].to_numpy(float)
        unknown |= np.isnan(c)
        lower = np.where(c == 0, np.maximum(lower, int(window) + 1), lower)
        upper = np.where(c > 0, np.minimum(upper, int(window) - c + 1), upper)
    lower[unknown] = np.nan
    upper[unknown] = np.nan
    return lower, upper


def fill_gaps_from_bounds(df: pd.DataFrame, rules: dict) -> tuple:
    """
    `diagnostics.gap_bounds`: when the days since the previous purchase AND the mean gap between
    earlier purchases are both still missing (after the exact recoveries and the customer's
    allowed history) and the row has >= 2 earlier purchases, the days are set to the middle of
    the limits of `gap_bounds()`, floor((lower + upper) / 2), and the mean gap follows from the
    identity mean = (tenure - days) / (n - 1). Rows whose limits are missing or inconsistent
    (lower > upper) stay missing, for the fitted imputer. Observed values and first purchases
    are never changed. Stateless: each row uses only its own columns, so the fill does not
    depend on the batch, the fold or any later purchase. Returns (df, number of rows filled).
    """
    days, mean, tenure, count = rules["last_gap"], rules["mean_gap"], rules["tenure"], rules["count"]
    needed = [days, mean, tenure, count, *rules["windows"].values()]
    if not set(needed) <= set(df.columns):
        return df, 0
    out = df.copy()
    lower, upper = gap_bounds(out, rules)
    both_missing = (out[days].isna() & out[mean].isna()).to_numpy()
    fill = both_missing & ~np.isnan(lower) & (lower <= upper)
    if not fill.any():
        return out, 0
    estimate = np.floor((lower[fill] + upper[fill]) / 2)
    n = out[count].to_numpy(float)[fill]
    out.loc[fill, days] = estimate
    out.loc[fill, mean] = (out[tenure].to_numpy(float)[fill] - estimate) / (n - 1)
    return out, int(fill.sum())


def clean_dataset(df: pd.DataFrame, diagnostics_config: dict):
    """
    Applies the diagnosis as stateless rules. Row-preserving -- same rows, same order --
    and target-agnostic, so it runs unchanged on train.csv and on test.csv.

    Expects the output of `validate_schema` (called by `prepare_table`): standardised column
    names and a parsed date column. Neither is redone here.

    Returns (clean_df, report) where report counts every value each step changed.
    """
    out = df.copy()
    date_column = diagnostics_config.get("date_column")

    reports = [
        flag_invalid_values(out, diagnostics_config),
        apply_consistency_rules(out, diagnostics_config.get("consistency_rules", [])),
        apply_recompute_rules(out, diagnostics_config.get("recompute_rules", [])),
        apply_structural_fill(out, diagnostics_config.get("structural_fill", [])),
    ]
    out = add_flags(out, diagnostics_config.get("flags", {}))
    if date_column and date_column in out.columns:
        out = add_date_features(out, date_column, diagnostics_config.get("date_features", []))
    out = add_derived_features(out, diagnostics_config.get("derived_features", {}))

    columns_to_drop = [c for c in diagnostics_config.get("redundant_columns", []) if c in out.columns]
    out = out.drop(columns=columns_to_drop)

    if len(out) != len(df):
        raise AssertionError("clean_dataset must keep every row.")
    report = pd.concat(reports, ignore_index=True)
    return out, report[report["values"] > 0].reset_index(drop=True)


def prepare_table(df: pd.DataFrame, config: dict, clientes: pd.DataFrame = None):
    """Every stateless step, in the order main.py and the notebook use for train.csv and
    test.csv: standardise names -> validate_schema -> clean_dataset -> customer-table join ->
    compact dtypes. Returns (df, report): every value the validation and cleaning changed."""
    diagnostics = config["diagnostics"]
    out = standardize_columns(df, diagnostics.get("column_renames", {}))
    out, schema_report = validate_schema(out, config.get("schema", {}), diagnostics.get("non_negative_columns", []))
    out, report = clean_dataset(out, diagnostics)
    report = pd.concat([schema_report[schema_report["values"] > 0], report], ignore_index=True)
    customers_config = config.get("customers", {})
    if customers_config.get("use", False):
        if clientes is None:
            clientes = load_data(config["data"]["clientes_path"], diagnostics.get("placeholder_tokens"))
        customer_rows = []
        out = add_customer_features(out, clientes, customers_config, customer_rows)
        report = pd.concat([report, pd.DataFrame(customer_rows)], ignore_index=True)
    out = standardize_dtypes(out, config.get("dtypes", {}))
    return out, report


def generated_columns(diagnostics_config: dict, customers_config: dict = None) -> set:
    """Columns the pipeline creates itself (flags, date parts, derived ratios, joined
    customer fields) -- i.e. every column that did not come from the raw purchase file."""
    columns = set(diagnostics_config.get("flags", {})) | set(diagnostics_config.get("derived_features", {}))
    columns |= {f"purchase_{part}" for part in diagnostics_config.get("date_features", [])}
    if customers_config and customers_config.get("use", False):
        columns |= set(customers_config["columns"]) | set(customers_config.get("derived_features", {}))
    return columns


def drop_training_rows(df: pd.DataFrame, diagnostics_config: dict, id_column: str = None, customers_config: dict = None,
                       raw: pd.DataFrame = None, schema_config: dict = None):
    """
    TRAINING DATA ONLY, before the dev/test split. Removes, in this order:
      - almost-empty rows: every column of the purchase file except the preserved ones
        (ids, target) is missing, so imputing them would invent a whole purchase;
      - rows without a valid purchase date (missing, unparseable or outside the schema
        range, e.g. in the future): they can't be placed in a temporal fold or a history;
      - rows with an invalid label (`invalid_label_columns`, e.g. repeat_purchase_90d not
        0/1): present in the file but rejected by `validate_schema`. Labels are never imputed;
      - exact duplicate rows (ignoring the id) and repeated ids, keeping the first.

    Every rule is judged on `raw` when it is given: the same training file with standardised
    names only, before any cleaning, so cleaning can't create or hide a duplicate. Its rows
    are matched to `df` by index (`prepare_table` keeps it). Without `raw`, the rules read
    `df` itself (an invalid label is then already NaN and is not detected here).
    `schema_config` gives the date range and the label checks (config.yaml -> `schema`).

    Never call this on data we predict for: every Kaggle id needs a prediction.
    Returns (df, report).
    """
    source = df if raw is None else raw.loc[df.index]
    # `df` is already validated (and has lost the redundant columns the schema requires)
    validated = validate_schema(source, schema_config)[0] if raw is not None and schema_config else source

    preserved = set(diagnostics_config.get("almost_empty_preserved_columns", []))
    ignored = preserved | generated_columns(diagnostics_config, customers_config)
    checked = [c for c in source.columns if c not in ignored]
    almost_empty = source[checked].isna().all(axis=1)
    keep = ~almost_empty

    date_column = diagnostics_config.get("date_column")
    if date_column and date_column in validated.columns:
        no_date = keep & pd.to_datetime(validated[date_column], errors="coerce").isna()
    else:
        no_date = pd.Series(False, index=source.index)
    keep &= ~no_date

    label_columns = [c for c in diagnostics_config.get("invalid_label_columns", []) if c in source.columns]
    invalid_label = keep & (source[label_columns].notna() & validated[label_columns].isna()).any(axis=1)
    keep &= ~invalid_label

    non_id_columns = [c for c in source.columns if c != id_column]
    exact_duplicates = keep & source.loc[keep].duplicated(subset=non_id_columns, keep="first").reindex(source.index, fill_value=False)
    keep &= ~exact_duplicates

    if id_column in source.columns:
        repeated_ids = keep & source.loc[keep].duplicated(subset=id_column, keep="first").reindex(source.index, fill_value=False)
    else:
        repeated_ids = pd.Series(False, index=source.index)
    keep &= ~repeated_ids

    report = pd.DataFrame([
        {"rule": "almost-empty rows", "rows_removed": int(almost_empty.sum())},
        {"rule": "no valid purchase date", "rows_removed": int(no_date.sum())},
        {"rule": "invalid label", "rows_removed": int(invalid_label.sum())},
        {"rule": "exact duplicates (ignoring id)", "rows_removed": int(exact_duplicates.sum())},
        {"rule": "repeated ids", "rows_removed": int(repeated_ids.sum())},
    ])
    return df.loc[keep.to_numpy()].copy(), report
