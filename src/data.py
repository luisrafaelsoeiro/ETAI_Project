"""
Loading and validating raw tables, shared by both tasks: reading a CSV with placeholder
tokens turned into NaN, the placeholder report, English snake_case column names, schema
validation (required columns, expected types, valid ranges, allowed categories), the
customer_id checks and the compact storage dtypes.

Everything here is stateless and row-preserving: it learns nothing from the data, so it runs
unchanged on train.csv, test.csv and any new record.
"""
import re
import unicodedata

import numpy as np
import pandas as pd


def load_data(path, placeholder_tokens=None) -> pd.DataFrame:
    """Load a raw CSV file. Every placeholder token (blank cell, "?", "N/A", ...) becomes
    NaN on load, so a numeric column can't silently turn into text because of one token."""
    tokens = [t for t in (placeholder_tokens or []) if t != ""]   # blank cells are NaN already
    return pd.read_csv(path, na_values=tokens or None)


def report_placeholders(path, diagnostics_config: dict) -> pd.DataFrame:
    """
    Missing-value report straight from the raw file (read as text, so nothing is converted
    yet): how often each placeholder token appears in each column, plus the numeric
    placeholder values (e.g. 1,000,000,000). Report only -- `load_data` turns the tokens
    into NaN and `flag_invalid_values` handles the numeric placeholders.
    """
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    tokens = diagnostics_config.get("placeholder_tokens", [])
    rows = []
    for column in raw.columns:
        stripped = raw[column].str.strip()
        for token in tokens:
            count = int(stripped.eq(token).sum())
            if count:
                rows.append({"column": column, "placeholder": repr(token), "count": count,
                             "treatment": "NaN on load (load_data)"})
        numeric = pd.to_numeric(stripped, errors="coerce")
        for value in diagnostics_config.get("placeholder_values", []):
            count = int(numeric.eq(value).sum())
            if count:
                rows.append({"column": column, "placeholder": f"{value:,}", "count": count,
                             "treatment": "NaN in clean_dataset (flag_invalid_values)"})
    return pd.DataFrame(rows, columns=["column", "placeholder", "count", "treatment"])


def to_snake_case(name) -> str:
    name = unicodedata.normalize("NFKD", str(name))
    name = name.encode("ascii", "ignore").decode("ascii")
    name = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return re.sub(r"_+", "_", name)


def standardize_columns(df: pd.DataFrame, column_renames: dict) -> pd.DataFrame:
    """Portuguese column names -> English snake_case (explicit map first, then a generic rule)."""
    out = df.copy()
    out.columns = [column_renames.get(c, to_snake_case(c)) for c in out.columns]
    if out.columns.duplicated().any():
        raise ValueError("Column standardisation created duplicate names.")
    return out


# an integer column may differ from a whole number by float noise only (3.0000001 -> 3)
INTEGER_TOLERANCE = 1e-6


def _resolve_bound(value):
    """A range limit from config: a number or date, or a keyword resolved when the check runs --
    `current_year` (e.g. 2026) or `today` (today's date) -- so a limit like "no registration in
    the future" never goes out of date."""
    if value == "current_year":
        return pd.Timestamp.today().year
    if value == "today":
        return pd.Timestamp.today().normalize()
    return value


def validate_schema(df: pd.DataFrame, schema_config: dict, non_negative_columns=()):
    """
    Validates a table with standardised column names against config.yaml -> `schema`, and
    returns (df, report). Stateless and row-preserving.
      - required columns: an error if one is missing; unexpected extra columns are reported;
      - expected data types: numeric columns that are not numeric are coerced (values that
        can't be read as numbers -> NaN, counted); date columns are parsed here, once, and
        stored as datetimes (a date that doesn't parse -> NaT, counted); an integer column
        within `INTEGER_TOLERANCE` of a whole number is rounded (float noise), any other
        decimal -> NaN (a count of 3.4 is impossible), both counted;
      - valid ranges: values outside [min, max] are counted (`clean_dataset` turns the
        negative ones into NaN). Every non-negative column gets min 0 automatically. A limit
        can be the keyword `current_year` or `today`. A range with `to_nan: true` (the
        purchase date, the targets), or every range with `out_of_range_to_nan: true` (the
        customer table, which has no later cleaning step), sets the values to NaN here;
      - label window (labelled rows only, `label_window`): a row that carries a target must
        leave its whole label horizon before the label cutoff (date + horizon_days <
        label_cutoff), otherwise its label was measured on an incomplete window. Counted only;
        rows without a target (test.csv, new records) are never checked;
      - allowed categories: each categorical column has a pattern for its labels; a label
        that doesn't match is not a category at all -> NaN, counted. Labels that match but
        were never seen in training are fine: the encoders handle them.
    """
    out = df.copy()
    rows = []

    def add(step, column, values, rule=""):
        rows.append({"step": step, "column": column, "values": int(values), "rule": rule})

    missing = [c for c in schema_config.get("required_columns", []) if c not in out.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    known = set(schema_config.get("required_columns", [])) | set(schema_config.get("optional_columns", []))
    for column in [c for c in out.columns if known and c not in known]:
        add("schema: unexpected column", column, len(out))

    types = schema_config.get("expected_types", {})
    for column in types.get("numeric", []):
        if column in out.columns and not pd.api.types.is_numeric_dtype(out[column]):
            coerced = pd.to_numeric(out[column], errors="coerce")
            add("schema: non-numeric -> NaN", column, coerced.isna().sum() - out[column].isna().sum(), "numeric")
            out[column] = coerced
    for column in types.get("date", []):
        if column in out.columns:
            parsed = pd.to_datetime(out[column], errors="coerce")
            add("schema: unparseable date -> NaT", column, parsed.isna().sum() - out[column].isna().sum(), "date")
            out[column] = parsed
    for column in types.get("integer", []):
        if column in out.columns and not pd.api.types.is_integer_dtype(out[column]):
            values = out[column].astype(float)
            rounded = np.round(values)
            decimal = values.notna() & values.ne(rounded)
            noise = decimal & (values - rounded).abs().le(INTEGER_TOLERANCE)
            add("schema: near-integer value rounded", column, noise.sum(), f"|x - round(x)| <= {INTEGER_TOLERANCE}")
            add("schema: non-integer value -> NaN", column, (decimal & ~noise).sum(), "integer")
            out[column] = rounded.where(~decimal | noise)

    ranges = {c: {"min": 0} for c in non_negative_columns}
    for column, bounds in schema_config.get("ranges", {}).items():
        ranges[column] = {**ranges.get(column, {}), **bounds}
    for column, bounds in ranges.items():
        if column not in out.columns:
            continue
        values = out[column]
        low, high = (_resolve_bound(bounds[k]) if k in bounds else None for k in ("min", "max"))
        if pd.api.types.is_datetime64_any_dtype(values) or column in types.get("date", []):
            values = pd.to_datetime(values, errors="coerce")
            low, high = (pd.Timestamp(b) if b is not None else None for b in (low, high))
        outside = pd.Series(False, index=values.index)
        if low is not None:
            outside |= values < low
        if high is not None:
            outside |= values > high
        outside = outside.fillna(False).astype(bool)
        rule = f"[{low if low is not None else '-inf'}, {high if high is not None else 'inf'}]"
        if bounds.get("to_nan", schema_config.get("out_of_range_to_nan", False)):
            add("schema: outside valid range -> NaN", column, outside.sum(), rule)
            out.loc[outside, column] = pd.NaT if pd.api.types.is_datetime64_any_dtype(out[column]) else np.nan
        else:
            add("schema: outside valid range", column, outside.sum(), rule)

    window = schema_config.get("label_window")
    label_columns = [c for c in (window or {}).get("label_columns", []) if c in out.columns]
    if label_columns and window["date_column"] in out.columns:
        labelled = out[label_columns].notna().any(axis=1)
        dates = pd.to_datetime(out[window["date_column"]], errors="coerce")
        horizon = pd.Timedelta(days=window["horizon_days"])
        cutoff = pd.Timestamp(window["label_cutoff"])
        incomplete = (labelled & (dates + horizon >= cutoff)).fillna(False).astype(bool)
        add("schema: label window incomplete (labelled rows)", window["date_column"], incomplete.sum(),
            f"labelled rows: date + {window['horizon_days']} days < {cutoff.date()}")

    for column, pattern in schema_config.get("allowed_categories", {}).items():
        if column in out.columns:
            labels = out[column].astype("string").str.strip()
            invalid = labels.notna() & ~labels.str.fullmatch(pattern).fillna(False)
            add("schema: label not allowed -> NaN", column, invalid.sum(), pattern)
            out.loc[invalid, column] = np.nan

    return out, pd.DataFrame(rows, columns=["step", "column", "values", "rule"])


def validate_customer_ids(df: pd.DataFrame, clientes: pd.DataFrame, data_config: dict) -> pd.DataFrame:
    """
    Report on the customer id of every purchase: present, a positive integer, known in
    clientes.csv, and -- per customer, in date order -- a history that never goes
    backwards (prior purchase count and tenure can't decrease; no two purchases of the
    same customer on the same day). Report only: nothing is removed.
    """
    key, date = data_config["group_column"], data_config["date_column"]
    ids = df[key]
    numeric_ids = pd.to_numeric(ids, errors="coerce")
    known = set(standardize_columns(clientes, {})[key])
    rows = [
        ("missing customer_id", ids.isna().sum()),
        ("customer_id not a positive integer", (ids.notna() & ~((numeric_ids > 0) & (numeric_ids == np.round(numeric_ids)))).sum()),
        ("customer_id not in clientes.csv", (ids.notna() & ~ids.isin(known)).sum()),
    ]
    ordered = df.assign(_date=pd.to_datetime(df[date], errors="coerce")).sort_values([key, "_date"])
    by_customer = ordered.groupby(key)
    for column in ["prior_purchase_count", "customer_tenure_days"]:
        if column in ordered.columns:
            rows.append((f"{column} decreases over a customer's purchases", (by_customer[column].diff() < 0).sum()))
    dated = ordered[ordered["_date"].notna()]                 # rows without a date can't collide
    rows.append(("same customer, same purchase date", dated.duplicated([key, "_date"]).sum()))
    return pd.DataFrame([{"check": check, "rows": int(count)} for check, count in rows])


def months_without_purchases(dates_by_file: dict) -> pd.DataFrame:
    """Report: for each file, the calendar months between its first and last valid date that
    have no purchase at all (a gap in a timeline expected to be continuous). Report only."""
    rows = []
    for name, dates in dates_by_file.items():
        months = pd.Series(pd.to_datetime(dates, errors="coerce")).dropna().dt.to_period("M")
        if months.empty:
            rows.append({"file": name, "first_month": None, "last_month": None, "months": 0,
                         "months_without_purchases": 0, "empty_months": ""})
            continue
        empty = pd.period_range(months.min(), months.max(), freq="M").difference(months.unique())
        rows.append({"file": name, "first_month": str(months.min()), "last_month": str(months.max()),
                     "months": len(pd.period_range(months.min(), months.max(), freq="M")),
                     "months_without_purchases": len(empty), "empty_months": ", ".join(map(str, empty))})
    return pd.DataFrame(rows)


def rows_matching_training(train: pd.DataFrame, test: pd.DataFrame, id_column: str) -> int:
    """Number of test rows identical to a training row on every shared column except the id
    (raw values, standardised names). A match hints at a leak between the two files."""
    shared = [c for c in train.columns if c in test.columns and c != id_column]
    train_hashes = set(pd.util.hash_pandas_object(train[shared], index=False))
    return int(pd.util.hash_pandas_object(test[shared], index=False).isin(train_hashes).sum())


def standardize_dtypes(df: pd.DataFrame, dtype_config: dict) -> pd.DataFrame:
    """Apply the compact pandas data types listed in config.yaml.

    Missing integer values use pandas' nullable integer types. Monetary values and
    calculated statistics are deliberately left as float64.
    """
    out = df.copy()
    for dtype, columns in dtype_config.items():
        for column in columns:
            if column not in out.columns:
                continue
            values = out[column]
            try:
                out[column] = values.astype(dtype)
            except (TypeError, ValueError, OverflowError) as exc:
                target_dtype = pd.api.types.pandas_dtype(dtype)
                if not pd.api.types.is_integer_dtype(target_dtype):
                    raise ValueError(f"Cannot convert {column!r} from {values.dtype} to {dtype}") from exc
                # Some pandas versions cannot cast an object array directly to a
                # nullable integer. Retry only after checking numeric equivalence.
                numeric = pd.to_numeric(values, errors="coerce")
                bounds = np.iinfo(getattr(target_dtype, "numpy_dtype", target_dtype))
                observed = values.notna()
                invalid = observed & (
                    numeric.isna() | ~np.isfinite(numeric)
                    | (numeric % 1 != 0)
                    | (numeric < bounds.min) | (numeric > bounds.max)
                ).fillna(True)
                if invalid.any():
                    examples = values.loc[invalid].head(5).to_dict()
                    raise ValueError(
                        f"Cannot convert {column!r} from {values.dtype} to {dtype}: "
                        f"{int(invalid.sum())} invalid values; examples (index: value): {examples!r}"
                    ) from exc
                try:
                    out[column] = numeric.astype(dtype)
                except (TypeError, ValueError, OverflowError) as retry_exc:
                    raise ValueError(
                        f"Cannot convert {column!r} from {values.dtype} to {dtype} "
                        "even after numeric normalisation"
                    ) from retry_exc
    return out
