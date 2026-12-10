"""Experimental purchase-time features; not part of the production recipe.

Call after the fold-local CustomerHistoryFiller and before fitted imputation.
Every formula uses only the current row's predictors. Undefined ratios stay NaN;
no statistics, clipping thresholds, or imputers are fitted here.
"""
import numpy as np
import pandas as pd


FEATURE_GROUPS = {
    "average_ticket_dynamics": ("avg_ticket_30d", "avg_ticket_90d", "avg_ticket_365d", "ticket_momentum"),
    "relative_ticket_position": ("ticket_relative_position",),
    "purchase_momentum": ("purchase_momentum",),
    "activity_regularity": ("active_windows",),
    "lifetime_activity_shares": ("lifetime_purchase_share_365d", "lifetime_spend_share_365d"),
    "feature_interactions": ("recency_frequency_interaction", "frequency_value_interaction"),
    "expected_repeat_probability": ("expected_repeat_probability",),
    "transaction_and_calendar": ("ticket_range", "discount_per_item", "margin_per_item", "historical_spend_per_day", "is_weekend", "days_to_month_end"),
    "behavioral_dynamics": ("purchase_acceleration_30d", "purchase_acceleration_90d", "spend_acceleration_30d", "recency_deviation", "recency_zscore", "ticket_zscore", "purchase_value_cv"),
}
ALL_CANDIDATES = tuple(dict.fromkeys(f for group in FEATURE_GROUPS.values() for f in group))


def _ratio(numerator, denominator):
    """Only a strictly positive denominator defines a ratio in these features."""
    return numerator.div(denominator.where(denominator.gt(0))).replace([np.inf, -np.inf], np.nan)


def add_candidate_features(X: pd.DataFrame, features=ALL_CANDIDATES) -> pd.DataFrame:
    """Append selected candidates without changing original columns, index or row order."""
    features = tuple(features)
    unknown = set(features) - set(ALL_CANDIDATES)
    if unknown:
        raise ValueError(f"Unknown candidate features: {sorted(unknown)}")
    if set(features) & set(X.columns):
        raise ValueError("Candidate name already exists in input; avoid silent replacement.")
    if not features:
        return X.copy()
    v = lambda name: pd.to_numeric(X[name], errors="coerce").astype("float64")
    count = {d: v(f"purchase_count_{d}d") for d in (30, 90, 180, 365)}
    spend = {d: v(f"spend_{d}d") for d in (30, 90, 180, 365)}
    n = v("prior_purchase_count")
    mean_value, std_value = v("prior_mean_purchase_value"), v("prior_std_purchase_value")
    low, high = v("prior_min_purchase_value"), v("prior_max_purchase_value")
    recency, mean_gap, std_gap = (v(c) for c in ("days_since_previous_purchase", "prior_mean_gap_days", "prior_std_gap_days"))
    ticket = v("net_total") + v("total_tax")  # same tax-inclusive basis as historical spend
    avg = {d: _ratio(spend[d], count[d]) for d in (30, 90, 365)}
    periods = pd.concat([count[30], count[90]-count[30], count[180]-count[90], count[365]-count[180]], axis=1)
    valid_periods = periods.notna().all(axis=1) & periods.ge(0).all(axis=1)
    activity = periods.gt(0).sum(axis=1).astype(float).where(valid_periods)
    older_monthly = ((count[90] - count[30]) / 2).where(count[90].ge(count[30]))
    date = pd.to_datetime(X["purchase_date"], errors="coerce")
    valid_gap = n.ge(2) & mean_gap.gt(0)
    overdue = _ratio(recency, mean_gap).where(valid_gap)
    generated = {
        **{f"avg_ticket_{d}d": avg[d] for d in avg},
        "ticket_momentum": _ratio(avg[30], avg[365]),
        "ticket_relative_position": _ratio(ticket-low, high-low).where(n.ge(2)),
        "purchase_momentum": _ratio(count[30]+0.1, older_monthly+0.1),
        "active_windows": activity,
        "lifetime_purchase_share_365d": _ratio(count[365], n),
        "lifetime_spend_share_365d": _ratio(spend[365], v("prior_total_spend")),
        "recency_frequency_interaction": overdue * np.log1p(n.where(n.ge(0))),
        "frequency_value_interaction": np.log1p(n.where(n.ge(0))) * np.log1p(mean_value.where(mean_value.ge(0))),
        "expected_repeat_probability": -np.expm1(-90 / mean_gap.where(valid_gap)),
        "ticket_range": (high-low).where(n.ge(1) & high.ge(low)),
        "discount_per_item": _ratio(v("line_discount_total")+v("global_discount_total"), v("line_item_count")),
        "margin_per_item": _ratio(v("net_total")-v("cost"), v("line_item_count")),
        "historical_spend_per_day": _ratio(v("prior_total_spend"), v("customer_tenure_days")),
        "is_weekend": date.dt.weekday.ge(5).astype(float).where(date.notna()),
        "days_to_month_end": (date.dt.days_in_month-date.dt.day).astype(float),
        "purchase_acceleration_30d": (count[30]-older_monthly),
        "purchase_acceleration_90d": (2*count[90]-count[180]).where(count[180].ge(count[90])),
        "spend_acceleration_30d": (spend[30]-(spend[90]-spend[30])/2).where(spend[90].ge(spend[30])),
        "recency_deviation": (recency-mean_gap).where(valid_gap),
        "recency_zscore": _ratio(recency-mean_gap, std_gap+1).where(valid_gap & n.ge(3) & std_gap.ge(0)),
        "ticket_zscore": _ratio(ticket-mean_value, std_value+1).where(n.ge(2) & std_value.ge(0)),
        "purchase_value_cv": _ratio(std_value, mean_value).where(n.ge(2)),
    }
    out = X.copy()
    for name in features:
        out[name] = generated[name].replace([np.inf, -np.inf], np.nan).astype(float)
    return out
