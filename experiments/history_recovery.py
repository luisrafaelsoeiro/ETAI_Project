"""Historical reconstruction and masked-value checks on development folds only."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from classification.model_comparison import variant
from src.cleaning import prepare_table
from src.data import load_data
from src.evaluate import temporal_folds
from src.history import CustomerHistoryFiller
from src.pipeline import prepare_task_data
from src.preprocessing import build_preprocessor

OUT = Path("docs/experiments/history_recovery")
FIELDS = ("spend_365d", "prior_max_purchase_value")
KEY = ["customer_id", "prior_purchase_count"]
DATE = "purchase_date"


def reference(config):
    rules = config["diagnostics"]
    raw = load_data(config["data"]["train_path"], rules.get("placeholder_tokens"))
    frame, _ = prepare_table(raw, config)
    return frame[KEY + [DATE, "prior_total_spend", "prior_max_purchase_value"]].dropna(
        subset=KEY + [DATE]
    )


def matches(q, history, cutoff):
    """Look up counts n-k and n-1, requiring a unique earlier purchase at each rank."""
    prior = history.loc[history[DATE] <= cutoff].sort_values(DATE, kind="stable").copy()
    # A second occurrence only makes a key ambiguous once both dates are in the past.
    prior["second"] = prior.groupby(KEY)[DATE].shift(-1)
    first = prior.drop_duplicates(KEY).set_index(KEY)

    def earlier(offset):
        key = pd.MultiIndex.from_arrays(
            [q.customer_id, q.prior_purchase_count - offset]
        )
        hit = first.reindex(key).set_axis(q.index)
        valid = (hit.purchase_date < q.purchase_date) & (
            hit.second.isna() | (hit.second >= q.purchase_date)
        )
        return hit.where(valid & q.customer_id.notna())

    n, k = q.prior_purchase_count, q.purchase_count_365d
    start, prev = earlier(k), earlier(1)
    annual = (q.prior_total_spend - start.prior_total_spend).where(k.between(1, n))
    annual = annual.mask(k.eq(0).fillna(False), 0.0)
    latest = q.prior_total_spend - prev.prior_total_spend
    maximum = np.maximum(prev.prior_max_purchase_value, latest).where(latest >= 0)
    return pd.DataFrame(
        {"spend_365d": annual, "prior_max_purchase_value": maximum}, index=q.index
    )


def replace(q, m, arm):
    """Fill gaps only. Preserve the observed missingness signal for all comparisons."""
    z = q.copy()
    z["original_missing"] = q.spend_365d
    if arm in ("current", "rhythm"):
        return z
    if arm not in ("identities", "extended", "both"):
        raise ValueError(f"Unknown comparison arm {arm}")
    z["prior_max_purchase_value"] = q.prior_max_purchase_value.fillna(
        m.prior_max_purchase_value.where(m.prior_max_purchase_value >= 0)
    )
    n, k, recent = q.prior_purchase_count, q.purchase_count_365d, q.purchase_count_180d
    coherent = (recent >= 0) & (k >= recent) & (k <= n)
    annual = q.spend_365d.fillna(m.spend_365d.where(coherent & (m.spend_365d >= 0)))
    annual = annual.fillna(q.spend_180d.where(coherent & (k == recent)))
    annual = annual.fillna(q.prior_total_spend.where(coherent & (k == n)))
    if arm in ("extended", "both"):
        # Estimate just the 181–365 day portion from purchases before the last 180 days.
        older = n - recent
        share = (k - recent) / older.where(older > 0)
        estimate = (q.spend_180d + share * (q.prior_total_spend - q.spend_180d)).astype(
            float
        )
        annual = annual.fillna(
            estimate.where(
                coherent & estimate.between(q.spend_180d, q.prior_total_spend)
            )
        )
    z["spend_365d"] = annual
    return z


def development(task):
    # The original comparison predates the gap limits adopted on 13 December.
    archive = Path("docs/experiments/model_comparison_20261212/experiment_config.yaml")
    cfg = variant(yaml.safe_load(archive.read_text(encoding="utf-8")), True, 42)
    if cfg["test_set"]["evaluate"] or cfg["test_set"]["refit_on_all_rows"]:
        raise ValueError("This study uses development data only")
    data = prepare_task_data(cfg, task)
    split = temporal_folds(data["X_dev"][cfg["data"]["date_column"]], **cfg["cv"])
    return cfg, data, split, reference(cfg)


def blocks(data, split):
    x = data["X_dev"]
    for k, (i, j) in enumerate(split, 1):
        history = CustomerHistoryFiller(
            data["preprocessing_config"]["customer_history"]
        ).fit(x.iloc[i])
        cutoff = history.history_end_
        a, b = history.transform(x.iloc[i]), history.transform(x.iloc[j])
        assert cutoff < b.purchase_date.min()
        yield k, i, j, a, b, cutoff


def evaluate(task):
    _, data, split, pool = development(task)
    prep = data["preprocessing_config"]
    cols = prep["numeric_features"]
    for k, _, _, a, b, cutoff in blocks(data, split):
        ma, mb = matches(a, pool, cutoff), matches(b, pool, cutoff)
        for col in FIELDS:
            annual = col == "spend_365d"
            eligible = (
                (b.customer_tenure_days > 365) & (b.purchase_count_365d > 0)
                if annual
                else b.prior_purchase_count > 2
            )
            observed = eligible & b[col].notna()
            masked = b.copy()
            masked[col] = np.nan
            mm = matches(masked, pool, cutoff)
            pd.testing.assert_series_equal(mm[col], mb[col])
            deduced = replace(masked, mm, "identities")[col].notna()
            n = b.purchase_count_365d if annual else b.prior_purchase_count
            bands = pd.cut(n, [-1, 0, 1, 3, 7, 15, np.inf], labels=False)
            keys = pd.DataFrame({"band": bands, "recoverable": deduced}, index=b.index)
            keys["n_missing"] = b[col].isna().astype(int)
            keys["n_known"] = observed.astype(int)
            groups = keys.groupby(["band", "recoverable"])
            weights = groups.n_missing.transform("sum") / groups.n_known.transform(
                "sum"
            ).clip(lower=1)
            for arm in ["current", "identities", "extended"]:
                u = replace(a, ma, arm)
                v = replace(masked, mm, arm)
                imp = next(
                    t
                    for name, t, _ in build_preprocessor(prep).transformers
                    if name == "numeric"
                ).named_steps["impute"]
                imp.fit(u[cols])
                final = pd.Series(
                    np.asarray(imp.transform(v[cols]))[:, cols.index(col)],
                    index=b.index,
                )
                err = (final - b[col]).abs()
                if arm == "identities":
                    assert (err[observed & deduced] <= 0.01).all()
                for label, g in [
                    ("eligible", observed),
                    ("unresolved", observed & ~deduced),
                    ("deducible", observed & deduced),
                    ("matched", observed & (weights > 0)),
                ]:
                    w = (
                        weights[g]
                        if label == "matched"
                        else pd.Series(1.0, index=b.index[g])
                    )
                    yield {
                        "task": task,
                        "fold": k,
                        "column": col,
                        "arm": arm,
                        "group": label,
                        "n": g.sum(),
                        "weight": w.sum(),
                        "actual_gaps": b[col].isna().sum(),
                        "abs_error": (err[g] * w).sum(),
                        "exact": (w * (err[g] <= 0.01)).sum(),
                    }

        print(task, k, flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    records = [
        row for task in ("classification", "regression") for row in evaluate(task)
    ]
    pd.DataFrame(records).to_csv(OUT / "mask_folds.csv", index=False)
