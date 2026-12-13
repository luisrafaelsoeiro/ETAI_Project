"""Exploratory ORF checks with the same frozen predictor history as the recovery study."""

import argparse
from copy import deepcopy

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score

from experiments.history_recovery import OUT, blocks, development, matches
from experiments.recovery_models import ORF, SEEDS, design, fit_once, tuned

GROUPS = {
    "months": ["months_seen", "months_rate"],
    "concentration": ["month_hhi", "span_share", "within_week"],
    "rhythm": ["gap_cv", "last_vs_mean", "typical_gap"],
    "trend": ["recent_vs_180", "half_change", "prior_gap_change"],
    "season": ["year_ago_forward", "year_ago_back", "year_active"],
    "intervals": ["short_gap_fraction", "median_gap", "burst_fraction"],
    "cycles": ["band_hhi", "older_activity"],
    "ticket": ["relative_ticket", "ticket_cv", "volume_change"],
}
# The last two combinations were motivated by partial results and limited date coverage.
PLANS = {g: ("current", [g]) for g in GROUPS}
PLANS.update(
    current=("current", []),
    stability=("current", ["months", "concentration", "rhythm"]),
    timing=("current", ["rhythm", "trend", "season", "intervals"]),
    mixed=("current", ["months", "rhythm", "season", "cycles", "ticket"]),
    mixed_clean=("extended", ["months", "rhythm", "season", "cycles", "ticket"]),
    counts_rhythm=("current", ["cycles", "rhythm"]),
    counts_rhythm_clean=("extended", ["cycles", "rhythm"]),
    all_row_aggregates=("current", ["cycles", "rhythm", "trend", "ticket"]),
)
DAY = np.timedelta64(1, "D")


def features(q, source, cutoff):
    # Source consists of dates and keys only, never outcomes. Freeze at fold boundary.
    hist = source[source.purchase_date <= cutoff]
    table = {
        key: g.purchase_date.to_numpy(dtype="datetime64[D]")
        for key, g in hist.sort_values("purchase_date").groupby("customer_id")
    }
    empty = np.array([], dtype="datetime64[D]")
    rows = []
    for r in q.itertuples():
        t = np.datetime64(r.purchase_date, "D")
        h = table.get(r.customer_id, empty)
        offsets = ((t - h[h < t]) / DAY).astype(int)
        # Reconstruct first and latest prior dates when implied by this row.
        if r.prior_purchase_count > 0:
            extra = [
                v
                for v in (r.days_since_previous_purchase, r.customer_tenure_days)
                if pd.notna(v) and v > 0
            ]
            offsets = np.unique(np.rint(np.r_[offsets, extra]).astype(int))
        else:
            offsets = np.array([], dtype=int)
        yr = offsets[offsets <= 365]
        count = len(yr)
        bins = (t - yr.astype("timedelta64[D]")).astype("datetime64[M]")
        _, sizes = np.unique(bins, return_counts=True)
        span = yr[-1] - yr[0] if count > 1 else 0
        # Intervals use only adjacent ranks without a missing purchase in between.
        # If any prior date is unavailable, fall back to the row's latest gap.
        gaps = (
            np.diff(np.r_[0, offsets])
            if len(offsets) == r.prior_purchase_count
            else offsets[:1]
        )
        rows.append(
            (
                len(sizes),
                len(sizes)
                / (
                    1
                    + int(
                        t.astype("datetime64[M]").astype(int)
                        - (
                            t
                            - np.timedelta64(int(min(365, r.customer_tenure_days)), "D")
                        )
                        .astype("datetime64[M]")
                        .astype(int)
                    )
                ),
                np.sum((sizes / max(1, count)) ** 2),
                span / 365,
                float(count >= 2 and span <= 7),
                ((offsets >= 275) & (offsets < 365)).sum(),
                ((offsets >= 365) & (offsets < 455)).sum(),
                int(np.any((offsets >= 275) & (offsets < 365))),
                (gaps <= 90).mean() if len(gaps) else 0,
                np.median(gaps) if len(gaps) else 0,
                (gaps <= 7).mean() if len(gaps) else 0,
                count,
                int(len(offsets) == r.prior_purchase_count),
            )
        )
    a = pd.DataFrame(
        rows,
        index=q.index,
        columns=GROUPS["months"]
        + GROUPS["concentration"]
        + GROUPS["season"]
        + GROUPS["intervals"]
        + ["seen_count", "complete"],
    )
    n = q.prior_purchase_count
    gap = q.days_since_previous_purchase.fillna(0)
    mean = q.prior_mean_gap_days.fillna(0)
    a["gap_cv"] = q.prior_std_gap_days.fillna(0) / (mean + 1)
    a["last_vs_mean"] = ((gap + 1) / (mean + 1)).where(n >= 2, 1)
    a["typical_gap"] = q.customer_tenure_days / n.clip(lower=1)
    c30, c90, c180, c365 = (q[f"purchase_count_{i}d"] for i in [30, 90, 180, 365])
    a["recent_vs_180"] = (2 * c90 - c180) / (1 + c180)
    a["half_change"] = (2 * c180 - c365) / (1 + c365)
    a["prior_gap_change"] = ((mean - gap) / (mean + gap + 1)).where(n >= 2, 0)
    bands = pd.concat([c30, c90 - c30, c180 - c90, c365 - c180], axis=1)

    a["band_hhi"] = (bands**2).sum(axis=1) / c365.clip(lower=1) ** 2
    a["older_activity"] = (c365 - c180) / (1 + c365)
    a["relative_ticket"] = (
        (q.net_total + q.total_tax + 1) / (q.prior_mean_purchase_value + 1)
    ).where(n > 0, 1)
    a["ticket_cv"] = q.prior_std_purchase_value.fillna(0) / (
        q.prior_mean_purchase_value + 1
    )
    a["volume_change"] = (2 * q.spend_90d - q.spend_180d) / (q.spend_180d + 1)
    return a


def run(n_jobs, coverage_only=False):
    cfg, data, split, pool = development("classification")
    source = pool[["customer_id", "purchase_date"]]
    y = data["y_dev"]
    params = {s: tuned(ORF, s) for s in SEEDS}
    scores, coverage = [], []
    for k, i, j, a, b, cutoff in blocks(data, split):
        q = pd.concat([a, b])
        m = matches(q, pool, cutoff)
        f = features(q, source, cutoff)
        for part, frame in [("train", a), ("validation", b)]:
            active = frame.purchase_count_365d > 0
            counts = f.loc[frame.index, "seen_count"]
            assert (counts <= frame.purchase_count_365d).all()
            coverage.append(
                {
                    "fold": k,
                    "part": part,
                    "annual": active.sum(),
                    "aligned": (active & (counts == frame.purchase_count_365d)).sum(),
                }
            )
        for batch in (b.iloc[::2], b.iloc[1::2]):
            pd.testing.assert_frame_equal(
                features(batch, source[source.purchase_date <= cutoff], cutoff),
                f.loc[batch.index],
            )
        if coverage_only:
            continue
        jobs = []
        for arm, (method, groups) in PLANS.items():
            cols = [col for group in groups for col in GROUPS[group]]
            prep = deepcopy(data["preprocessing_config"])
            prep["numeric_features"].extend(cols)
            z, proc = design(q.join(f[cols]), m, prep, method)
            u, v = (
                proc.fit_transform(z.loc[a.index], y.iloc[i]),
                proc.transform(z.loc[b.index]),
            )
            for seed in SEEDS:
                kw = {
                    **cfg["classification"]["model_defaults"][ORF],
                    **params[seed][k],
                    "random_state": seed,
                    "n_jobs": 1,
                }
                jobs.append(
                    delayed(fit_once)(
                        "classification", ORF, seed, arm, kw, u, v, y.iloc[i]
                    )
                )
        for _, seed, arm, p in Parallel(n_jobs=n_jobs, max_nbytes=None)(jobs):
            scores.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "fold": k,
                    "f1": f1_score(y.iloc[j], p >= 0.5),
                }
            )
        print("ORF", k, "done", flush=True)
    OUT.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(coverage).to_csv(OUT / "date_coverage.csv", index=False)
    if scores:
        pd.DataFrame(scores).sort_values(["arm", "fold", "seed"]).to_csv(
            OUT / "behaviour_folds.csv", index=False
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--coverage-only", action="store_true")
    args = parser.parse_args()
    run(args.jobs, args.coverage_only)
