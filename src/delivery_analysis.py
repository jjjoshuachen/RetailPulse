"""
delivery_analysis.py — Delivery Performance KPIs

Delivery reliability is a top driver of customer satisfaction in e-commerce.
This module computes operational KPIs that logistics and ops teams track daily:

  - On-time delivery rate (overall and by state)
  - Average delivery time (purchase → doorstep)
  - Delay distribution (how late are the late ones?)
  - Correlation between delivery delays and review scores
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict


def compute_delivery_kpis(df: pd.DataFrame) -> Dict[str, float]:
    """
    Compute top-level delivery KPIs for the executive dashboard.
    """
    valid = df.dropna(subset=["delivery_days", "is_late"])

    kpis = {
        "total_orders": len(valid),
        "on_time_rate": (1 - valid["is_late"].mean()) * 100,
        "avg_delivery_days": valid["delivery_days"].mean(),
        "median_delivery_days": valid["delivery_days"].median(),
        "avg_delay_when_late": valid[valid["is_late"] == 1]["delay_days"].mean(),
        "pct_delivered_under_7d": (valid["delivery_days"] <= 7).mean() * 100,
        "pct_delivered_under_14d": (valid["delivery_days"] <= 14).mean() * 100,
    }

    print(f"\n[Delivery] KPI Summary:")
    print(f"  On-time rate:        {kpis['on_time_rate']:.1f}%")
    print(f"  Avg delivery:        {kpis['avg_delivery_days']:.1f} days")
    print(f"  Median delivery:     {kpis['median_delivery_days']:.1f} days")
    print(f"  Avg delay (late):    {kpis['avg_delay_when_late']:.1f} days")
    print(f"  Under 7 days:        {kpis['pct_delivered_under_7d']:.1f}%")

    return kpis


def delivery_by_state(df: pd.DataFrame) -> pd.DataFrame:
    """
    Break down delivery performance by customer state.

    Brazil has 26 states + 1 federal district.  Delivery times vary hugely:
    São Paulo (SP) has most warehouses → fast delivery.
    Northern states (AM, AP, RR) are remote → much slower.
    """
    valid = df.dropna(subset=["customer_state", "delivery_days", "is_late"])

    state_stats = valid.groupby("customer_state").agg(
        n_orders=("order_id", "count"),
        avg_delivery_days=("delivery_days", "mean"),
        median_delivery_days=("delivery_days", "median"),
        on_time_rate=("is_late", lambda x: (1 - x.mean()) * 100),
        avg_review=("review_score", "mean"),
    ).reset_index()

    state_stats = state_stats.sort_values("avg_delivery_days", ascending=False)

    return state_stats


def delivery_review_correlation(df: pd.DataFrame) -> Dict[str, float]:
    """
    Test the hypothesis: late deliveries cause lower review scores.

    We compute:
    - Pearson correlation between delay_days and review_score
    - Mean review score for on-time vs late orders (with t-test)

    Expected result: strong negative correlation.  Late deliveries tank reviews.
    """
    valid = df.dropna(subset=["delay_days", "review_score"])

    # Pearson correlation
    corr, p_value = stats.pearsonr(valid["delay_days"], valid["review_score"])

    # Group comparison
    on_time = valid[valid["is_late"] == 0]["review_score"]
    late = valid[valid["is_late"] == 1]["review_score"]
    t_stat, t_p = stats.ttest_ind(on_time, late, equal_var=False)

    result = {
        "pearson_r": corr,
        "pearson_p": p_value,
        "mean_review_on_time": on_time.mean(),
        "mean_review_late": late.mean(),
        "review_diff": on_time.mean() - late.mean(),
        "ttest_stat": t_stat,
        "ttest_p": t_p,
    }

    print(f"\n[Delivery] Review correlation:")
    print(f"  Pearson r = {corr:.4f} (p = {p_value:.2e})")
    print(f"  On-time mean review: {on_time.mean():.2f}")
    print(f"  Late mean review:    {late.mean():.2f}")
    print(f"  Difference:          {result['review_diff']:.2f} stars")
    sig = "statistically significant" if t_p < 0.05 else "not significant"
    print(f"  Welch's t-test: t={t_stat:.2f}, p={t_p:.2e} ({sig})")

    return result


def delivery_time_trend(df: pd.DataFrame) -> pd.DataFrame:
    """
    Monthly trend of average delivery time.
    Useful for spotting operational improvements or seasonal degradation.
    """
    valid = df.dropna(subset=["delivery_days", "purchase_month"])
    trend = valid.groupby("purchase_month").agg(
        avg_delivery=("delivery_days", "mean"),
        median_delivery=("delivery_days", "median"),
        on_time_rate=("is_late", lambda x: (1 - x.mean()) * 100),
        n_orders=("order_id", "count"),
    ).reset_index()

    trend["purchase_month"] = trend["purchase_month"].astype(str)
    return trend


if __name__ == "__main__":
    from data_loader import load_config, run_etl

    config = load_config()
    df = run_etl(config)
    kpis = compute_delivery_kpis(df)
    state = delivery_by_state(df)
    print("\nTop 5 slowest states:")
    print(state.head().to_string(index=False))
    corr = delivery_review_correlation(df)
