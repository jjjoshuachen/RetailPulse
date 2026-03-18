"""
cohort_analysis.py — Monthly Cohort Retention Analysis

A cohort is a group of customers who made their first purchase in the same month.
Retention measures what percentage of each cohort comes back in subsequent months.

This is one of the most important metrics for any subscription or marketplace
business.  For Olist (a marketplace), we expect LOW retention (~1-5%) because:
  - Buyers use Olist as a one-off discovery channel, not a habitual store
  - The marketplace model means buyers have no loyalty to "Olist" itself
  - This is typical for Brazilian e-commerce marketplaces

Interpreting the heatmap:
  - Row = acquisition month (cohort)
  - Column = months since first purchase
  - Cell value = % of original cohort who purchased again that month
  - Month 0 is always 100% (by definition — that's when they joined)
"""

import numpy as np
import pandas as pd
from typing import Tuple


def build_cohort_table(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build a cohort retention matrix from order data.

    Steps:
      1. Find each customer's first purchase month (= their cohort)
      2. For each subsequent order, compute months_since_first
      3. Count unique customers per (cohort, period) cell
      4. Divide by cohort size to get retention rate

    Returns:
      cohort_counts: raw customer counts per cell
      cohort_pct: retention percentages (0-100)
    """
    df = df.copy()

    # Identify each customer's cohort (first purchase month)
    first_purchase = df.groupby("customer_unique_id")[
        "order_purchase_timestamp"
    ].min().reset_index()
    first_purchase.columns = ["customer_unique_id", "first_purchase"]
    first_purchase["cohort"] = first_purchase["first_purchase"].dt.to_period("M")

    # Merge cohort info back
    df = df.merge(first_purchase[["customer_unique_id", "cohort"]], on="customer_unique_id")

    # Compute purchase month and period offset
    df["purchase_period"] = df["order_purchase_timestamp"].dt.to_period("M")
    df["period_offset"] = (df["purchase_period"] - df["cohort"]).apply(lambda x: x.n)

    # Count distinct customers per cohort × period
    cohort_counts = df.groupby(["cohort", "period_offset"])[
        "customer_unique_id"
    ].nunique().reset_index()
    cohort_counts.columns = ["cohort", "period_offset", "n_customers"]

    # Pivot to matrix form
    cohort_matrix = cohort_counts.pivot(
        index="cohort", columns="period_offset", values="n_customers"
    ).fillna(0)

    # Cohort sizes (month 0)
    cohort_sizes = cohort_matrix[0] if 0 in cohort_matrix.columns else cohort_matrix.iloc[:, 0]

    # Retention percentages
    cohort_pct = cohort_matrix.div(cohort_sizes, axis=0) * 100

    # Trim to first 13 months (0-12) for a clean view
    max_period = min(12, cohort_pct.columns.max())
    cohort_pct = cohort_pct[[c for c in range(0, max_period + 1) if c in cohort_pct.columns]]
    cohort_matrix = cohort_matrix[[c for c in range(0, max_period + 1) if c in cohort_matrix.columns]]

    print(f"[Cohort] Built retention matrix: {cohort_pct.shape[0]} cohorts × {cohort_pct.shape[1]} periods")

    # Summary stats
    if 1 in cohort_pct.columns:
        avg_m1 = cohort_pct[1].mean()
        print(f"[Cohort] Average Month-1 retention: {avg_m1:.2f}%")

    return cohort_matrix, cohort_pct


def compute_cohort_summary(cohort_pct: pd.DataFrame) -> pd.DataFrame:
    """
    Summarise retention by period across all cohorts.

    Returns a DataFrame with mean, median, min, max retention per period.
    Useful for understanding the "average" retention curve.
    """
    summary = pd.DataFrame({
        "period": cohort_pct.columns,
        "mean_retention": cohort_pct.mean().values,
        "median_retention": cohort_pct.median().values,
        "min_retention": cohort_pct.min().values,
        "max_retention": cohort_pct.max().values,
    })

    return summary


if __name__ == "__main__":
    from data_loader import load_config, run_etl

    config = load_config()
    df = run_etl(config)
    counts, pct = build_cohort_table(df)
    summary = compute_cohort_summary(pct)
    print("\nRetention curve (mean across cohorts):")
    print(summary.to_string(index=False))
