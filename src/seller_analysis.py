"""
seller_analysis.py — Seller Performance Scoring & Tier Classification

On a marketplace like Olist, seller quality directly impacts the platform's
reputation.  This module builds a composite performance score and classifies
sellers into tiers for account management purposes.

Composite score = weighted sum of normalised metrics:
  - Order volume   (30%): sellers processing more orders are more valuable
  - Average rating (30%): customer satisfaction proxy
  - On-time rate   (20%): delivery reliability
  - Avg revenue    (20%): economic contribution per order

Tier thresholds (based on percentile of composite score):
  - Gold:    top 25% — showcase sellers, priority support
  - Silver:  25%-50% — reliable, standard support
  - Bronze:  50%-75% — needs improvement
  - At-Risk: bottom 25% — intervention required
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from typing import Tuple


def compute_seller_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate order data to seller-level performance metrics.

    Only include sellers with ≥5 orders (small sample sellers give
    misleadingly extreme scores).
    """
    valid = df.dropna(subset=["seller_id"])

    seller = valid.groupby("seller_id").agg(
        n_orders=("order_id", "nunique"),
        avg_rating=("review_score", "mean"),
        total_revenue=("payment_value", "sum"),
        avg_revenue=("payment_value", "mean"),
        on_time_rate=("is_late", lambda x: (1 - x.mean()) * 100),
        avg_delivery_days=("delivery_days", "mean"),
        seller_state=("seller_state", "first"),
        seller_city=("seller_city", "first"),
    ).reset_index()

    # Filter: minimum 5 orders for meaningful scoring
    min_orders = 5
    before = len(seller)
    seller = seller[seller["n_orders"] >= min_orders].copy()
    print(f"[Seller] {len(seller):,} sellers with ≥{min_orders} orders (dropped {before - len(seller)})")

    return seller


def score_sellers(
    seller: pd.DataFrame, config: dict
) -> pd.DataFrame:
    """
    Compute composite score and assign tier labels.
    """
    weights = config["seller"]["weights"]
    thresholds = config["seller"]["tiers"]

    # Min-max normalise each metric to [0, 1]
    metrics = ["n_orders", "avg_rating", "on_time_rate", "avg_revenue"]
    scaler = MinMaxScaler()
    seller[["norm_volume", "norm_rating", "norm_ontime", "norm_revenue"]] = (
        scaler.fit_transform(seller[metrics])
    )

    # Weighted composite score
    seller["composite_score"] = (
        weights["volume"] * seller["norm_volume"]
        + weights["rating"] * seller["norm_rating"]
        + weights["on_time"] * seller["norm_ontime"]
        + weights["revenue"] * seller["norm_revenue"]
    )

    # Tier assignment based on percentiles
    seller["tier"] = pd.cut(
        seller["composite_score"].rank(pct=True),
        bins=[0, thresholds["bronze"], thresholds["silver"], thresholds["gold"], 1.0],
        labels=["At-Risk", "Bronze", "Silver", "Gold"],
    )

    print(f"\n[Seller] Tier distribution:")
    for tier, count in seller["tier"].value_counts().sort_index(ascending=False).items():
        avg_score = seller[seller["tier"] == tier]["composite_score"].mean()
        print(f"  {tier:>8}: {count:>4} sellers (avg score: {avg_score:.3f})")

    return seller


def get_top_sellers(seller: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Return top N sellers by composite score."""
    return seller.nlargest(n, "composite_score")[
        ["seller_id", "n_orders", "avg_rating", "on_time_rate",
         "total_revenue", "composite_score", "tier", "seller_city", "seller_state"]
    ]


def get_at_risk_sellers(seller: pd.DataFrame) -> pd.DataFrame:
    """Return sellers in the At-Risk tier, sorted by score ascending."""
    at_risk = seller[seller["tier"] == "At-Risk"].sort_values("composite_score")
    return at_risk[
        ["seller_id", "n_orders", "avg_rating", "on_time_rate",
         "total_revenue", "composite_score", "seller_city", "seller_state"]
    ]


if __name__ == "__main__":
    from data_loader import load_config, run_etl

    config = load_config()
    df = run_etl(config)
    seller = compute_seller_metrics(df)
    seller = score_sellers(seller, config)
    print("\nTop 5 sellers:")
    print(get_top_sellers(seller, 5).to_string(index=False))
