"""
rfm_analysis.py — RFM Customer Segmentation with K-Means Clustering

RFM is a classic customer analytics framework:
  - Recency (R):  How recently did the customer purchase? (days since last order)
  - Frequency (F): How often do they purchase? (total order count)
  - Monetary (M):  How much do they spend? (total revenue)

Approach:
  1. Aggregate order data to customer level (R, F, M values)
  2. StandardScaler normalisation (RFM values have very different scales)
  3. K-Means clustering into 4 segments
  4. Label segments by centroid characteristics

Why K-Means and not RFM quartile scoring?
  Quartile scoring (1-5 bins) is simpler but treats each dimension independently.
  K-Means finds natural clusters in the joint RFM space, capturing correlations
  (e.g., high-frequency buyers who are also high-monetary tend to cluster together).
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from typing import Tuple


def compute_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute raw RFM values per customer.

    Uses customer_unique_id (not customer_id) because the same person
    can appear with different customer_ids across orders on Olist.
    """
    # Reference date: day after the last order in the dataset
    reference_date = df["order_purchase_timestamp"].max() + pd.Timedelta(days=1)

    rfm = df.groupby("customer_unique_id").agg(
        recency=("order_purchase_timestamp", lambda x: (reference_date - x.max()).days),
        frequency=("order_id", "nunique"),
        monetary=("payment_value", "sum"),
    ).reset_index()

    # Drop customers with zero or negative monetary (returns / errors)
    rfm = rfm[rfm["monetary"] > 0].copy()

    print(f"[RFM] Computed RFM for {len(rfm):,} unique customers")
    print(f"  Recency:   mean={rfm['recency'].mean():.0f} days, median={rfm['recency'].median():.0f}")
    print(f"  Frequency: mean={rfm['frequency'].mean():.2f}, max={rfm['frequency'].max()}")
    print(f"  Monetary:  mean=R${rfm['monetary'].mean():.2f}, median=R${rfm['monetary'].median():.2f}")

    return rfm


def segment_customers(
    rfm: pd.DataFrame, n_clusters: int = 4, random_state: int = 42
) -> Tuple[pd.DataFrame, KMeans, StandardScaler]:
    """
    Cluster customers into segments using K-Means on normalised RFM features.

    Returns the rfm DataFrame with a 'segment' column, plus the fitted
    model and scaler (for potential scoring of new customers).
    """
    features = ["recency", "frequency", "monetary"]

    # Log-transform monetary to reduce right-skew
    # (a few big spenders would otherwise dominate the distance metric)
    rfm = rfm.copy()
    rfm["monetary_log"] = np.log1p(rfm["monetary"])

    # Normalise so K-Means treats all dimensions equally
    scaler = StandardScaler()
    X = scaler.fit_transform(rfm[["recency", "frequency", "monetary_log"]])

    # Fit K-Means
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    rfm["cluster"] = kmeans.fit_predict(X)

    # Label clusters by interpreting centroids
    rfm = _label_segments(rfm)

    print(f"\n[RFM] Segment distribution:")
    for seg, count in rfm["segment"].value_counts().items():
        pct = count / len(rfm) * 100
        rev = rfm[rfm["segment"] == seg]["monetary"].sum()
        print(f"  {seg}: {count:,} customers ({pct:.1f}%), total revenue R${rev:,.0f}")

    return rfm, kmeans, scaler


def _label_segments(rfm: pd.DataFrame) -> pd.DataFrame:
    """
    Assign human-readable labels based on cluster centroid characteristics.

    Strategy: sort clusters by mean monetary (descending), then assign labels.
    The highest-spending cluster with low recency = Champions, etc.
    """
    cluster_summary = rfm.groupby("cluster").agg(
        mean_recency=("recency", "mean"),
        mean_frequency=("frequency", "mean"),
        mean_monetary=("monetary", "mean"),
    )

    # Sort by monetary descending, then recency ascending (lower = more recent)
    cluster_summary["score"] = (
        cluster_summary["mean_monetary"].rank(ascending=True)
        + cluster_summary["mean_frequency"].rank(ascending=True)
        - cluster_summary["mean_recency"].rank(ascending=True)
    )
    cluster_summary = cluster_summary.sort_values("score", ascending=False)

    labels = ["Champions", "Loyal Customers", "At-Risk", "Lost"]
    label_map = dict(zip(cluster_summary.index, labels[: len(cluster_summary)]))

    rfm["segment"] = rfm["cluster"].map(label_map)
    return rfm


def compute_pareto(rfm: pd.DataFrame) -> pd.DataFrame:
    """
    Compute cumulative revenue share — the classic 80/20 Pareto analysis.

    Usually reveals that ~20% of customers generate ~60-80% of revenue.
    This insight drives resource allocation: focus retention efforts on top tiers.
    """
    sorted_rfm = rfm.sort_values("monetary", ascending=False).reset_index(drop=True)
    sorted_rfm["cumulative_revenue"] = sorted_rfm["monetary"].cumsum()
    sorted_rfm["cumulative_pct"] = (
        sorted_rfm["cumulative_revenue"] / sorted_rfm["monetary"].sum() * 100
    )
    sorted_rfm["customer_pct"] = (
        (sorted_rfm.index + 1) / len(sorted_rfm) * 100
    )

    # Find the 80% revenue mark
    pct_at_80 = sorted_rfm[sorted_rfm["cumulative_pct"] >= 80].iloc[0]["customer_pct"]
    print(f"\n[Pareto] {pct_at_80:.1f}% of customers generate 80% of revenue")

    return sorted_rfm


if __name__ == "__main__":
    from data_loader import load_config, run_etl

    config = load_config()
    df = run_etl(config)
    rfm = compute_rfm(df)
    rfm, _, _ = segment_customers(rfm)
    pareto = compute_pareto(rfm)
