"""
data_loader.py — Load, clean, and merge the 9 Olist CSV tables into a unified dataset.

The Olist dataset is relational: orders connect to items, payments, reviews,
customers, and sellers through foreign keys. This module handles the full
ETL (Extract, Transform, Load) pipeline:

  1. Load each CSV with proper dtypes and date parsing
  2. Clean: drop duplicates, handle nulls, fix data types
  3. Merge into a single denormalised orders DataFrame
  4. Derive time-based features (delivery days, delay flags, etc.)
"""

import os
import numpy as np
import pandas as pd
import yaml
from typing import Dict, Tuple


def load_config(path: str = "config/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_raw_tables(config: dict) -> Dict[str, pd.DataFrame]:
    """
    Load all 9 Olist CSVs into a dictionary of DataFrames.

    We parse date columns immediately on load rather than post-hoc —
    this avoids silent string-comparison bugs later in time-based analysis.
    """
    data_cfg = config["data"]
    raw_dir = data_cfg["raw_dir"]
    files = data_cfg["files"]

    date_cols = {
        "orders": [
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
    }

    tables = {}
    for name, filename in files.items():
        path = os.path.join(raw_dir, filename)
        if not os.path.exists(path):
            print(f"  [WARN] Missing: {path}")
            continue

        parse_dates = date_cols.get(name, False)
        df = pd.read_csv(path, parse_dates=parse_dates if parse_dates else False)
        tables[name] = df
        print(f"  Loaded {name}: {df.shape[0]:,} rows × {df.shape[1]} cols")

    return tables


def clean_orders(orders: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the orders table:
    - Keep only delivered orders (status = 'delivered') for analysis
    - Drop rows where delivery timestamp is missing
    - Remove exact duplicates
    """
    df = orders.copy()

    initial = len(df)
    df = df[df["order_status"] == "delivered"].copy()
    print(f"  Filtered to delivered orders: {len(df):,} / {initial:,}")

    df = df.dropna(subset=["order_delivered_customer_date"])
    df = df.drop_duplicates(subset=["order_id"])

    return df


def merge_tables(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Merge the relational tables into one flat DataFrame.

    Join order: orders → items → payments (agg) → reviews → customers → sellers → products

    We aggregate payments and items to order level first, because one order
    can have multiple items and payment installments.  Merging without
    aggregation would create a Cartesian product explosion.
    """
    orders = clean_orders(tables["orders"])

    # --- Aggregate items to order level ---
    items = tables["items"].copy()
    items_agg = items.groupby("order_id").agg(
        n_items=("order_item_id", "count"),
        total_price=("price", "sum"),
        total_freight=("freight_value", "sum"),
        seller_id=("seller_id", "first"),  # primary seller
        product_id=("product_id", "first"),
    ).reset_index()

    # --- Aggregate payments to order level ---
    payments = tables["payments"].copy()
    payments_agg = payments.groupby("order_id").agg(
        payment_value=("payment_value", "sum"),
        payment_installments=("payment_installments", "max"),
        payment_type=("payment_type", "first"),
    ).reset_index()

    # --- Reviews: one per order (take latest if duplicates) ---
    reviews = tables["reviews"].copy()
    reviews = reviews.sort_values("review_creation_date").drop_duplicates(
        subset=["order_id"], keep="last"
    )[["order_id", "review_score", "review_comment_message"]]

    # --- Merge everything ---
    df = orders.merge(items_agg, on="order_id", how="left")
    df = df.merge(payments_agg, on="order_id", how="left")
    df = df.merge(reviews, on="order_id", how="left")

    if "customers" in tables:
        customers = tables["customers"][
            ["customer_id", "customer_unique_id", "customer_city", "customer_state"]
        ]
        df = df.merge(customers, on="customer_id", how="left")

    if "sellers" in tables:
        sellers = tables["sellers"][["seller_id", "seller_city", "seller_state"]]
        df = df.merge(sellers, on="seller_id", how="left")

    # --- Translate product categories ---
    if "products" in tables and "categories" in tables:
        products = tables["products"][["product_id", "product_category_name"]]
        cats = tables["categories"]
        products = products.merge(cats, on="product_category_name", how="left")
        products = products.rename(columns={"product_category_name_english": "category"})
        df = df.merge(products[["product_id", "category"]], on="product_id", how="left")

    return df


def add_delivery_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive delivery-related features from timestamps.

    Key metrics:
    - delivery_days: actual days from purchase to delivery
    - estimated_days: promised days from purchase to estimated delivery
    - delay_days: delivery_days - estimated_days (positive = late)
    - is_late: binary flag for late deliveries
    """
    df = df.copy()

    df["delivery_days"] = (
        df["order_delivered_customer_date"] - df["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400

    df["estimated_days"] = (
        df["order_estimated_delivery_date"] - df["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400

    df["delay_days"] = df["delivery_days"] - df["estimated_days"]
    df["is_late"] = (df["delay_days"] > 0).astype(int)

    # Purchase month for time-series and cohort analysis
    df["purchase_month"] = df["order_purchase_timestamp"].dt.to_period("M")
    df["purchase_date"] = df["order_purchase_timestamp"].dt.date

    return df


def run_etl(config: dict) -> pd.DataFrame:
    """Full ETL pipeline: load → clean → merge → feature engineering."""

    print("\n[ETL] Loading raw tables...")
    tables = load_raw_tables(config)

    if "orders" not in tables:
        raise FileNotFoundError("orders table not found. Download data first.")

    print("\n[ETL] Merging tables...")
    df = merge_tables(tables)

    print("\n[ETL] Adding delivery features...")
    df = add_delivery_features(df)

    # Drop outliers: delivery > 120 days is likely a data error
    before = len(df)
    df = df[(df["delivery_days"] > 0) & (df["delivery_days"] < 120)]
    print(f"[ETL] Removed {before - len(df)} outlier rows (delivery > 120 days)")

    print(f"\n[ETL] Final dataset: {df.shape[0]:,} orders × {df.shape[1]} columns")
    return df


if __name__ == "__main__":
    config = load_config()
    df = run_etl(config)
    print(df.head())
    print(f"\nDate range: {df['order_purchase_timestamp'].min()} → {df['order_purchase_timestamp'].max()}")
