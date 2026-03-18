"""
dashboard.py — RetailPulse Interactive Dashboard (Streamlit)

Launch: streamlit run app/dashboard.py
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd

from src.data_loader import load_config, run_etl
from src.rfm_analysis import compute_rfm, segment_customers
from src.cohort_analysis import build_cohort_table
from src.delivery_analysis import compute_delivery_kpis, delivery_by_state, delivery_time_trend
from src.seller_analysis import compute_seller_metrics, score_sellers, get_top_sellers, get_at_risk_sellers
from src.visualization import (
    plot_rfm_scatter, plot_segment_distribution, plot_cohort_heatmap,
    plot_delivery_distribution, plot_delivery_vs_review,
    plot_seller_tiers, plot_monthly_revenue,
)

st.set_page_config(page_title="RetailPulse", page_icon="📦", layout="wide")


@st.cache_data
def load_all_data():
    config = load_config("config/config.yaml")
    try:
        df = run_etl(config)
        rfm = compute_rfm(df)
        rfm, _, _ = segment_customers(rfm, n_clusters=config["rfm"]["n_clusters"])
        cohort_counts, cohort_pct = build_cohort_table(df)
        kpis = compute_delivery_kpis(df)
        seller = compute_seller_metrics(df)
        seller = score_sellers(seller, config)
        return config, df, rfm, cohort_pct, kpis, seller, True
    except Exception as e:
        return config, None, None, None, None, None, False


# --- Sidebar ---
st.sidebar.markdown("# 📦 RetailPulse")
st.sidebar.markdown("*E-Commerce Operations Analytics*")
page = st.sidebar.radio("Navigate", [
    "📊 Overview", "👥 Customer Segments", "🔄 Retention",
    "🚚 Delivery", "🏪 Sellers"
])

config, df, rfm, cohort_pct, kpis, seller, ok = load_all_data()

if not ok:
    st.error("Data not found. Download the Olist dataset and place CSVs in data/raw/")
    st.stop()

# --- Pages ---
if page == "📊 Overview":
    st.header("📊 Business Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Orders", f"{len(df):,}")
    c2.metric("Unique Customers", f"{df['customer_unique_id'].nunique():,}")
    c3.metric("Revenue", f"R${df['payment_value'].sum():,.0f}")
    c4.metric("Avg Order Value", f"R${df['payment_value'].mean():,.2f}")
    st.plotly_chart(plot_monthly_revenue(df), use_container_width=True)

elif page == "👥 Customer Segments":
    st.header("👥 RFM Customer Segments")
    st.plotly_chart(plot_segment_distribution(rfm), use_container_width=True)
    st.plotly_chart(plot_rfm_scatter(rfm), use_container_width=True)
    st.subheader("Segment Details")
    seg_summary = rfm.groupby("segment").agg(
        customers=("customer_unique_id", "count"),
        avg_recency=("recency", "mean"),
        avg_frequency=("frequency", "mean"),
        avg_monetary=("monetary", "mean"),
    ).reset_index()
    st.dataframe(seg_summary.style.format({
        "avg_recency": "{:.0f} days", "avg_frequency": "{:.2f}",
        "avg_monetary": "R${:,.2f}",
    }), use_container_width=True)

elif page == "🔄 Retention":
    st.header("🔄 Cohort Retention Analysis")
    st.plotly_chart(plot_cohort_heatmap(cohort_pct), use_container_width=True)
    st.info("Olist is a marketplace — Month-1 retention averaging ~1-3% is typical. "
            "Buyers discover products through Olist but have low platform loyalty.")

elif page == "🚚 Delivery":
    st.header("🚚 Delivery Performance")
    c1, c2, c3 = st.columns(3)
    c1.metric("On-Time Rate", f"{kpis['on_time_rate']:.1f}%")
    c2.metric("Avg Delivery", f"{kpis['avg_delivery_days']:.1f} days")
    c3.metric("Avg Delay (Late)", f"{kpis['avg_delay_when_late']:.1f} days")
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_delivery_distribution(df), use_container_width=True)
    with col2:
        st.plotly_chart(plot_delivery_vs_review(df), use_container_width=True)
    st.subheader("Delivery by State")
    state = delivery_by_state(df)
    st.dataframe(state.head(15).style.format({
        "avg_delivery_days": "{:.1f}", "on_time_rate": "{:.1f}%", "avg_review": "{:.2f}",
    }), use_container_width=True)

elif page == "🏪 Sellers":
    st.header("🏪 Seller Performance")
    st.plotly_chart(plot_seller_tiers(seller), use_container_width=True)
    st.subheader("Top 10 Sellers")
    st.dataframe(get_top_sellers(seller, 10).style.format({
        "avg_rating": "{:.2f}", "on_time_rate": "{:.1f}%",
        "total_revenue": "R${:,.0f}", "composite_score": "{:.3f}",
    }), use_container_width=True)
    st.subheader("At-Risk Sellers")
    at_risk = get_at_risk_sellers(seller)
    st.dataframe(at_risk.head(10).style.format({
        "avg_rating": "{:.2f}", "on_time_rate": "{:.1f}%",
        "total_revenue": "R${:,.0f}", "composite_score": "{:.3f}",
    }), use_container_width=True)
