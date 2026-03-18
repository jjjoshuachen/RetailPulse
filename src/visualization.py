"""
visualization.py — Plotly charts for RetailPulse analytics.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Optional
import os


COLORS = {
    "primary": "#1565C0",
    "secondary": "#FF8F00",
    "success": "#2E7D32",
    "danger": "#C62828",
    "champions": "#1565C0",
    "loyal": "#2E7D32",
    "at_risk": "#FF8F00",
    "lost": "#C62828",
}

SEGMENT_COLORS = {
    "Champions": COLORS["champions"],
    "Loyal Customers": COLORS["loyal"],
    "At-Risk": COLORS["at_risk"],
    "Lost": COLORS["lost"],
}


def plot_rfm_scatter(rfm: pd.DataFrame, save_path: Optional[str] = None):
    fig = px.scatter(
        rfm, x="recency", y="monetary", size="frequency",
        color="segment", color_discrete_map=SEGMENT_COLORS,
        hover_data=["customer_unique_id", "frequency"],
        labels={"recency": "Recency (days)", "monetary": "Monetary (R$)", "frequency": "Frequency"},
        title="RFM Customer Segments",
        opacity=0.6,
    )
    fig.update_layout(template="plotly_white", height=500)
    if save_path:
        fig.write_html(save_path)
    return fig


def plot_segment_distribution(rfm: pd.DataFrame, save_path: Optional[str] = None):
    seg_counts = rfm["segment"].value_counts().reset_index()
    seg_counts.columns = ["segment", "count"]

    seg_revenue = rfm.groupby("segment")["monetary"].sum().reset_index()
    seg_revenue.columns = ["segment", "total_revenue"]

    fig = make_subplots(rows=1, cols=2, specs=[[{"type": "pie"}, {"type": "pie"}]],
                        subplot_titles=["Customer Count", "Revenue Share"])

    fig.add_trace(go.Pie(
        labels=seg_counts["segment"], values=seg_counts["count"],
        marker_colors=[SEGMENT_COLORS.get(s, "#999") for s in seg_counts["segment"]],
        textinfo="label+percent",
    ), row=1, col=1)

    fig.add_trace(go.Pie(
        labels=seg_revenue["segment"], values=seg_revenue["total_revenue"],
        marker_colors=[SEGMENT_COLORS.get(s, "#999") for s in seg_revenue["segment"]],
        textinfo="label+percent",
    ), row=1, col=2)

    fig.update_layout(template="plotly_white", height=400, showlegend=False)
    if save_path:
        fig.write_html(save_path)
    return fig


def plot_cohort_heatmap(cohort_pct: pd.DataFrame, save_path: Optional[str] = None):
    cohort_pct_display = cohort_pct.copy()
    cohort_pct_display.index = cohort_pct_display.index.astype(str)

    fig = go.Figure(data=go.Heatmap(
        z=cohort_pct_display.values,
        x=[f"Month {c}" for c in cohort_pct_display.columns],
        y=cohort_pct_display.index,
        colorscale="Blues",
        text=np.round(cohort_pct_display.values, 1),
        texttemplate="%{text:.1f}%",
        textfont={"size": 9},
        colorbar_title="Retention %",
    ))

    fig.update_layout(
        title="Cohort Retention Heatmap",
        xaxis_title="Months Since First Purchase",
        yaxis_title="Cohort (First Purchase Month)",
        template="plotly_white",
        height=max(400, len(cohort_pct_display) * 28),
        yaxis=dict(autorange="reversed"),
    )
    if save_path:
        fig.write_html(save_path)
    return fig


def plot_delivery_distribution(df: pd.DataFrame, save_path: Optional[str] = None):
    valid = df.dropna(subset=["delivery_days"])

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=valid["delivery_days"], nbinsx=60,
        marker_color=COLORS["primary"], opacity=0.8, name="Delivery Days",
    ))
    fig.add_vline(x=valid["delivery_days"].median(), line_dash="dash",
                  line_color="red", annotation_text=f"Median: {valid['delivery_days'].median():.0f}d")
    fig.update_layout(
        title="Distribution of Delivery Times",
        xaxis_title="Days (Purchase → Delivery)", yaxis_title="Orders",
        template="plotly_white",
    )
    if save_path:
        fig.write_html(save_path)
    return fig


def plot_delivery_vs_review(df: pd.DataFrame, save_path: Optional[str] = None):
    valid = df.dropna(subset=["delay_days", "review_score"])
    bins = pd.cut(valid["delay_days"], bins=[-100, -10, -5, 0, 5, 10, 20, 100])
    grouped = valid.groupby(bins, observed=True)["review_score"].mean().reset_index()
    grouped.columns = ["delay_bucket", "avg_review"]
    grouped["delay_bucket"] = grouped["delay_bucket"].astype(str)

    fig = go.Figure(go.Bar(
        x=grouped["delay_bucket"], y=grouped["avg_review"],
        marker_color=[COLORS["success"] if "-, 0" in str(b) or str(b).startswith("(-")
                       else COLORS["danger"] for b in grouped["delay_bucket"]],
    ))
    fig.update_layout(
        title="Average Review Score by Delivery Delay",
        xaxis_title="Delay Bucket (days)", yaxis_title="Avg Review Score",
        template="plotly_white", yaxis_range=[1, 5],
    )
    if save_path:
        fig.write_html(save_path)
    return fig


def plot_seller_tiers(seller: pd.DataFrame, save_path: Optional[str] = None):
    tier_colors = {"Gold": "#FFB300", "Silver": "#90A4AE", "Bronze": "#8D6E63", "At-Risk": "#C62828"}
    tier_counts = seller["tier"].value_counts().reset_index()
    tier_counts.columns = ["tier", "count"]

    fig = go.Figure(go.Bar(
        x=tier_counts["tier"], y=tier_counts["count"],
        marker_color=[tier_colors.get(t, "#999") for t in tier_counts["tier"]],
        text=tier_counts["count"], textposition="auto",
    ))
    fig.update_layout(
        title="Seller Tier Distribution", xaxis_title="Tier", yaxis_title="Number of Sellers",
        template="plotly_white",
    )
    if save_path:
        fig.write_html(save_path)
    return fig


def plot_monthly_revenue(df: pd.DataFrame, save_path: Optional[str] = None):
    monthly = df.groupby("purchase_month").agg(
        revenue=("payment_value", "sum"),
        orders=("order_id", "nunique"),
    ).reset_index()
    monthly["purchase_month"] = monthly["purchase_month"].astype(str)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(
        x=monthly["purchase_month"], y=monthly["revenue"],
        name="Revenue (R$)", marker_color=COLORS["primary"], opacity=0.7,
    ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=monthly["purchase_month"], y=monthly["orders"],
        name="Orders", line=dict(color=COLORS["secondary"], width=2),
    ), secondary_y=True)

    fig.update_layout(title="Monthly Revenue & Order Volume", template="plotly_white",
                      xaxis_title="Month", hovermode="x unified")
    fig.update_yaxes(title_text="Revenue (R$)", secondary_y=False)
    fig.update_yaxes(title_text="Orders", secondary_y=True)
    if save_path:
        fig.write_html(save_path)
    return fig


def save_all_figures(figures: dict, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    for name, fig in figures.items():
        path = os.path.join(output_dir, f"{name}.html")
        fig.write_html(path)
        print(f"  Saved: {path}")
