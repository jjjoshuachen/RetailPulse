"""
run_analysis.py — Main analysis pipeline for RetailPulse.

Usage:
  python scripts/run_analysis.py
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_config, run_etl
from src.rfm_analysis import compute_rfm, segment_customers, compute_pareto
from src.cohort_analysis import build_cohort_table, compute_cohort_summary
from src.delivery_analysis import (
    compute_delivery_kpis, delivery_by_state,
    delivery_review_correlation, delivery_time_trend,
)
from src.seller_analysis import compute_seller_metrics, score_sellers, get_top_sellers
from src.visualization import (
    plot_rfm_scatter, plot_segment_distribution, plot_cohort_heatmap,
    plot_delivery_distribution, plot_delivery_vs_review,
    plot_seller_tiers, plot_monthly_revenue, save_all_figures,
)


def main():
    print("=" * 60)
    print("  RetailPulse: E-Commerce Operations Analytics")
    print("=" * 60)

    config = load_config("config/config.yaml")
    output_dir = config["output"]["figures_dir"]
    os.makedirs(output_dir, exist_ok=True)

    # --- ETL ---
    df = run_etl(config)

    # --- RFM ---
    print("\n" + "=" * 40 + " RFM SEGMENTATION " + "=" * 40)
    rfm = compute_rfm(df)
    rfm, kmeans, scaler = segment_customers(rfm, n_clusters=config["rfm"]["n_clusters"])
    pareto = compute_pareto(rfm)

    # --- Cohort ---
    print("\n" + "=" * 40 + " COHORT RETENTION " + "=" * 40)
    cohort_counts, cohort_pct = build_cohort_table(df)
    cohort_summary = compute_cohort_summary(cohort_pct)

    # --- Delivery ---
    print("\n" + "=" * 40 + " DELIVERY PERFORMANCE " + "=" * 40)
    kpis = compute_delivery_kpis(df)
    state_delivery = delivery_by_state(df)
    corr_result = delivery_review_correlation(df)
    trend = delivery_time_trend(df)

    # --- Seller ---
    print("\n" + "=" * 40 + " SELLER SCORING " + "=" * 40)
    seller = compute_seller_metrics(df)
    seller = score_sellers(seller, config)
    top_sellers = get_top_sellers(seller)

    # --- Visualisations ---
    print("\n[Viz] Generating charts...")
    figures = {
        "rfm_scatter": plot_rfm_scatter(rfm),
        "segment_distribution": plot_segment_distribution(rfm),
        "cohort_heatmap": plot_cohort_heatmap(cohort_pct),
        "delivery_distribution": plot_delivery_distribution(df),
        "delivery_vs_review": plot_delivery_vs_review(df),
        "seller_tiers": plot_seller_tiers(seller),
        "monthly_revenue": plot_monthly_revenue(df),
    }
    save_all_figures(figures, output_dir)

    print("\n" + "=" * 60)
    print("  Analysis complete!")
    print(f"  Charts saved to: {output_dir}/")
    print("  Launch dashboard: streamlit run app/dashboard.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
