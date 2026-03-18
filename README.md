# 📦 RetailPulse — E-Commerce Operations Analytics Platform

> **End-to-end customer lifecycle and operations analysis** on 100K+ real Brazilian e-commerce orders, featuring RFM segmentation, cohort retention, delivery KPI tracking, and seller performance scoring.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-150458)](https://pandas.pydata.org)
[![Plotly](https://img.shields.io/badge/Plotly-5.0%2B-3F4F75)](https://plotly.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.29%2B-ff4b4b?logo=streamlit)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 🎯 Overview

**RetailPulse** is an operations analytics platform built on the [Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) — a real, anonymised dataset of 100K+ orders placed on Olist, Brazil's largest department store marketplace, between 2016 and 2018.

The project answers five core business questions that any e-commerce operations team faces:

1. **Who are our most valuable customers?** → RFM Segmentation
2. **Are we retaining customers over time?** → Cohort Retention Analysis
3. **How reliable is our delivery network?** → Delivery KPI Dashboard
4. **Which sellers are underperforming?** → Seller Performance Scoring
5. **Where are the geographic bottlenecks?** → Regional Logistics Analysis

---

## 🏗 Architecture

```
Raw CSVs (9 tables)
  │
  ├── Data Cleaning & Merging ──→ Unified Orders DataFrame
  │     • Handle missing values, parse dates
  │     • Join orders + items + payments + customers + sellers
  │     • Translate Portuguese category names
  │
  ├── RFM Segmentation
  │     • Recency / Frequency / Monetary scoring
  │     • K-Means clustering into 4 customer tiers
  │     • Revenue concentration analysis (Pareto)
  │
  ├── Cohort Retention
  │     • Monthly acquisition cohorts
  │     • Retention heatmap (Month 0 → Month 12+)
  │     • Churn rate by cohort
  │
  ├── Delivery Performance
  │     • On-time vs late delivery rates
  │     • Estimated vs actual delivery delta
  │     • Carrier/region performance breakdown
  │
  ├── Seller Scoring
  │     • Composite score: volume × rating × on-time %
  │     • Tier classification (Gold/Silver/Bronze/At-Risk)
  │     • Review sentiment distribution
  │
  └── Streamlit Dashboard (5 pages)
        • Overview KPIs
        • Customer Segments
        • Retention Matrix
        • Delivery Monitor
        • Seller Leaderboard
```

---

## 📊 Dataset

**Source:** [Olist Brazilian E-Commerce (Kaggle)](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

| Table | Records | Description |
|-------|---------|-------------|
| orders | 99,441 | Order status, timestamps, customer ID |
| order_items | 112,650 | Products, sellers, prices, freight |
| payments | 103,886 | Payment type, installments, value |
| reviews | 99,224 | Review score (1-5), comments |
| customers | 99,441 | Customer city, state |
| sellers | 3,095 | Seller city, state |
| products | 32,951 | Category, dimensions, photos |
| geolocation | 1M+ | Zip code → lat/lng mapping |

---

## 🚀 Quick Start

```bash
git clone https://github.com/jjjoshuachen/RetailPulse.git
cd RetailPulse

python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt

# Download data from Kaggle first:
# https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
# Extract all CSVs into data/raw/

# Run full analysis pipeline
python scripts/run_analysis.py

# Launch dashboard
streamlit run app/dashboard.py
```

---

## 🔬 Key Analyses

### RFM Segmentation

Customers are scored on three dimensions and clustered via K-Means:

- **Recency**: Days since last purchase (lower = better)
- **Frequency**: Total number of orders
- **Monetary**: Total spend in BRL

Segments: Champions, Loyal Customers, At-Risk, Lost

### Cohort Retention

Monthly acquisition cohorts tracked over 12+ months. The retention heatmap reveals that Month 1 → Month 2 retention averages ~3% — typical for marketplace models where buyers have low switching costs.

### Delivery Performance

- On-time delivery rate by state
- Delivery time = `delivered_date - purchase_date`
- Late delivery correlation with review scores (strong negative correlation)

### Seller Performance

Composite score formula:
```
score = 0.3 × norm(order_volume) + 0.3 × norm(avg_rating) + 0.2 × norm(on_time_rate) + 0.2 × norm(avg_revenue)
```

---

## 📁 Project Structure

```
RetailPulse/
├── config/
│   └── config.yaml
├── data/
│   └── raw/                    # Olist CSVs (download from Kaggle)
├── src/
│   ├── data_loader.py          # Load, clean, merge 9 tables
│   ├── rfm_analysis.py         # RFM scoring + K-Means clustering
│   ├── cohort_analysis.py      # Monthly cohort retention
│   ├── delivery_analysis.py    # Delivery KPI computation
│   ├── seller_analysis.py      # Seller performance scoring
│   └── visualization.py        # Plotly charts
├── app/
│   └── dashboard.py            # Streamlit 5-page dashboard
├── scripts/
│   └── run_analysis.py         # Main pipeline script
├── tests/
│   └── test_analysis.py
├── outputs/
│   └── figures/
├── requirements.txt
└── README.md
```

---

## 🛠 Tech Stack

| Tool | Purpose |
|------|---------|
| **Pandas** | Data wrangling across 9 relational tables |
| **scikit-learn** | K-Means clustering for RFM, StandardScaler |
| **Plotly** | Interactive visualisations |
| **Streamlit** | Dashboard deployment |
| **SciPy** | Statistical testing (delivery vs reviews) |

---

## 📄 License

MIT License

---

<div align="center">
<b>Built by Joshua Chen</b><br>
<i>Turning transactional data into operational intelligence</i>
</div>
