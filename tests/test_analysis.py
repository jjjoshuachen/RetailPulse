"""
test_analysis.py — Unit tests for RetailPulse.
Run: pytest tests/test_analysis.py -v
"""

import numpy as np
import pandas as pd
import pytest
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.rfm_analysis import compute_rfm, _label_segments
from src.delivery_analysis import compute_delivery_kpis


@pytest.fixture
def sample_orders():
    np.random.seed(42)
    n = 200
    return pd.DataFrame({
        "order_id": [f"ord_{i}" for i in range(n)],
        "customer_unique_id": [f"cust_{i % 50}" for i in range(n)],
        "customer_id": [f"cid_{i}" for i in range(n)],
        "order_purchase_timestamp": pd.date_range("2017-01-01", periods=n, freq="2D"),
        "order_delivered_customer_date": pd.date_range("2017-01-10", periods=n, freq="2D"),
        "order_estimated_delivery_date": pd.date_range("2017-01-08", periods=n, freq="2D"),
        "payment_value": np.random.uniform(20, 500, n),
        "review_score": np.random.choice([1, 2, 3, 4, 5], n),
        "delivery_days": np.random.uniform(3, 30, n),
        "is_late": np.random.choice([0, 1], n, p=[0.85, 0.15]),
        "delay_days": np.random.uniform(-5, 10, n),
    })


class TestRFM:
    def test_rfm_output_columns(self, sample_orders):
        rfm = compute_rfm(sample_orders)
        assert "recency" in rfm.columns
        assert "frequency" in rfm.columns
        assert "monetary" in rfm.columns

    def test_rfm_positive_monetary(self, sample_orders):
        rfm = compute_rfm(sample_orders)
        assert (rfm["monetary"] > 0).all()

    def test_rfm_unique_customers(self, sample_orders):
        rfm = compute_rfm(sample_orders)
        assert rfm["customer_unique_id"].is_unique


class TestDelivery:
    def test_kpis_on_time_rate_range(self, sample_orders):
        kpis = compute_delivery_kpis(sample_orders)
        assert 0 <= kpis["on_time_rate"] <= 100

    def test_kpis_avg_delivery_positive(self, sample_orders):
        kpis = compute_delivery_kpis(sample_orders)
        assert kpis["avg_delivery_days"] > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
