"""Smoke tests for the gala app: python -m pytest tests -q"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import app_core as core  # noqa: E402

APP = str(ROOT / "app.py")
TIMEOUT = 120


@pytest.fixture(scope="module")
def metadata():
    return core.load_metadata()


def new_app():
    return AppTest.from_file(APP, default_timeout=TIMEOUT).run()


def metric_values(at):
    return {m.label: m.value for m in at.metric}


def test_all_tabs_render_without_errors():
    at = new_app()
    assert not at.exception, at.exception
    assert len(at.tabs) == 3
    labels = metric_values(at)
    for label in ("Events audited", "April average precision", "LightGBM (primary)",
                  "Precision", "Recall", "F1 score", "False positive rate", "Raw events audited"):
        assert label in labels, label
    assert labels["April average precision"] == "0.697"
    assert len(at.get("plotly_chart")) >= 5  # probability bar, SHAP, confusion, histogram, ROI
    assert len(at.dataframe) == 1 and len(at.dataframe[0].value) == 3
    assert len(at.get("image")) == 5


def test_personas_drive_live_shap_inference():
    at = new_app()
    scores = {}
    for name in ("Loyal repeat buyer", "First-time cold-start visitor",
                 "Hesitant window shopper", "High-value impulse cart"):
        at.button(key=f"persona_{name}").click().run()
        assert not at.exception, at.exception
        scores[name] = float(metric_values(at)["LightGBM (primary)"].rstrip("%")) / 100
    assert scores["Loyal repeat buyer"] > scores["Hesitant window shopper"]
    assert all(0 < s < 1 for s in scores.values())


def test_threshold_presets_and_segments():
    at = new_app()
    at.segmented_control(key="lab_segment").set_value("Cold-start visitors").run()
    assert not at.exception, at.exception
    at.slider(key="lab_threshold").set_value(0.5).run()
    assert at.slider(key="lab_threshold").value == 0.5
    recalibrated = next(b for b in at.button if b.label.startswith("April-recalibrated"))
    recalibrated.click().run()
    assert not at.exception, at.exception
    assert 0.05 <= at.slider(key="lab_threshold").value <= 0.95


def test_cold_start_row_is_coherent(metadata):
    raw = {**{n: 0 for n in metadata["feature_order"]}, "has_history": False, "cart_brand": "not-a-brand",
           "cart_sub_category": "smartphone", "cart_main_category": "electronics", "cart_price": 100.0,
           "views_of_carted_product": 3, "views_before_cart": 1, "unique_products_viewed": 2,
           "unique_brands_viewed": 1, "unique_categories_viewed": 1, "viewed_price_min": 50.0,
           "viewed_price_max": 150.0, "viewed_price_mean": 80.0, "viewed_price_std": 10.0,
           "day_of_week": 0, "hour_of_day": 9, "elapsed_seconds_to_first_cart": 30}
    row, notes = core.build_feature_row(raw, metadata)
    r = row.iloc[0]
    assert list(row.columns) == metadata["feature_order"]
    assert r["cart_brand"] == "other" and r["is_weekend"] == 1
    assert r["views_before_cart"] == 3 and notes
    assert r["prior_purchases"] == 0 and r["days_since_last_purchase_missing"] == 1
    assert math.isnan(r["prior_cart_conversion_rate"]) and math.isnan(r["days_since_last_session"])
    assert np.isclose(r["cart_to_mean_viewed_price_ratio"], 100 / 80)


def test_history_consistency(metadata):
    raw = {**{n: 1 for n in metadata["feature_order"]}, "has_history": True, "cart_brand": "apple",
           "cart_sub_category": "smartphone", "cart_main_category": "electronics", "cart_price": 500.0,
           "prior_completed_sessions": 3, "prior_purchases": 0, "prior_converted_cart_sessions": 5,
           "prior_cart_conversion_rate": 0.9, "days_since_last_purchase": 2.0, "days_since_last_session": 4.0,
           "views_before_cart": 0, "views_of_carted_product": 0, "day_of_week": 3}
    r = core.build_feature_row(raw, metadata)[0].iloc[0]
    assert r["prior_converted_cart_sessions"] == 0 and r["prior_cart_conversion_rate"] == 0
    assert math.isnan(r["days_since_last_purchase"]) and r["days_since_last_purchase_missing"] == 1
    assert math.isnan(r["cart_to_mean_viewed_price_ratio"]) and r["is_weekend"] == 0
