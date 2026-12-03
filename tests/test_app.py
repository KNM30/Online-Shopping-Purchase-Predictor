"""Smoke tests for the gala app: python -m pytest tests -q"""

import math
import sys
from pathlib import Path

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
    assert [tab.label.rsplit(" ", 1)[-1] for tab in at.tabs] == ["Demo", "Thresholds", "Evidence"]
    labels = metric_values(at)
    for label in ("Events audited", "April average precision", "Purchase within 24 hours",
                  "Precision", "Recall", "F1 score", "False positive rate", "Raw events audited"):
        assert label in labels, label
    assert labels["April average precision"] == "0.697"
    assert "Events audited" not in metric_values(at.tabs[0])
    assert metric_values(at.tabs[2])["Events audited"] == "411.7M"
    assert len(at.get("plotly_chart")) >= 6  # top-3 SHAP, probability bar, SHAP, confusion, histogram, ROI
    # The top-3 SHAP chart sits outside every expander so walk-up visitors see it.
    in_expanders = {id(c.proto) for e in at.tabs[0].expander for c in e.get("plotly_chart")}
    top3 = [c for c in at.tabs[0].get("plotly_chart") if id(c.proto) not in in_expanders]
    assert len(top3) == 1 and "Top 3 drivers" in top3[0].proto.alt
    assert any(c.value.startswith("**In plain terms:**") for c in at.tabs[1].markdown)
    headline = next(m for m in at.metric if m.label == "Purchase within 24 hours")
    assert headline.delta.endswith("pts vs. April average (50.9%)")
    assert any("training carts, so it differs from the 53.3%" in c.value for c in at.tabs[0].caption)
    assert any(c.value.startswith("Estimated on 50,000 sampled April carts") for c in at.tabs[1].caption)
    targeted = next(m for m in at.metric if m.label.startswith("Targeted below"))
    assert targeted.delta[:2] in ("+$", "-$")
    assert len(at.dataframe) == 1 and len(at.dataframe[0].value) == 3
    gallery = next(expander for expander in at.tabs[2].expander if expander.label == "Evaluation gallery")
    assert len(gallery.get("image")) == 5


def test_personas_drive_live_shap_inference():
    at = new_app()
    scores = {}
    for name in ("Loyal repeat buyer", "First-time cold-start visitor",
                 "Hesitant window shopper", "High-value impulse cart"):
        at.button(key=f"persona_{name}").click().run()
        assert not at.exception and not at.warning and not at.error
        assert len(at.tabs[0].info) == 1  # The score band, with no preset input adjustments.
        scores[name] = float(metric_values(at)["Purchase within 24 hours"].rstrip("%")) / 100
        assert at.toggle(key="sim_has_history").value == (name != "First-time cold-start visitor")
    assert scores["Loyal repeat buyer"] > scores["Hesitant window shopper"]
    assert all(0 < s < 1 for s in scores.values())

    at.number_input(key="sim_prior_completed_sessions").set_value(8).run()
    assert not at.exception
    initial = metric_values(at)["Purchase within 24 hours"]
    at.toggle(key="sim_has_history").set_value(False).run()
    assert not at.exception
    assert metric_values(at)["Purchase within 24 hours"] != initial
    at.run()  # A full rerun while history is hidden should preserve the edited values.
    assert not at.exception
    hidden_keys = {
        "sim_prior_cart_sessions", "sim_prior_purchases", "sim_prior_completed_sessions",
        "sim_days_since_last_purchase", "sim_prior_converted_cart_sessions", "sim_days_since_last_session",
    }
    assert hidden_keys.isdisjoint(widget.key for widget in at.number_input)
    at.toggle(key="sim_has_history").set_value(True).run()
    assert not at.exception
    assert at.number_input(key="sim_prior_completed_sessions").value == 8
    assert metric_values(at)["Purchase within 24 hours"] == initial


def test_threshold_presets_and_segments():
    at = new_app()
    for segment, best in (("All April shoppers", 0.29), ("Returning shoppers", 0.32), ("Cold-start visitors", 0.29)):
        at.segmented_control(key="lab_segment").set_value(segment).run()
        for threshold in (0.05, 0.34, 0.50, 0.95):
            at.slider(key="lab_threshold").set_value(threshold).run()
            assert not at.exception, at.exception
            assert at.slider(key="lab_threshold").value == threshold
            precision = next(metric for metric in at.tabs[1].metric if metric.label == "Precision")
            if segment == "Cold-start visitors" and threshold == 0.95:
                assert precision.value == "N/A" and precision.delta == "No carts flagged as buyers"
            else:
                assert precision.value.endswith("%")
        for key, threshold in (("lab_use_frozen", 0.34), ("lab_use_default", 0.50), ("lab_use_sample_f1", best)):
            at.button(key=key).click().run()
            assert not at.exception, at.exception
            assert at.slider(key="lab_threshold").value == threshold
        sample_f1 = at.button(key="lab_use_sample_f1")
        assert sample_f1.label == f"Best F1 ({best:.2f}): in-sample, for illustration"
        assert sample_f1.proto.type != "primary" and "frozen in March" in sample_f1.help
        assert metric_values(at)["Best F1 cutoff on this sample"] == f"{best:.2f}"


def test_roi_projection_uses_the_selected_april_population():
    at = new_app()
    for segment, population, total in (
        ("All April shoppers", "1,745,867", "≈ -$0.8M"),
        ("Returning shoppers", "1,513,352", "≈ -$0.8M"),
        ("Cold-start visitors", "232,515", "≈ -$15k"),
    ):
        at.segmented_control(key="lab_segment").set_value(segment).run()
        assert not at.exception, at.exception
        blanket = next(m for m in at.metric if m.label == "Blanket: everyone gets it")
        assert blanket.delta.startswith(total) and population in blanket.delta
    assert any("same recovery rate at every score" in c.value for c in at.tabs[1].caption)

    assert metric_values(at)["Targeted below 0.34"] == "$118"
    at.slider(key="roi_profit").set_value(5)
    at.slider(key="roi_cost").set_value(20.0)
    at.slider(key="roi_lift").set_value(1).run()
    assert not at.exception, at.exception
    best = next(m for m in at.metric if m.label == "Best simulated option")
    assert best.value == "No intervention" and best.delta == "$0 per 1,000 carts"


def test_simulator_shows_corrections_and_scores_invalid_prices():
    at = new_app()
    at.number_input(key="sim_prior_completed_sessions").set_value(2)
    at.number_input(key="sim_prior_cart_sessions").set_value(4)
    at.number_input(key="sim_prior_converted_cart_sessions").set_value(5)
    at.number_input(key="sim_views_of_carted_product").set_value(4)
    at.number_input(key="sim_unique_products_viewed").set_value(3)
    at.number_input(key="sim_cart_price").set_value(0.0).run()
    assert not at.exception, at.exception
    assert at.number_input(key="sim_cart_price").value == 0.0
    notes = at.tabs[0].info[0].value
    assert "Prior cart sessions set to 2" in notes
    assert "Prior converted cart sessions set to 2" in notes
    assert "Views before cart raised to 4" in notes
    assert "Unique products viewed set to 1" in notes
    assert "invalid-price flag set" in notes
    for label in ("Purchase within 24 hours", "Logistic regression"):
        assert 0 < float(metric_values(at)[label].rstrip("%")) < 100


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
    assert r["unique_products_viewed"] == 1
    assert r["prior_purchases"] == 0 and r["days_since_last_purchase_missing"] == 1
    assert math.isnan(r["prior_cart_conversion_rate"]) and math.isnan(r["days_since_last_session"])
    assert r["cart_to_mean_viewed_price_ratio"] == 1.0


def test_elapsed_time_matches_views(metadata):
    # In the April data, zero pre-cart views always means 0 s to first cart, and any view means >= 1 s.
    raw = {**{n: 1 for n in metadata["feature_order"]}, "has_history": False, "cart_brand": "apple",
           "cart_sub_category": "smartphone", "cart_main_category": "electronics", "cart_price": 500.0,
           "views_before_cart": 0, "views_of_carted_product": 0, "elapsed_seconds_to_first_cart": 45}
    row, notes = core.build_feature_row(raw, metadata)
    assert row.iloc[0]["elapsed_seconds_to_first_cart"] == 0 and any("Seconds to first cart set to 0" in n for n in notes)

    raw.update(views_before_cart=2, views_of_carted_product=1, elapsed_seconds_to_first_cart=0)
    row, notes = core.build_feature_row(raw, metadata)
    assert row.iloc[0]["elapsed_seconds_to_first_cart"] == 1 and any("raised to 1" in n for n in notes)

    raw.update(elapsed_seconds_to_first_cart=45)
    row, notes = core.build_feature_row(raw, metadata)
    assert row.iloc[0]["elapsed_seconds_to_first_cart"] == 45 and not any("Seconds to first cart" in n for n in notes)


def test_history_consistency(metadata):
    raw = {**{n: 1 for n in metadata["feature_order"]}, "has_history": True, "cart_brand": "apple",
           "cart_sub_category": "smartphone", "cart_main_category": "electronics", "cart_price": 500.0,
           "prior_completed_sessions": 3, "prior_cart_sessions": 2, "prior_purchases": 0,
           "prior_converted_cart_sessions": 5, "days_since_last_purchase": 2.0, "days_since_last_session": 4.0,
           "views_before_cart": 0, "views_of_carted_product": 0, "day_of_week": 3}
    r = core.build_feature_row(raw, metadata)[0].iloc[0]
    assert r["prior_converted_cart_sessions"] == 0 and r["prior_cart_conversion_rate"] == 0
    assert math.isnan(r["days_since_last_purchase"]) and r["days_since_last_purchase_missing"] == 1
    assert math.isnan(r["cart_to_mean_viewed_price_ratio"]) and r["is_weekend"] == 0

    raw.update(prior_completed_sessions=2, prior_cart_sessions=4, prior_purchases=2)
    r = core.build_feature_row(raw, metadata)[0].iloc[0]
    assert r["prior_converted_cart_sessions"] == 2 and r["prior_cart_conversion_rate"] == 1.0

    raw.update(prior_cart_sessions=0, cart_price=0.0, views_before_cart=3, views_of_carted_product=2)
    r = core.build_feature_row(raw, metadata)[0].iloc[0]
    assert r["prior_converted_cart_sessions"] == 0 and math.isnan(r["prior_cart_conversion_rate"])
    assert r["unique_products_viewed"] == 2
    assert r["invalid_price_flag"] == 1 and math.isnan(r["cart_price"])
    assert math.isnan(r["cart_to_mean_viewed_price_ratio"])
