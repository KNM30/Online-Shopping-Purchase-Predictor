"""Smoke tests for the gala app: python -m pytest tests -q

Expected values are derived from the handoff files, the published model's metadata and the scored
April sample, so the tests keep passing after a retrain without hand edits.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import app_core as core  # noqa: E402

APP = str(ROOT / "app.py")
TIMEOUT = 120
SEGMENTS = {"All April shoppers": None, "Returning shoppers": 1, "Cold-start visitors": 0}
# Default intervention sliders in app.py: order profit, cost per contact, recovery rate.
ROI_DEFAULTS = (35, 2.5, 0.12)


@pytest.fixture(scope="module")
def metadata():
    return core.load_metadata()


@pytest.fixture(scope="module")
def handoffs():
    return {phase: core.read_json(core.HANDOFF_DIR / f"phase_{phase}.json") for phase in (1, 2, 3, 4)}


@pytest.fixture(scope="module")
def frozen(metadata):
    return metadata["thresholds"]["lightgbm"]


@pytest.fixture(scope="module")
def sample():
    return pd.read_parquet(core.SAMPLE_PATH)


def segment_data(sample, segment):
    flag = SEGMENTS[segment]
    frame = sample if flag is None else sample[sample["has_history"] == flag]
    return frame["target"].to_numpy(), frame["prob_lgb"].to_numpy().astype(np.float64)


def new_app():
    return AppTest.from_file(APP, default_timeout=TIMEOUT).run()


def metric_values(at):
    return {m.label: m.value for m in at.metric}


def test_model_dir_follows_phase_3_handoff(handoffs, metadata):
    expected = ROOT / Path(handoffs[3]["artifacts"]["metadata"]["path"]).parent
    assert core.MODEL_DIR == expected
    assert metadata["thresholds"] == handoffs[3]["thresholds"]
    assert handoffs[4]["model_artifact_directory"] == expected.relative_to(ROOT).as_posix()


def test_missing_model_handoff_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "HANDOFF_DIR", tmp_path)
    handoff = tmp_path / "phase_3.json"
    with pytest.raises(FileNotFoundError, match="run 03_train_models.py") as error:
        core.resolve_model_dir()
    assert str(handoff) in str(error.value)

    handoff.write_text('{"artifacts": {"metadata": {"path": "models/phase_3-missing/metadata.json"}}}', encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="run 03_train_models.py") as error:
        core.resolve_model_dir()
    assert str(ROOT / "models" / "phase_3-missing") in str(error.value)


def test_profit_and_threshold_formulas_by_hand():
    # Four carts, one in each confusion cell at a 0.50 cutoff (predict buyer if probability >= cutoff).
    target = np.array([1, 1, 0, 0])
    prob = np.array([0.9, 0.4, 0.3, 0.6])
    counts = core.threshold_confusion(target, prob, 0.5)
    assert counts == {"tp": 1, "fn": 1, "tn": 1, "fp": 1}
    # $50 profit, $2 cost, 20% recovery: each recovered abandoner is worth $10 in expectation.
    # Targeted contacts the tn + fn = 2 carts below 0.50: (1 * $10 - 2 * $2) * 1000 / 4 = $1,500.
    assert core.targeted_profit_per_1000(counts["tn"], counts["fn"], 4, 50, 2, 0.2) == pytest.approx(1500)
    # Blanket contacts all 4 carts, 2 of them abandoners: (2 * $10 - 4 * $2) * 1000 / 4 = $3,000.
    assert core.blanket_profit_per_1000(2, 4, 50, 2, 0.2) == pytest.approx(3000)
    # F1 by cutoff: 0.35 -> tp 2, fp 1, fn 0 -> 4/5; 0.50 -> 2/4; 0.65 -> tp 1, fn 1 -> 2/3.
    curve = core.threshold_curve(target, prob, np.array([0.35, 0.5, 0.65]))
    assert curve["f1"].tolist() == pytest.approx([0.8, 0.5, 2 / 3])
    assert core.best_f1_threshold(curve) == 0.35
    # Tie-break: equal F1 goes to the cutoff closest to 0.50, then the higher one.
    tied = pd.DataFrame({"threshold": [0.3, 0.6, 0.7], "f1": [0.5, 0.5, 0.4]})
    assert core.best_f1_threshold(tied) == 0.6
    tied = pd.DataFrame({"threshold": [0.25, 0.75], "f1": [0.5, 0.5]})  # Equidistant from 0.50 in exact binary.
    assert core.best_f1_threshold(tied) == 0.75
    assert core.format_dollars(-117.6) == "-$118" and core.format_rough_dollars(-812_345) == "-$0.8M"


def test_all_tabs_render_without_errors(handoffs, metadata):
    at = new_app()
    assert not at.exception, at.exception
    assert [tab.label.rsplit(" ", 1)[-1] for tab in at.tabs] == ["Demo", "Thresholds", "Evidence"]
    labels = metric_values(at)
    for label in ("Events audited", "April average precision", "Purchase within 24 hours",
                  "Precision", "Recall", "F1 score", "False positive rate", "Raw events audited"):
        assert label in labels, label
    assert labels["April average precision"] == f"{handoffs[4]['models']['lightgbm']['average_precision']:.3f}"
    assert "Events audited" not in metric_values(at.tabs[0])
    assert metric_values(at.tabs[2])["Events audited"] == f"{handoffs[1]['totals']['raw_rows'] / 1e6:.1f}M"
    assert len(at.get("plotly_chart")) >= 6  # top-3 SHAP, probability bar, SHAP, confusion, histogram, ROI
    # The top-3 SHAP chart sits outside every expander so walk-up visitors see it.
    in_expanders = {id(c.proto) for e in at.tabs[0].expander for c in e.get("plotly_chart")}
    top3 = [c for c in at.tabs[0].get("plotly_chart") if id(c.proto) not in in_expanders]
    assert len(top3) == 1 and "Top 3 drivers" in top3[0].proto.alt
    assert any(c.value.startswith("**In plain terms:**") for c in at.tabs[1].markdown)
    headline = next(m for m in at.metric if m.label == "Purchase within 24 hours")
    april_rate = handoffs[4]["test_split"]["positive_class_rate"]
    assert headline.delta.endswith(f"pts vs. April average ({april_rate:.1%})")
    baseline_rate = core.read_json(core.MODEL_DIR / "baseline.json")["positive_probability"]
    assert any(f"training carts, so it differs from the {baseline_rate:.1%}" in c.value for c in at.tabs[0].caption)
    assert any(c.value.startswith("Estimated on 50,000 sampled April carts") for c in at.tabs[1].caption)
    targeted = next(m for m in at.metric if m.label.startswith("Targeted below"))
    assert targeted.delta[:2] in ("+$", "-$")
    assert len(at.dataframe) == 1 and len(at.dataframe[0].value) == 3
    gallery = next(expander for expander in at.tabs[2].expander if expander.label == "Evaluation gallery")
    assert len(gallery.get("image")) == 5


def test_evidence_captions_match_handoffs(handoffs):
    at = new_app()
    assert not at.exception, at.exception
    gallery = next(expander for expander in at.tabs[2].expander if expander.label == "Evaluation gallery")
    captions = [image.proto.imgs[0].caption for image in gallery.get("image")]
    models = handoffs[4]["models"]
    lgb, lr, base = models["lightgbm"], models["logistic_regression"], models["baseline"]
    april_rate = handoffs[4]["test_split"]["positive_class_rate"]
    march_rate = handoffs[2]["monthly_conversion_rates"]["2020-03"]["positive_class_rate"]

    # The comparison caption's wording claims LightGBM leads on every ranking metric.
    for metric in ("average_precision", "roc_auc", "lift_at_top_10_percent"):
        assert lgb[metric] > lr[metric] > base[metric], metric
    lgb_f1, base_f1 = lgb["at_frozen_threshold"]["f1"], base["at_frozen_threshold"]["f1"]
    assert f"F1 at the frozen threshold is {lgb_f1:.3f} vs. {base_f1:.3f}" in captions[0]

    assert f"the {april_rate:.1%} base rate" in captions[1]
    point = lgb.get("precision_at_recall_0_20")
    if point:  # Written by 04_evaluate_models.py from the full test set.
        assert f"reaching {point['precision']:.1%} precision at {point['recall']:.1%} recall" in captions[1]

    frozen = lgb["at_frozen_threshold"]
    matrix = handoffs[4]["lightgbm_confusion_matrices"]["at_frozen_threshold"]
    assert matrix["tp"] / (matrix["tp"] + matrix["fn"]) == pytest.approx(frozen["recall"])
    fpr = matrix["fp"] / (matrix["fp"] + matrix["tn"])
    assert (f"At the frozen {frozen['threshold']:.2f} threshold LightGBM catches {frozen['recall']:.1%} of buyers "
            f"but flags {fpr:.1%} of abandoners") in captions[2]

    rates = [month["positive_class_rate"] for month in handoffs[2]["monthly_conversion_rates"].values()]
    gap = (april_rate - march_rate) * 100
    assert (f"swung from {min(rates):.1%} to {max(rates):.1%}; the test month ({april_rate:.1%}) "
            f"sits {abs(gap):.0f} points {'below' if gap < 0 else 'above'} validation") in captions[3]

    # The results table's alt text claims every model lost AP from March to April.
    for name, scores in models.items():
        assert scores["average_precision"] < handoffs[3]["models"][name]["validation"]["average_precision"], name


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


def test_threshold_presets_and_segments(sample, frozen):
    at = new_app()
    for segment in SEGMENTS:
        target, prob = segment_data(sample, segment)
        best = core.best_f1_threshold(core.threshold_curve(target, prob, core.LAB_GRID))
        at.segmented_control(key="lab_segment").set_value(segment).run()
        for threshold in (0.05, frozen, 0.50, 0.95):
            at.slider(key="lab_threshold").set_value(threshold).run()
            assert not at.exception, at.exception
            assert at.slider(key="lab_threshold").value == threshold
            precision = next(metric for metric in at.tabs[1].metric if metric.label == "Precision")
            counts = core.threshold_confusion(target, prob, threshold)
            if counts["tp"] + counts["fp"] == 0:
                assert precision.value == "N/A" and precision.delta == "No carts flagged as buyers"
            else:
                assert precision.value == f"{core.confusion_scores(counts)['precision']:.1%}"
        for key, threshold in (("lab_use_frozen", frozen), ("lab_use_default", 0.50), ("lab_use_sample_f1", best)):
            at.button(key=key).click().run()
            assert not at.exception, at.exception
            assert at.slider(key="lab_threshold").value == threshold
        sample_f1 = at.button(key="lab_use_sample_f1")
        assert sample_f1.label == f"Best F1 ({best:.2f}): in-sample, for illustration"
        assert sample_f1.proto.type != "primary" and "frozen in March" in sample_f1.help
        assert metric_values(at)["Best F1 cutoff on this sample"] == f"{best:.2f}"


def test_roi_projection_uses_the_selected_april_population(sample, frozen, handoffs):
    at = new_app()
    profit, cost, recovery = ROI_DEFAULTS
    populations = {
        None: handoffs[4]["test_split"]["rows"],
        **{flag: rows for flag, rows in core.read_json(core.MEDIANS_PATH)["source_rows_by_has_history"].items()},
    }
    for segment, flag in SEGMENTS.items():
        target, prob = segment_data(sample, segment)
        blanket = core.blanket_profit_per_1000(int((target == 0).sum()), len(target), profit, cost, recovery)
        population = populations[None if flag is None else str(flag)]
        total = core.format_rough_dollars(blanket * population / 1000)
        at.segmented_control(key="lab_segment").set_value(segment).run()
        assert not at.exception, at.exception
        shown = next(m for m in at.metric if m.label == "Blanket: everyone gets it")
        assert shown.value == core.format_dollars(blanket)
        assert shown.delta == f"≈ {total} across {population:,} April carts in this segment"
    assert any("same recovery rate at every score" in c.value for c in at.tabs[1].caption)

    # The last segment selected above is cold-start; the slider still sits at the frozen cutoff.
    counts = core.threshold_confusion(target, prob, frozen)
    targeted = core.targeted_profit_per_1000(counts["tn"], counts["fn"], len(target), profit, cost, recovery)
    assert metric_values(at)[f"Targeted below {frozen:.2f}"] == core.format_dollars(targeted)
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
