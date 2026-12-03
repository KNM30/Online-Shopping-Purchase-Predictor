"""Real-time cart-to-purchase conversion predictor: Streamlit gala demo.

Run:  streamlit run app.py
Data: python prepare_app_data.py   (one-time; writes app_data/ for the threshold lab)
"""

import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import average_precision_score, roc_auc_score

import app_core as core

st.set_page_config(
    page_title="Cart-to-purchase conversion predictor",
    page_icon=":material/shopping_cart_checkout:",
    layout="wide",
)

TEAL, CORAL, BLUE, AMBER, MUTED = "#14B8A6", "#FB7185", "#60A5FA", "#FBBF24", "#94A3B8"
FROZEN_DEFAULT = 0.34
HIGH_SCORE_CUTOFF = 0.75
GRID = core.LAB_GRID
AP_HELP = (
    "Average precision (AP) scores how well the model ranks buyers above non-buyers, from 0 to 1. "
    "Ranking carts at random scores the conversion rate."
)
BRIER_HELP = (
    "Brier score is the average squared gap between each predicted probability and the outcome "
    "(1 = bought, 0 = did not). Lower is better."
)
LOG_ODDS_NOTE = (
    "Log-odds are the model's internal score: 0 is a 50% chance, and each feature adds to or subtracts from it."
)
SEGMENTS = {
    "All April shoppers": None,
    "Returning shoppers": 1,
    "Cold-start visitors": 0,
}
PRETTY = {
    "views_before_cart": "Views before cart",
    "views_of_carted_product": "Views of carted product",
    "unique_products_viewed": "Unique products viewed",
    "unique_brands_viewed": "Unique brands viewed",
    "unique_categories_viewed": "Unique categories viewed",
    "elapsed_seconds_to_first_cart": "Seconds to first cart",
    "cart_price": "Cart price",
    "invalid_price_flag": "Invalid price flag",
    "cart_main_category": "Main category",
    "cart_sub_category": "Sub-category",
    "cart_brand": "Brand",
    "viewed_price_min": "Min viewed price",
    "viewed_price_max": "Max viewed price",
    "viewed_price_mean": "Mean viewed price",
    "viewed_price_std": "Viewed price SD",
    "cart_to_mean_viewed_price_ratio": "Cart / mean viewed price",
    "hour_of_day": "Hour of day (UTC)",
    "day_of_week": "Day of week",
    "is_weekend": "Weekend",
    "has_history": "Returning shopper",
    "prior_completed_sessions": "Prior sessions",
    "prior_purchases": "Prior purchases",
    "prior_converted_cart_sessions": "Prior converted carts",
    "prior_cart_conversion_rate": "Prior cart conversion",
    "days_since_last_session": "Days since last session",
    "days_since_last_session_missing": "No prior session",
    "days_since_last_purchase": "Days since last purchase",
    "days_since_last_purchase_missing": "No prior purchase",
}


# ---------------------------------------------------------------- cached loaders
@st.cache_data
def load_metadata():
    return core.load_metadata()


@st.cache_data
def load_handoffs():
    return {phase: core.read_json(core.HANDOFF_DIR / f"phase_{phase}.json") for phase in (1, 2, 3, 4)}


@st.cache_data
def load_defaults():
    return core.read_json(core.MEDIANS_PATH)


@st.cache_data
def load_baseline():
    return core.read_json(core.MODEL_DIR / "baseline.json").get("positive_probability", 0.533487874889064)


@st.cache_resource(show_spinner="Loading frozen models…")
def load_models():
    import joblib
    import lightgbm as lgb
    import shap

    booster = lgb.Booster(model_file=str(core.MODEL_DIR / "lightgbm.txt"))
    explainer = shap.TreeExplainer(booster, feature_perturbation="tree_path_dependent")
    lr_path, pre_path = core.MODEL_DIR / "logistic_regression.joblib", core.MODEL_DIR / "lr_preprocessor.joblib"
    lr = (joblib.load(lr_path), joblib.load(pre_path)) if lr_path.exists() and pre_path.exists() else None
    return booster, explainer, lr


@st.cache_data
def load_sample():
    if not core.SAMPLE_PATH.exists():
        return None
    return pd.read_parquet(core.SAMPLE_PATH)


@st.cache_data
def segment_summary(segment):
    sample = load_sample()
    value = SEGMENTS[segment]
    frame = sample if value is None else sample[sample["has_history"] == value]
    target = frame["target"].to_numpy()
    prob = frame["prob_lgb"].to_numpy().astype(np.float64)
    curve = core.threshold_curve(target, prob, GRID)
    edges = np.linspace(0, 1, 51)
    hist = pd.DataFrame({
        "center": (edges[:-1] + edges[1:]) / 2,
        "buyers": np.histogram(prob[target == 1], bins=edges)[0],
        "abandoners": np.histogram(prob[target == 0], bins=edges)[0],
    })
    return {
        "target": target,
        "prob": prob,
        "rows": len(frame),
        "conversion": float(target.mean()),
        "auc": float(roc_auc_score(target, prob)),
        "ap": float(average_precision_score(target, prob)),
        "curve": curve,
        "sample_f1_threshold": core.best_f1_threshold(curve),
        "hist": hist,
    }


def style(fig, height):
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig


format_dollars = core.format_dollars
format_rough_dollars = core.format_rough_dollars


def format_signed_dollars(amount):
    return f"{'-' if amount < 0 else '+'}${abs(amount):,.0f}"


def shap_bar(shap_values, row, feature_order, indices, title, axis_title, show_values=True):
    """Horizontal SHAP bars for the given feature indices, largest first."""
    order = list(indices)[::-1]  # Plotly draws the first bar at the bottom.
    feats = [feature_order[i] for i in order]
    vals = shap_values[order]
    fig = go.Figure(go.Bar(
        x=vals, y=[f"{PRETTY[f]} = {display_value(f, row[f].iloc[0])}" for f in feats], orientation="h",
        marker_color=[TEAL if v >= 0 else CORAL for v in vals],
        text=[f"{v:+.3f}" for v in vals] if show_values else None,
        textposition="outside", cliponaxis=False,
        customdata=[PRETTY[f] for f in feats],
        hovertemplate="%{customdata}<br>%{y}<br>SHAP: %{x:+.4f} log-odds<extra></extra>",
    ))
    fig.add_vline(x=0, line_color=MUTED, line_width=1)
    fig.update_xaxes(title=axis_title)
    fig.update_layout(title=dict(text=title, x=0, font_size=15))
    return fig


# ---------------------------------------------------------------- simulator state
def base_inputs(defaults):
    med = defaults.get("medians_returning", {})

    def m(name, fallback):
        value = med.get(name)
        return fallback if value is None else value

    return {
        "has_history": True,
        "prior_cart_sessions": 3,
        "prior_purchases": int(m("prior_purchases", 1)),
        "prior_completed_sessions": int(m("prior_completed_sessions", 10)),
        "prior_converted_cart_sessions": int(m("prior_converted_cart_sessions", 1)),
        "days_since_last_purchase": float(round(m("days_since_last_purchase", 9.0))),
        "days_since_last_session": float(round(m("days_since_last_session", 1.0))),
        "elapsed": int(m("elapsed_seconds_to_first_cart", 78)),
        "cart_brand": "samsung",
        "cart_sub_category": "smartphone",
        "cart_main_category": "electronics",
        "cart_price": float(round(m("cart_price", 149.0))),
        "views_of_carted_product": int(m("views_of_carted_product", 1)),
        "views_before_cart": int(m("views_before_cart", 2)),
        "unique_products_viewed": int(m("unique_products_viewed", 1)),
        "unique_brands_viewed": int(m("unique_brands_viewed", 1)),
        "unique_categories_viewed": int(m("unique_categories_viewed", 1)),
        "viewed_price_min": float(round(m("viewed_price_min", 129.0))),
        "viewed_price_max": float(round(m("viewed_price_max", 174.0))),
        "viewed_price_mean": float(round(m("viewed_price_mean", 155.0))),
        "viewed_price_std": float(round(m("viewed_price_std", 0.0))),
        "day_of_week": int(m("day_of_week", 3)),
        "hour_of_day": int(m("hour_of_day", 10)),
    }


PERSONAS = {
    "Loyal repeat buyer": dict(
        has_history=True, prior_cart_sessions=6, prior_purchases=6, prior_completed_sessions=9,
        prior_converted_cart_sessions=5, days_since_last_purchase=3.0, days_since_last_session=1.0, elapsed=45,
        cart_brand="apple", cart_sub_category="smartphone", cart_main_category="electronics", cart_price=780.0,
        views_of_carted_product=2, views_before_cart=3, unique_products_viewed=2, unique_brands_viewed=1,
        unique_categories_viewed=1, viewed_price_min=640.0, viewed_price_max=780.0, viewed_price_mean=733.0,
        viewed_price_std=70.0, day_of_week=2, hour_of_day=14,
    ),
    "First-time cold-start visitor": dict(
        has_history=False, elapsed=120, cart_brand="samsung", cart_sub_category="smartphone",
        cart_main_category="electronics", cart_price=250.0, views_of_carted_product=1, views_before_cart=3,
        unique_products_viewed=2, unique_brands_viewed=2, unique_categories_viewed=1, viewed_price_min=180.0,
        viewed_price_max=250.0, viewed_price_mean=227.0, viewed_price_std=33.0, day_of_week=3, hour_of_day=19,
    ),
    "Hesitant window shopper": dict(
        has_history=True, prior_cart_sessions=4, prior_purchases=0, prior_completed_sessions=12,
        prior_converted_cart_sessions=0, days_since_last_purchase=30.0, days_since_last_session=2.0, elapsed=900,
        cart_brand="lenovo", cart_sub_category="notebook", cart_main_category="computers", cart_price=550.0,
        views_of_carted_product=3, views_before_cart=25, unique_products_viewed=15, unique_brands_viewed=6,
        unique_categories_viewed=2, viewed_price_min=320.0, viewed_price_max=1100.0, viewed_price_mean=610.0,
        viewed_price_std=190.0, day_of_week=4, hour_of_day=22,
    ),
    "High-value impulse cart": dict(
        has_history=True, prior_cart_sessions=4, prior_purchases=2, prior_completed_sessions=4,
        prior_converted_cart_sessions=2, days_since_last_purchase=20.0, days_since_last_session=5.0, elapsed=15,
        cart_brand="lg", cart_sub_category="video", cart_main_category="electronics", cart_price=850.0,
        views_of_carted_product=1, views_before_cart=1, unique_products_viewed=1, unique_brands_viewed=1,
        unique_categories_viewed=1, viewed_price_min=850.0, viewed_price_max=850.0, viewed_price_mean=850.0,
        viewed_price_std=0.0, day_of_week=6, hour_of_day=20,
    ),
}
PERSONA_ICONS = {
    "Loyal repeat buyer": ":material/loyalty:",
    "First-time cold-start visitor": ":material/person_add:",
    "Hesitant window shopper": ":material/hourglass_top:",
    "High-value impulse cart": ":material/bolt:",
}
PERSONA_LABELS = {
    "Loyal repeat buyer": "Repeat buyer",
    "First-time cold-start visitor": "First-time visitor",
    "Hesitant window shopper": "Window shopper",
    "High-value impulse cart": "Impulse cart",
}


def apply_persona(name, defaults):
    values = {**base_inputs(defaults), **PERSONAS[name]}
    for key, value in values.items():
        st.session_state[f"sim_{key}"] = value
    st.session_state["sim_persona"] = name


def sync_main_category(category_map):
    sub = st.session_state["sim_cart_sub_category"]
    if sub in category_map:
        st.session_state["sim_cart_main_category"] = category_map[sub]


def init_simulator(defaults):
    if "sim_persona" not in st.session_state:
        apply_persona("Loyal repeat buyer", defaults)


def explain_row(explainer, row):
    with warnings.catch_warnings():
        # shap notes that LightGBM binary output is now a list; handled just below.
        warnings.filterwarnings("ignore", message="LightGBM binary classifier", category=UserWarning)
        values = explainer.shap_values(row)
    if isinstance(values, list) and len(values) == 2:
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1]
    values = values.reshape(-1)
    base = np.asarray(explainer.expected_value).reshape(-1)
    return values, float(base[-1])


def display_value(name, value):
    if isinstance(value, str):
        return value
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "missing"
    if name == "day_of_week":
        return core.DAY_NAMES[int(value)]
    if name == "prior_cart_conversion_rate":
        return f"{value:.0%}"
    if name in ("cart_price", "viewed_price_min", "viewed_price_max", "viewed_price_mean", "viewed_price_std"):
        return f"${value:,.0f}"
    if float(value).is_integer():
        return f"{int(value):,}"
    return f"{value:,.2f}"


# ---------------------------------------------------------------- header
metadata = load_metadata()
handoffs = load_handoffs()
defaults = load_defaults()
baseline_rate = load_baseline()
frozen = metadata.get("thresholds", {}).get("lightgbm", FROZEN_DEFAULT)
p4 = handoffs[4].get("models", {})
lgb4, base4 = p4.get("lightgbm", {}), p4.get("baseline", {})
april_rate = handoffs[4].get("test_split", {}).get("positive_class_rate", 0.5093)
april_rows = handoffs[4].get("test_split", {}).get("rows", 1_745_867)
march_rate = handoffs[2].get("monthly_conversion_rates", {}).get("2020-03", {}).get("positive_class_rate", 0.6100)
frozen_cm = handoffs[4].get("lightgbm_confusion_matrices", {}).get("at_frozen_threshold", {})
frozen_fpr = (frozen_cm["fp"] / (frozen_cm["fp"] + frozen_cm["tn"])
              if frozen_cm.get("fp") is not None and frozen_cm.get("tn") is not None
              and frozen_cm["fp"] + frozen_cm["tn"] else None)

st.title("Cart-to-purchase predictor")
st.caption(
    "At the first cart (t₀), estimate whether the same shopper makes any purchase within 24 hours, "
    "including in a later session. REES46 clickstream, Oct 2019 – Apr 2020."
)

raw_rows = handoffs[1].get("totals", {}).get("raw_rows")
cart_rows = handoffs[2].get("sanity_checks", {}).get("rows")
ap, auc, lift = lgb4.get("average_precision"), lgb4.get("roc_auc"), lgb4.get("lift_at_top_10_percent")

sim_tab, lab_tab, audit_tab = st.tabs([
    ":material/touch_app: Demo",
    ":material/tune: Thresholds",
    ":material/fact_check: Evidence",
])


# ---------------------------------------------------------------- tab 1
@st.fragment
def simulator():
    init_simulator(defaults)
    booster, explainer, lr = load_models()
    vocab = metadata["categorical_vocabularies"]
    category_map = defaults.get("sub_to_main_category", {})

    st.markdown("**Pick a shopper to see their purchase estimate.**")
    with st.grid(4, min_column_width=132, gap="xsmall"):
        for name in PERSONAS:
            st.button(
                PERSONA_LABELS[name], key=f"persona_{name}", icon=PERSONA_ICONS[name],
                type="primary" if st.session_state.get("sim_persona") == name else "secondary",
                on_click=apply_persona, args=(name, defaults), width="stretch", wrap=True,
            )

    prediction = st.container(gap="xsmall")
    with st.expander("Customize this cart", icon=":material/settings:"):
        has_history = st.toggle("Returning shopper (has completed earlier sessions)", key="sim_has_history")
        if has_history:
            with st.container(border=True):
                st.markdown(":material/history: **Shopper history** (sessions that ended before this session began)")
                st.number_input(
                    "Prior cart sessions", 0, 2000, step=1, key="sim_prior_cart_sessions", persist_state="page",
                    help="Enter zero if the shopper had no eligible earlier cart sessions. "
                         "The conversion rate uses the prior converted cart count in Advanced session context.",
                )
                c1, c2, c3 = st.columns(3)
                c1.number_input("Prior purchases", 0, 500, step=1, key="sim_prior_purchases", persist_state="page")
                c2.number_input("Prior sessions", 1, 2000, step=1, key="sim_prior_completed_sessions", persist_state="page")
                c3.number_input(
                    "Days since last purchase", 0.0, 200.0, step=1.0, key="sim_days_since_last_purchase",
                    persist_state="page", disabled=st.session_state["sim_prior_purchases"] == 0,
                )
        with st.container(border=True):
            st.markdown(":material/shopping_cart: **This cart**")
            c1, c2 = st.columns(2)
            c1.selectbox("Brand", vocab["cart_brand"], key="sim_cart_brand")
            c2.selectbox(
                "Sub-category", vocab["cart_sub_category"], key="sim_cart_sub_category",
                on_change=sync_main_category, args=(category_map,),
            )
            c1, c2 = st.columns(2)
            c1.number_input(
                "Cart price ($)", 0.0, 5000.0, step=10.0, key="sim_cart_price",
                help="Enter zero to simulate an invalid price. The model receives a missing price and an invalid-price flag.",
            )
            c2.number_input("Views of carted product", 0, 100, step=1, key="sim_views_of_carted_product")
            st.slider("Seconds from session start to first cart", 0, 1800, step=5, key="sim_elapsed")
            st.segmented_control(
                "Day of week", list(range(7)), format_func=lambda d: core.DAY_NAMES[d],
                key="sim_day_of_week", required=True, width="stretch",
            )
            st.slider("Hour of day (UTC)", 0, 23, key="sim_hour_of_day")

        with st.expander("Advanced session context", icon=":material/settings:"):
            if has_history:
                c1, c2 = st.columns(2)
                c1.number_input("Prior converted cart sessions", 0, 2000, step=1,
                                key="sim_prior_converted_cart_sessions", persist_state="page",
                                help="Eligible earlier cart sessions with a purchase in the same session at or after first cart.")
                c2.number_input("Days since last session", 0.0, 200.0, step=0.5,
                                key="sim_days_since_last_session", persist_state="page")
            c1, c2 = st.columns(2)
            c1.number_input("Views before cart", 0, 500, step=1, key="sim_views_before_cart")
            c2.number_input("Unique products viewed", 0, 500, step=1, key="sim_unique_products_viewed")
            c1, c2 = st.columns(2)
            c1.number_input("Unique brands viewed", 0, 500, step=1, key="sim_unique_brands_viewed")
            c2.number_input("Unique categories viewed", 0, 500, step=1, key="sim_unique_categories_viewed")
            st.selectbox("Main category", vocab["cart_main_category"], key="sim_cart_main_category",
                         help="Set automatically from the sub-category; override if needed.")
            c1, c2 = st.columns(2)
            c1.number_input("Min viewed price ($)", 0.0, 10000.0, step=10.0, key="sim_viewed_price_min")
            c2.number_input("Max viewed price ($)", 0.0, 10000.0, step=10.0, key="sim_viewed_price_max")
            c1, c2 = st.columns(2)
            c1.number_input("Mean viewed price ($)", 0.0, 10000.0, step=10.0, key="sim_viewed_price_mean")
            c2.number_input("Viewed price SD ($)", 0.0, 5000.0, step=5.0, key="sim_viewed_price_std")
            st.caption("Presets are illustrative. The score uses a consistent set of browsing and history counts.")

    s = {key[4:]: value for key, value in st.session_state.items() if str(key).startswith("sim_")}
    raw = {
        "has_history": has_history,
        "elapsed_seconds_to_first_cart": s["elapsed"],
        **{k: s[k] for k in (
            "cart_brand", "cart_sub_category",
            "cart_main_category", "cart_price", "views_of_carted_product", "views_before_cart",
            "unique_products_viewed", "unique_brands_viewed", "unique_categories_viewed", "viewed_price_min",
            "viewed_price_max", "viewed_price_mean", "viewed_price_std", "day_of_week", "hour_of_day",
        )},
    }
    if has_history:
        raw.update({k: s[k] for k in (
            "prior_purchases", "prior_completed_sessions", "prior_cart_sessions", "prior_converted_cart_sessions",
            "days_since_last_purchase", "days_since_last_session",
        )})
    row, notes = core.build_feature_row(raw, metadata)
    p_lgb = float(core.score_lightgbm(booster, row, metadata)[0])
    p_lr = float(core.score_logistic(lr[0], lr[1], row)[0]) if lr else None
    shap_values, base_value = explain_row(explainer, row)
    feature_order = metadata["feature_order"]
    ranked = np.argsort(-np.abs(shap_values))
    top_up = next((PRETTY[feature_order[i]] for i in ranked[:10] if shap_values[i] > 0), None)
    top_down = next((PRETTY[feature_order[i]] for i in ranked[:10] if shap_values[i] < 0), None)

    with prediction:
        if notes:
            st.info("\n\n".join(notes), title="Input adjustments applied before scoring", icon=":material/info:")

        st.metric(
            "Purchase within 24 hours", f"{p_lgb:.1%}",
            f"{(p_lgb - april_rate) * 100:+.1f} pts vs. April average ({april_rate:.1%})", border=True,
            help=f"Estimate from the primary LightGBM model, compared with the share of all {april_rows:,} "
                 "April holdout carts that converted.",
        )
        if p_lgb >= HIGH_SCORE_CUTOFF:
            band = "Higher purchase score"
            band_range = f"At or above {HIGH_SCORE_CUTOFF:.0%}."
        elif p_lgb >= frozen:
            band = "Middle purchase score"
            band_range = f"At or above the frozen {frozen:.0%} cutoff and below {HIGH_SCORE_CUTOFF:.0%}."
        else:
            band = "Lower purchase score"
            band_range = f"Below the frozen {frozen:.0%} cutoff."
        st.info(
            f"{band_range} Score bands are illustrative. Measuring reminder or discount effects would require an experiment.",
            title=band, icon=":material/insights:",
        )

        top3 = ranked[:3]
        st.plotly_chart(
            style(shap_bar(shap_values, row, feature_order, top3, "Top 3 reasons for this estimate",
                           "Teal pushes the estimate up, coral pushes it down", show_values=False), 220),
            key="shap_top3", config={"displayModeBar": False},
            alt="Top 3 drivers of this estimate: " + "; ".join(
                f"{PRETTY[feature_order[i]]} {'raises' if shap_values[i] > 0 else 'lowers'} it" for i in top3
            ),
        )
        if top_up and top_down:
            st.caption(f"In this prediction, {top_up.lower()} pushed the score up most and {top_down.lower()} pushed it down most.")
        elif top_up:
            st.caption(f"In this prediction, {top_up.lower()} pushed the score up most.")
        elif top_down:
            st.caption(f"In this prediction, {top_down.lower()} pushed the score down most.")

    with st.expander("Top 10 drivers and model comparison", icon=":material/analytics:"):
        cards = st.columns(2)
        cards[0].metric(
            "Logistic regression", f"{p_lr:.1%}" if p_lr is not None else "n/a",
            f"{(p_lr - april_rate) * 100:+.1f} pts vs. April average" if p_lr is not None else "Model file not deployed",
            delta_color="normal" if p_lr is not None else "off", border=True, height="stretch",
        )
        cards[1].metric(
            "Training base rate", f"{baseline_rate:.1%}", "Nov–Feb conversion prior",
            delta_color="off", delta_arrow="off", border=True, height="stretch",
        )

        fig = go.Figure()
        for x0, x1, color in ((0, frozen, CORAL), (frozen, HIGH_SCORE_CUTOFF, AMBER), (HIGH_SCORE_CUTOFF, 1, TEAL)):
            fig.add_vrect(x0=x0, x1=x1, fillcolor=color, opacity=0.10, line_width=0, layer="below")
        names = ["LightGBM"] + (["Logistic regression"] if p_lr is not None else [])
        probs = [p_lgb] + ([p_lr] if p_lr is not None else [])
        fig.add_bar(
            x=probs, y=names, orientation="h", marker_color=[TEAL, BLUE][: len(probs)],
            text=[f"{p:.1%}" for p in probs], textposition="outside", cliponaxis=False,
            hovertemplate="%{y}: %{x:.2%}<extra></extra>", width=0.5,
        )
        fig.add_vline(x=frozen, line_dash="dash", line_color=AMBER,
                      annotation_text=f"Frozen threshold {frozen:.2f}", annotation_position="top")
        fig.add_vline(x=0.5, line_dash="dot", line_color=MUTED,
                      annotation_text="Reference 0.50", annotation_position="bottom")
        fig.update_xaxes(range=[0, 1], tickformat=".0%", title=None)
        fig.update_yaxes(autorange="reversed", title=None)
        fig.update_layout(showlegend=False)
        st.plotly_chart(
            style(fig, 190), key="prob_bar", config={"displayModeBar": False},
            alt=f"LightGBM purchase probability {p_lgb:.0%} against the {frozen:.2f} frozen threshold",
        )

        shap_fig = shap_bar(
            shap_values, row, feature_order, ranked[:10], "Why this prediction? Top 10 SHAP drivers",
            "Contribution to log-odds of purchase (teal ↑ raises, coral ↓ lowers)",
        )
        st.plotly_chart(
            style(shap_fig, 400), key="shap_bar", config={"displayModeBar": False},
            alt=f"SHAP drivers: {top_up or 'nothing'} raises purchase odds most; {top_down or 'nothing'} lowers them most",
        )
        st.caption(
            f"Reference log-odds {base_value:+.2f} + feature contributions {shap_values.sum():+.2f} "
            f"= {base_value + shap_values.sum():+.2f} → {p_lgb:.1%}. Computed live with TreeExplainer on this exact row. "
            + LOG_ODDS_NOTE
            + f" The reference ({1 / (1 + np.exp(-base_value)):.1%}) is the model's average log-odds over its "
            f"Nov–Feb training carts, so it differs from the {baseline_rate:.1%} training conversion rate "
            f"and April's {april_rate:.1%}."
        )


with sim_tab:
    simulator()


# ---------------------------------------------------------------- tab 2
def set_threshold(value):
    st.session_state["lab_threshold"] = value


def set_sample_f1_threshold():
    st.session_state["lab_threshold"] = segment_summary(st.session_state["lab_segment"])["sample_f1_threshold"]


@st.fragment
def threshold_lab():
    if load_sample() is None:
        st.info(
            "Run `python prepare_app_data.py` from the project root to score the April test split "
            "and create `app_data/april_scored_sample.parquet`, then refresh this page.",
            title="Scored April sample not found", icon=":material/dataset:",
        )
        return
    st.session_state.setdefault("lab_threshold", frozen)
    st.session_state.setdefault("lab_segment", "All April shoppers")

    frozen_recall = lgb4.get("at_frozen_threshold", {}).get("recall")
    if frozen_recall is not None and frozen_fpr is not None:
        st.markdown(
            f"**In plain terms:** at the frozen {frozen:.2f} cutoff, the model catches {frozen_recall:.0%} of "
            f"April buyers but also flags about {round(10 * frozen_fpr)} in 10 non-buyers as likely buyers."
        )
    st.markdown(
        f"LightGBM's **{frozen:.2f}** cutoff was selected in March and frozen for the April holdout. "
        f"Conversion fell from **{march_rate:.1%}** to **{april_rate:.1%}**. At the frozen cutoff, most April "
        "abandoners scored as buyers. The lab explores a stratified 50,000-cart April sample. "
        "It selects the best F1 cutoff for each segment on the same sample it uses to display performance."
    )
    segment = st.segmented_control("Traffic segment", list(SEGMENTS), key="lab_segment", required=True)
    summary = segment_summary(segment)
    sample_f1_threshold = summary["sample_f1_threshold"]

    st.slider("Decision threshold (predict buyer if probability ≥ threshold)", 0.05, 0.95,
              step=0.01, key="lab_threshold")
    with st.container(horizontal=True):
        st.button(f"Frozen March-optimal ({frozen:.2f})", icon=":material/ac_unit:",
                  key="lab_use_frozen", on_click=set_threshold, args=(frozen,))
        st.button("Default (0.50)", icon=":material/balance:",
                  key="lab_use_default", on_click=set_threshold, args=(0.5,))
        st.button(
            f"Best F1 ({sample_f1_threshold:.2f}): in-sample, for illustration", icon=":material/science:",
            key="lab_use_sample_f1", on_click=set_sample_f1_threshold,
            help=f"Picked on the same April sample it is scored on, so it flatters the result. The model's "
                 f"real cutoff ({frozen:.2f}) was frozen in March. F1 is also a weak guide here: with about "
                 "half of carts converting, it rewards flagging most carts as buyers.",
        )
    threshold = st.session_state["lab_threshold"]

    target, prob = summary["target"], summary["prob"]
    counts = core.threshold_confusion(target, prob, threshold)
    current = core.confusion_scores(counts)
    reference = core.confusion_scores(core.threshold_confusion(target, prob, frozen))

    # Grids reflow two-up on phones instead of stacking every card in one column.
    seg = st.grid(4, min_column_width=150, gap="small")
    seg.metric("Segment carts (sample)", f"{summary['rows']:,}",
               f"{summary['conversion']:.1%} converted", delta_color="off", delta_arrow="off",
               border=True, height="stretch")
    seg.metric("Segment ROC-AUC", f"{summary['auc']:.3f}", f"{summary['auc'] - 0.5:+.3f} vs. random",
               border=True, height="stretch")
    seg.metric("Segment avg. precision", f"{summary['ap']:.3f}",
               f"{summary['ap'] - summary['conversion']:+.3f} vs. base rate", border=True, height="stretch",
               help=AP_HELP)
    seg.metric("Best F1 cutoff on this sample", f"{sample_f1_threshold:.2f}",
               f"{sample_f1_threshold - frozen:+.2f} vs. frozen {frozen:.2f}",
               delta_color="off", border=True, height="stretch")

    st.subheader(f"April sample results at {threshold:.2f}")
    st.caption(
        f"Estimated on {summary['rows']:,} sampled April carts, so these differ slightly from the official "
        "full-April figures on the Evidence tab."
    )
    results = st.grid(4, min_column_width=150, gap="small")
    for key, label, inverse in (
        ("precision", "Precision", False), ("recall", "Recall", False),
        ("f1", "F1 score", False), ("fpr", "False positive rate", True),
    ):
        if key == "precision" and counts["tp"] + counts["fp"] == 0:
            results.metric(label, "N/A", "No carts flagged as buyers", delta_color="off", delta_arrow="off",
                           border=True, height="stretch")
            continue
        results.metric(
            label, f"{current[key]:.1%}", f"{(current[key] - reference[key]) * 100:+.1f} pts vs. {frozen:.2f}",
            delta_color="inverse" if inverse else "normal", border=True, height="stretch",
        )

    left, right = st.columns(2)
    with left:
        z = [[counts["tp"], counts["fn"]], [counts["fp"], counts["tn"]]]
        rows_total = [sum(r) for r in z]
        pct = [[v / t if t else 0 for v in r] for r, t in zip(z, rows_total)]
        text = [[f"{v:,}<br>{p:.1%} of row" for v, p in zip(r, pr)] for r, pr in zip(z, pct)]
        heat = go.Figure(go.Heatmap(
            z=pct, x=["Predicted buyer", "Predicted abandoner"], y=["Actual buyer", "Actual abandoner"],
            text=text, texttemplate="%{text}", textfont_size=15, zmin=0, zmax=1, showscale=False,
            hovertemplate="%{y} → %{x}<br>%{text}<extra></extra>",
        ))
        heat.update_yaxes(autorange="reversed")
        heat.update_layout(title=dict(text="Confusion matrix (counts and row %)", x=0, font_size=15))
        st.plotly_chart(
            style(heat, 380), key="lab_confusion", config={"displayModeBar": False},
            alt=f"At {threshold:.2f}, {pct[0][0]:.0%} of buyers and {pct[1][1]:.0%} of abandoners are classified correctly",
        )
    with right:
        hist = summary["hist"]
        dist = go.Figure()
        dist.add_bar(x=hist["center"], y=hist["buyers"], name="Buyers", marker_color=TEAL, opacity=0.7,
                     hovertemplate="Score %{x:.2f}: %{y:,} buyers<extra></extra>")
        dist.add_bar(x=hist["center"], y=hist["abandoners"], name="Abandoners", marker_color=CORAL, opacity=0.7,
                     hovertemplate="Score %{x:.2f}: %{y:,} abandoners<extra></extra>")
        dist.add_vline(x=threshold, line_color="#F1F5F9", line_width=2,
                       annotation_text=f"Threshold {threshold:.2f}", annotation_position="top right")
        if abs(threshold - frozen) > 1e-9:
            dist.add_vline(x=frozen, line_dash="dash", line_color=AMBER,
                           annotation_text=f"Frozen {frozen:.2f}", annotation_position="top left")
        dist.update_layout(barmode="overlay", bargap=0.02,
                           title=dict(text="LightGBM score distribution", x=0, font_size=15))
        dist.update_xaxes(range=[0, 1], title="Predicted purchase probability", tickformat=".0%")
        dist.update_yaxes(title="Carts")
        st.plotly_chart(
            style(dist, 380), key="lab_hist", config={"displayModeBar": False},
            alt="Buyer and abandoner score distributions overlap heavily; buyers skew toward higher scores",
        )

    with st.container(border=True):
        st.subheader("Illustrative intervention profit")
        st.caption(
            "Every contacted cart incurs the intervention cost. Among contacted carts that would otherwise be "
            "followed by no purchase, the assumed recovery rate determines how many earn the order profit. "
            "Targeting contacts carts scored below the selected cutoff."
        )
        c1, c2, c3 = st.columns(3)
        profit = c1.slider("Average order profit ($)", 5, 200, 35, step=5, key="roi_profit")
        cost = c2.slider("Coupon / reminder cost per cart ($)", 0.0, 20.0, 2.5, step=0.5, key="roi_cost")
        lift_pct = c3.slider("Assumed recovery rate among contacted abandoners (%)", 1, 50, 12, key="roi_lift")
        lift_rate = lift_pct / 100

        curve = summary["curve"]
        n = summary["rows"]
        targeted = core.targeted_profit_per_1000(curve["tn"], curve["fn"], n, profit, cost, lift_rate)
        abandoners = int((target == 0).sum())
        blanket = core.blanket_profit_per_1000(abandoners, n, profit, cost, lift_rate)
        targeted_profit = core.targeted_profit_per_1000(counts["tn"], counts["fn"], n, profit, cost, lift_rate)
        best_idx = int(targeted.idxmax())
        best_profit, best_option = max(
            ((0.0, "No intervention"),
             (targeted.iat[best_idx], f"Target below {GRID[best_idx]:.2f}"),
             (blanket, "Blanket intervention")),
            key=lambda option: option[0],
        )
        history_flag = SEGMENTS[segment]
        population_rows = (
            april_rows if history_flag is None else defaults.get("source_rows_by_has_history", {}).get(str(history_flag))
        )
        blanket_projection = None
        if population_rows is not None:
            scaled_profit = format_rough_dollars(blanket * population_rows / 1000)
            blanket_projection = f"≈ {scaled_profit} across {population_rows:,} April carts in this segment"

        st.caption("Net profit per 1,000 carts in the selected segment, compared with $0 for no intervention.")
        st.caption(
            ":material/info: These results assume the same recovery rate at every score. The model predicts who "
            "will buy, not who will respond to an offer, so choosing whom to target needs an uplift experiment."
        )
        m = st.grid(3, min_column_width=150, gap="small")
        m.metric("Blanket: everyone gets it", format_dollars(blanket), blanket_projection,
                 delta_color="off", delta_arrow="off", border=True, height="stretch")
        m.metric(f"Targeted below {threshold:.2f}", format_dollars(targeted_profit),
                 f"{format_signed_dollars(targeted_profit - blanket)} vs. blanket per 1,000 carts",
                 border=True, height="stretch")
        m.metric("Best simulated option", best_option, f"{format_dollars(best_profit)} per 1,000 carts",
                 delta_color="off", delta_arrow="off", border=True, height="stretch")

        roi = go.Figure()
        roi.add_scatter(x=GRID, y=targeted, mode="lines", name="Targeted (prob < threshold)", line_color=TEAL,
                        hovertemplate="Threshold %{x:.2f}: $%{y:,.0f} per 1,000 carts<extra></extra>")
        roi.add_hline(y=blanket, line_dash="dash", line_color=CORAL, annotation_text="Blanket",
                      annotation_position="bottom left")
        roi.add_hline(y=0, line_color=MUTED, line_width=1, annotation_text="No intervention", annotation_position="top right")
        roi.add_vline(x=threshold, line_color="#F1F5F9", line_width=1)
        roi.update_xaxes(title="Targeting threshold", range=[0.05, 0.95])
        roi.update_yaxes(title="Net profit per 1,000 carts ($)")
        st.plotly_chart(
            style(roi, 300), key="lab_roi", config={"displayModeBar": False},
            alt=f"Best simulated option is {best_option.lower()} at {format_dollars(best_profit)} per 1,000 carts. "
                f"Blanket intervention yields {format_dollars(blanket)} and no intervention yields $0.",
        )


with lab_tab:
    threshold_lab()


# ---------------------------------------------------------------- tab 3
with audit_tab:
    kpi = st.grid(4, min_column_width=210, gap="small")
    kpi.metric(
        "Events audited",
        f"{raw_rows / 1e6:.1f}M" if raw_rows else "411.7M",
        f"{cart_rows / 1e6:.2f}M cart sessions modeled" if cart_rows else "9.97M cart sessions modeled",
        delta_color="off", delta_arrow="off", border=True,
    )
    kpi.metric(
        "April average precision",
        f"{ap:.3f}" if ap else "—",
        f"{ap - base4.get('average_precision', april_rate):+.3f} vs. base rate" if ap else None,
        border=True, help=AP_HELP,
    )
    kpi.metric(
        "April ROC-AUC",
        f"{auc:.3f}" if auc else "—",
        f"{auc - 0.5:+.3f} vs. random ranking" if auc else None,
        border=True,
    )
    kpi.metric(
        "Top-10% lift",
        f"{lift:.2f}×" if lift else "—",
        f"≈{lift * april_rate:.1%} of top-scored carts convert" if lift else None,
        delta_arrow="off", border=True,
    )

    p1, p2, p3 = handoffs[1], handoffs[2], handoffs[3]
    audit = p1.get("session_audit", {})
    months = p1.get("months", {})

    def cart_view_rate(month):
        counts = months.get(month, {}).get("retained_event_type_counts", {})
        return counts["cart"] / counts["view"] if counts.get("view") else None

    oct_rate, nov_rate = cart_view_rate("2019-Oct"), cart_view_rate("2019-Nov")
    buffers = p2.get("exclusions", {}).get("final_24h_buffer_cart_sessions", {})
    checks = {k: v for k, v in p2.get("sanity_checks", {}).items() if k != "rows"}
    splits = p2.get("splits", {})

    st.subheader("Four-phase pipeline")
    phases = st.columns(4, border=True)
    with phases[0]:
        st.markdown(":material/search: **Phase 1 · Audit**")
        st.metric("Raw events audited", f"{p1.get('totals', {}).get('raw_rows', 0) / 1e6:.1f}M" if p1 else "411.7M")
        if p1:
            st.markdown(
                f"- {p1['totals']['exact_duplicate_rows']:,} exact duplicates removed\n"
                f"- {audit.get('other_session_purchase_rate', 0):.1%} of observed same-session abandonments were "
                "followed by a purchase by the same shopper in another session within 24 h\n"
                + (f"- October cart-to-view rate {oct_rate:.1%} vs. {nov_rate:.1%} in November → "
                   "October used only as a history warm-up" if oct_rate and nov_rate else "")
            )
        else:
            st.caption("phase_1.json is not deployed with this copy of the app.")
    with phases[1]:
        st.markdown(":material/build: **Phase 2 · Features at t₀**")
        st.metric("Cart sessions modeled", f"{p2.get('sanity_checks', {}).get('rows', 9967604) / 1e6:.2f}M")
        if p2:
            st.markdown(
                "- 28 features available at the first cart (t₀), with history from sessions that ended before "
                "the current session began\n"
                f"- 24 h buffer at every split boundary ({sum(buffers.values()):,} carts held out)\n"
                f"- {sum(checks.values())} violations across {len(checks)} data sanity checks"
            )
        else:
            st.caption("phase_2.json is not deployed with this copy of the app.")
    with phases[2]:
        st.markdown(":material/model_training: **Phase 3 · Train & tune**")
        val_ap = p3.get("models", {}).get("lightgbm", {}).get("validation", {}).get("average_precision")
        st.metric("March validation AP", f"{val_ap:.3f}" if val_ap else "—")
        if p3:
            st.markdown(
                f"- Train Nov–Feb ({splits.get('train', {}).get('rows', 0) / 1e6:.2f}M carts), "
                f"validate March ({splits.get('val', {}).get('rows', 0) / 1e6:.2f}M)\n"
                f"- Model chosen by validation AP; LightGBM threshold frozen at March-optimal F1 ({frozen:.2f})\n"
                f"- Peak RAM {p3.get('process_rss_gib', {}).get('peak', 0):.2f} GiB"
            )
        else:
            st.caption("phase_3.json is not deployed with this copy of the app.")
    with phases[3]:
        st.markdown(":material/verified: **Phase 4 · April holdout**")
        st.metric("April average precision", f"{ap:.3f}" if ap else "—")
        st.markdown(
            f"- {april_rows:,} holdout carts evaluated with models and cutoffs frozen before April\n"
            f"- Conversion fell to {april_rate:.1%} from March's {march_rate:.1%}\n"
            f"- Peak RAM {handoffs[4].get('peak_rss_gib', 0.815):.2f} GiB"
        )

    st.subheader("Official full-April results")
    labels = {"baseline": "Training base rate", "logistic_regression": "Logistic regression", "lightgbm": "LightGBM"}
    val_models = p3.get("models", {})
    table = pd.DataFrame([
        {
            "Model": labels[name],
            "March val. AP": val_models.get(name, {}).get("validation", {}).get("average_precision"),
            "April AP": m.get("average_precision"),
            "April ROC-AUC": m.get("roc_auc"),
            "Brier score": m.get("brier_score"),
            "Lift @ top 10%": m.get("lift_at_top_10_percent"),
            "Frozen threshold": m.get("at_frozen_threshold", {}).get("threshold"),
            "Precision": m.get("at_frozen_threshold", {}).get("precision"),
            "Recall": m.get("at_frozen_threshold", {}).get("recall"),
            "F1": m.get("at_frozen_threshold", {}).get("f1"),
        }
        for name, m in p4.items()
    ])
    st.dataframe(
        table, hide_index=True,
        column_config={
            **{c: st.column_config.NumberColumn(c, format="%.3f") for c in
               ("April ROC-AUC", "Precision", "Recall", "F1")},
            **{c: st.column_config.NumberColumn(c, format="%.3f", help=AP_HELP) for c in ("March val. AP", "April AP")},
            "Brier score": st.column_config.NumberColumn(format="%.3f", help=BRIER_HELP),
            "Lift @ top 10%": st.column_config.NumberColumn(format="%.2f×"),
            "Frozen threshold": st.column_config.NumberColumn(format="%.2f"),
        },
        alt="LightGBM leads every April ranking metric; all models lose AP from March to April",
    )
    march_auc = val_models.get("lightgbm", {}).get("validation", {}).get("roc_auc")
    ranking_change = (
        f" LightGBM ROC-AUC moved from {march_auc:.3f} in March to {auc:.3f} in April."
        if march_auc is not None and auc is not None else ""
    )
    st.caption(
        f"Precision, recall and F1 use each model's frozen cutoff on all {april_rows:,} April carts. "
        f"March validation AP is shown for comparison.{ranking_change}"
    )
    st.caption(f"{AP_HELP} {BRIER_HELP}")

    # Every number below is read from the phase 2 and phase 4 handoffs, so captions track the latest run.
    lgb_frozen, base_frozen = lgb4.get("at_frozen_threshold", {}), base4.get("at_frozen_threshold", {})
    comparison = "LightGBM leads the base rate and logistic regression on average precision, ROC-AUC and top-10% lift"
    if "f1" in lgb_frozen and "f1" in base_frozen:
        comparison += (f"; F1 at the frozen threshold is {lgb_frozen['f1']:.3f} vs. {base_frozen['f1']:.3f} "
                       "for the base rate after the April shift.")
    else:
        comparison += "."
    pr_text = f"LightGBM's precision stays above logistic regression and the {april_rate:.1%} base rate across recall levels"
    pr_point = lgb4.get("precision_at_recall_0_20")
    pr_text += (f", reaching {pr_point['precision']:.1%} precision at {pr_point['recall']:.1%} recall."
                if pr_point else ".")
    if "recall" in lgb_frozen and frozen_fpr is not None:
        confusion_text = (
            f"At the frozen {lgb_frozen['threshold']:.2f} threshold LightGBM catches {lgb_frozen['recall']:.1%} of buyers "
            f"but flags {frozen_fpr:.1%} of abandoners as buyers: the observed trade-off on the full April holdout."
        )
        confusion_alt = (f"Frozen threshold catches {lgb_frozen['recall']:.0%} of buyers "
                         f"and misclassifies {frozen_fpr:.0%} of abandoners")
    else:
        confusion_text = confusion_alt = "LightGBM confusion matrix at the frozen threshold on the April holdout"
    monthly_rates = [m["positive_class_rate"] for m in handoffs[2].get("monthly_conversion_rates", {}).values()]
    gap_points = (april_rate - march_rate) * 100
    drift_text = (f"Monthly conversion swung from {min(monthly_rates):.1%} to {max(monthly_rates):.1%}; " if monthly_rates
                  else "") + (f"the test month ({april_rate:.1%}) sits {abs(gap_points):.0f} points "
                              f"{'below' if gap_points < 0 else 'above'} validation ({march_rate:.1%}).")
    drift_alt = (f"Conversion was {march_rate:.0%} in March validation and {april_rate:.0%} in the April test month")

    figures = [
        ("01_model_comparison.png", comparison, "LightGBM beats both baselines on April ranking metrics"),
        ("02_pr_curve.png", pr_text,
         "LightGBM precision-recall curve sits above logistic regression and the base rate"),
        ("03_confusion_matrix.png", confusion_text, confusion_alt),
        ("04_monthly_conversion_drift.png", drift_text[0].upper() + drift_text[1:], drift_alt),
        ("05_shap_summary.png",
         "Prior cart conversion, prior purchases and prior sessions have the highest mean absolute SHAP values. "
         "Longer times to first cart tend to contribute to lower model scores.",
         "Shopper history features have the largest average contributions to LightGBM scores"),
    ]
    with st.expander("Evaluation gallery", icon=":material/collections:"):
        gallery = st.grid(2, min_column_width=320, gap="small")
        for file, caption, alt in figures:
            path = core.FIGURE_DIR / file
            if path.exists():
                with gallery.cell(), st.container(border=True, gap="xsmall", height="stretch"):
                    st.image(str(path), caption=caption, alt=alt, width="stretch")
