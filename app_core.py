"""Streamlit-free logic shared by prepare_app_data.py and app.py.

Feature alignment and the logistic-regression matrix mirror 03_train_models.py and
04_evaluate_models.py exactly, so live scores match the published evaluation.
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parent
HANDOFF_DIR = ROOT / "outputs" / "handoffs"
FIGURE_DIR = ROOT / "outputs" / "figures"
APP_DATA_DIR = ROOT / "app_data"
SAMPLE_PATH = APP_DATA_DIR / "april_scored_sample.parquet"
MEDIANS_PATH = APP_DATA_DIR / "sample_medians.json"
TEST_PATH = ROOT / "data" / "features" / "test.parquet"

SAMPLE_COLUMNS = ["target", "prob_lgb", "prob_lr", "has_history", "cart_main_category", "cart_price"]
DAY_NAMES = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]  # 0 = Sunday, per Phase 2
# Threshold lab grid; per-segment best-F1 cutoffs are chosen from it.
LAB_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)


def read_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def resolve_model_dir():
    """The model directory of the most recent full training run, as recorded by 03_train_models.py."""
    handoff = HANDOFF_DIR / "phase_3.json"
    if not handoff.is_file():
        raise FileNotFoundError(f"Missing {handoff}; run 03_train_models.py to train and record a model.")
    path = read_json(handoff).get("artifacts", {}).get("metadata", {}).get("path")
    if not path:
        raise FileNotFoundError(f"{handoff} names no model artifacts; run 03_train_models.py to train and record a model.")
    model_dir = (ROOT / path).parent
    if not model_dir.is_dir():
        raise FileNotFoundError(
            f"Model directory {model_dir} named in {handoff} does not exist; run 03_train_models.py to recreate it."
        )
    return model_dir


MODEL_DIR = resolve_model_dir()


def load_metadata():
    return read_json(MODEL_DIR / "metadata.json")


def align_frame(frame, metadata):
    """Cast to the frozen dtypes and vocabularies; unseen or missing categories become the fallback."""
    dtypes = metadata["feature_dtypes"]
    fallback = metadata["categorical_fallback"]
    aligned = {}
    for name in metadata["feature_order"]:
        if dtypes[name] == "category":
            categories = metadata["categorical_vocabularies"][name]
            values = frame[name].astype("object")
            values = values.where(values.isin(categories), fallback)
            aligned[name] = pd.Categorical(values, categories=categories)
        else:
            aligned[name] = frame[name].to_numpy().astype(dtypes[name])
    return pd.DataFrame(aligned, index=frame.index)


def numeric_csc(frame, names):
    # Copied from 03_train_models.py: NaNs stay explicit so the sparse imputer sees them.
    columns = [frame[name].to_numpy(copy=False) for name in names]
    indptr = np.empty(len(columns) + 1, dtype=np.int32)
    indptr[0] = 0
    np.cumsum([np.count_nonzero(column) for column in columns], out=indptr[1:])
    indices = np.empty(indptr[-1], dtype=np.int32)
    data = np.empty(indptr[-1], dtype=np.float32)
    for index, column in enumerate(columns):
        rows = np.flatnonzero(column)
        start, end = indptr[index:index + 2]
        indices[start:end] = rows
        data[start:end] = column[rows]
    return sparse.csc_matrix((data, indices, indptr), shape=(len(frame), len(names)))


def lr_matrix(frame, preprocessor):
    """The frozen preprocessor is a dict: a numeric imputer/scaler pipeline plus a one-hot encoder."""
    numeric_values = preprocessor["numeric"].transform(
        numeric_csc(frame, preprocessor["numeric_features"])
    )
    categorical_values = preprocessor["categorical"].transform(
        frame[preprocessor["categorical_features"]]
    )
    return sparse.hstack((numeric_values, categorical_values), format="csr")


def lightgbm_iterations(metadata):
    return metadata["hyperparameters"]["lightgbm"]["best_iteration"]


def score_lightgbm(booster, frame, metadata):
    return booster.predict(frame, num_iteration=lightgbm_iterations(metadata), validate_features=True)


def score_logistic(model, preprocessor, frame):
    return model.predict_proba(lr_matrix(frame, preprocessor))[:, 1]


def _clip(value, low, high):
    return min(max(value, low), high)


def build_feature_row(raw, metadata):
    """Build one coherent, model-ready row from simulator inputs.

    Returns (aligned single-row DataFrame, list of plain-language adjustments made).
    """
    r = dict(raw)
    notes = []

    # Calendar: 0 = Sunday ... 6 = Saturday.
    r["day_of_week"] = int(r["day_of_week"])
    r["hour_of_day"] = int(r["hour_of_day"])
    r["is_weekend"] = int(r["day_of_week"] in (0, 6))

    # As in Phase 1, a nonpositive cart price is missing and flagged as invalid.
    price = float(r["cart_price"])
    r["invalid_price_flag"] = int(price <= 0)
    r["cart_price"] = price if price > 0 and math.isfinite(price) else np.nan
    if r["invalid_price_flag"]:
        notes.append("Nonpositive cart price scored as missing with the invalid-price flag set.")
    r["elapsed_seconds_to_first_cart"] = max(float(r["elapsed_seconds_to_first_cart"]), 0.0)

    # Pre-cart browsing.
    carted_views = max(int(r["views_of_carted_product"]), 0)
    views = max(int(r["views_before_cart"]), 0)
    if carted_views > views:
        notes.append(f"Views before cart raised to {carted_views} to cover views of the carted product.")
        views = carted_views
    r["views_of_carted_product"], r["views_before_cart"] = carted_views, views
    # Only views can precede the first cart, so a session starts at the cart exactly when it has no
    # earlier views. Event times have 1-second resolution: in the data, any view means elapsed >= 1 s.
    if views == 0 and r["elapsed_seconds_to_first_cart"] > 0:
        notes.append("Seconds to first cart set to 0 because a session with no earlier views starts at the cart.")
        r["elapsed_seconds_to_first_cart"] = 0.0
    elif views > 0 and r["elapsed_seconds_to_first_cart"] < 1:
        notes.append("Seconds to first cart raised to 1 because earlier views mean the session began before the cart.")
        r["elapsed_seconds_to_first_cart"] = 1.0
    if views == 0:
        if any(r[name] for name in ("unique_products_viewed", "unique_brands_viewed", "unique_categories_viewed")):
            notes.append("Unique products, brands and categories set to zero because there were no views.")
        for name in ("unique_products_viewed", "unique_brands_viewed", "unique_categories_viewed"):
            r[name] = 0
        for name in ("viewed_price_min", "viewed_price_max", "viewed_price_mean", "viewed_price_std"):
            r[name] = np.nan
        r["cart_to_mean_viewed_price_ratio"] = np.nan
    else:
        min_products = 2 if 0 < carted_views < views else 1
        max_products = views - carted_views + int(carted_views > 0)
        products = _clip(int(r["unique_products_viewed"]), min_products, max_products)
        if products != int(r["unique_products_viewed"]):
            notes.append(f"Unique products viewed set to {products} to fit the carted and non-carted views.")
        r["unique_products_viewed"] = products
        for name, label in (("unique_brands_viewed", "brands"), ("unique_categories_viewed", "categories")):
            count = _clip(int(r[name]), 1, products)
            if count != r[name]:
                notes.append(f"Unique {label} viewed set to {count} to fit the number of products viewed.")
            r[name] = count

        low, high = sorted((float(r["viewed_price_min"]), float(r["viewed_price_max"])))
        mean = float(r["viewed_price_mean"])
        known_carted_price = carted_views > 0 and math.isfinite(r["cart_price"])
        if products == 1:
            # Only one product viewed: every viewed price is that product's price.
            mean = r["cart_price"] if known_carted_price else mean
            low = high = mean
        elif known_carted_price:
            # The carted product was viewed, so its price lies within the viewed range.
            low, high = min(low, r["cart_price"]), max(high, r["cart_price"])
        mean = _clip(mean, low, high)
        std = 0.0 if products == 1 else _clip(float(r["viewed_price_std"]), 0.0, (high - low) / 2)
        r["viewed_price_min"], r["viewed_price_max"] = low, high
        r["viewed_price_mean"], r["viewed_price_std"] = mean, std
        r["cart_to_mean_viewed_price_ratio"] = r["cart_price"] / mean if mean > 0 else np.nan

    # Prior-ended-session history.
    if not r["has_history"]:
        r.update(
            has_history=0,
            prior_completed_sessions=0,
            prior_purchases=0,
            prior_converted_cart_sessions=0,
            prior_cart_conversion_rate=np.nan,
            days_since_last_session=np.nan,
            days_since_last_session_missing=1,
            days_since_last_purchase=np.nan,
            days_since_last_purchase_missing=1,
        )
    else:
        r["has_history"] = 1
        sessions = max(int(r["prior_completed_sessions"]), 1)
        purchases = max(int(r["prior_purchases"]), 0)
        cart_sessions = _clip(int(r["prior_cart_sessions"]), 0, sessions)
        if cart_sessions != int(r["prior_cart_sessions"]):
            notes.append(f"Prior cart sessions set to {cart_sessions} to fit the number of prior sessions.")
        converted = _clip(int(r["prior_converted_cart_sessions"]), 0, min(cart_sessions, purchases))
        if converted != int(r["prior_converted_cart_sessions"]):
            notes.append(f"Prior converted cart sessions set to {converted} to fit the prior carts and purchases.")
        r["prior_completed_sessions"], r["prior_purchases"] = sessions, purchases
        r["prior_converted_cart_sessions"] = converted
        r["prior_cart_conversion_rate"] = converted / cart_sessions if cart_sessions else np.nan

        last_session = max(float(r["days_since_last_session"]), 0.0)
        if purchases == 0:
            r["days_since_last_purchase"], r["days_since_last_purchase_missing"] = np.nan, 1
        else:
            last_purchase = max(float(r["days_since_last_purchase"]), 0.0)
            if last_session > last_purchase:
                notes.append("Days since last session capped at days since last purchase.")
                last_session = last_purchase
            r["days_since_last_purchase"], r["days_since_last_purchase_missing"] = last_purchase, 0
        r["days_since_last_session"], r["days_since_last_session_missing"] = last_session, 0

    frame = pd.DataFrame([{name: r[name] for name in metadata["feature_order"]}])
    return align_frame(frame, metadata), notes


def threshold_confusion(target, probabilities, threshold):
    """Confusion counts with the frozen '>=' rule (positive = predicted buyer)."""
    predicted = probabilities >= threshold
    tp = int(np.count_nonzero(predicted & (target == 1)))
    fp = int(np.count_nonzero(predicted & (target == 0)))
    fn = int(np.count_nonzero(~predicted & (target == 1)))
    tn = int(np.count_nonzero(~predicted & (target == 0)))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def confusion_scores(counts):
    tp, fp, fn, tn = counts["tp"], counts["fp"], counts["fn"], counts["tn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "fpr": fpr}


def threshold_curve(target, probabilities, thresholds):
    """Vectorized confusion counts for every threshold in the grid."""
    order = np.sort(probabilities)
    positives_sorted = np.sort(probabilities[target == 1])
    predicted = len(order) - np.searchsorted(order, thresholds, side="left")
    tp = len(positives_sorted) - np.searchsorted(positives_sorted, thresholds, side="left")
    positives = len(positives_sorted)
    negatives = len(order) - positives
    fp = predicted - tp
    fn = positives - tp
    tn = negatives - fp
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(tp > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
    return pd.DataFrame({"threshold": thresholds, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "f1": f1})


def best_f1_threshold(curve):
    """Pipeline tie-break: best F1, then closest to 0.50, then higher threshold."""
    thresholds, f1 = curve["threshold"].to_numpy(), curve["f1"].to_numpy()
    best = max(range(len(thresholds)), key=lambda i: (round(f1[i], 12), -abs(thresholds[i] - 0.5), thresholds[i]))
    return float(thresholds[best])


def targeted_profit_per_1000(tn, fn, rows, profit, cost, recovery_rate):
    """Contact every cart scored below the cutoff (tn + fn). Each contacted abandoner (tn) is recovered
    at the assumed rate and earns the order profit; every contact costs the intervention cost."""
    return (tn * recovery_rate * profit - (tn + fn) * cost) * 1000 / rows


def blanket_profit_per_1000(abandoners, rows, profit, cost, recovery_rate):
    """Contact every cart: recover abandoners at the assumed rate, pay the cost for all rows."""
    return (abandoners * recovery_rate * profit - rows * cost) * 1000 / rows


def format_dollars(amount):
    return f"{'-' if amount < 0 else ''}${abs(amount):,.0f}"


def format_rough_dollars(amount):
    """Round projections built on illustrative assumptions so they don't read as forecasts."""
    sign, value = "-" if amount < 0 else "", abs(amount)
    if value >= 100_000:
        return f"{sign}${value / 1e6:.1f}M"
    if value >= 1_000:
        return f"{sign}${value / 1e3:.0f}k"
    return f"{sign}${value:,.0f}"
