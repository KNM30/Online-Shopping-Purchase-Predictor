"""One-time prep for the Streamlit gala app.

Scores the full April 2020 test split with the frozen models, checks the scores reproduce
outputs/handoffs/phase_4.json, then writes a small stratified sample and default values:

    app_data/april_scored_sample.parquet   target, prob_lgb, prob_lr, has_history,
                                           cart_main_category, cart_price (50,000 rows)
    app_data/sample_medians.json           simulator defaults and the sub-to-main category map

Run from the project root:  python prepare_app_data.py
"""

import json
from time import perf_counter

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from app_core import (
    APP_DATA_DIR,
    HANDOFF_DIR,
    MEDIANS_PATH,
    MODEL_DIR,
    SAMPLE_COLUMNS,
    SAMPLE_PATH,
    TEST_PATH,
    align_frame,
    load_metadata,
    read_json,
    score_lightgbm,
    score_logistic,
)

SEED = 42
SAMPLE_ROWS = 50_000
BATCH_ROWS = 100_000
TOLERANCE = 1e-6


def stratified_indices(strata, size, seed):
    """Proportional allocation (largest remainder) across strata, sampled without replacement."""
    rng = np.random.default_rng(seed)
    groups = pd.Series(np.arange(len(strata))).groupby(strata.to_numpy()).indices
    keys = sorted(groups)
    counts = np.array([len(groups[key]) for key in keys])
    exact = counts / counts.sum() * size
    allocation = np.floor(exact).astype(int)
    allocation[np.argsort(-(exact - allocation))[: size - allocation.sum()]] += 1
    chosen = [rng.choice(groups[key], size=n, replace=False) for key, n in zip(keys, allocation)]
    return np.sort(np.concatenate(chosen))


def numeric_medians(frame, metadata):
    names = [n for n in metadata["feature_order"] if metadata["feature_dtypes"][n] != "category"]
    return {name: float(frame[name].median()) for name in names if frame[name].notna().any()}


def main():
    started = perf_counter()
    metadata = load_metadata()
    if not TEST_PATH.exists():
        raise SystemExit(f"Missing {TEST_PATH.relative_to(TEST_PATH.parents[2])}; run 02_feature_engineering.py first.")

    raw = pd.read_parquet(TEST_PATH, columns=metadata["feature_order"] + ["target"])
    target = raw.pop("target").to_numpy().astype(np.int8)
    frame = align_frame(raw, metadata)
    del raw
    print(f"Loaded {len(frame):,} April test rows ({target.mean():.2%} positive)", flush=True)

    booster = lgb.Booster(model_file=str(MODEL_DIR / "lightgbm.txt"))
    prob_lgb = score_lightgbm(booster, frame, metadata)
    lr_model = joblib.load(MODEL_DIR / "logistic_regression.joblib")
    lr_preprocessor = joblib.load(MODEL_DIR / "lr_preprocessor.joblib")
    prob_lr = np.concatenate([
        score_logistic(lr_model, lr_preprocessor, frame.iloc[start:start + BATCH_ROWS])
        for start in range(0, len(frame), BATCH_ROWS)
    ])
    print(f"Scored both models in {perf_counter() - started:.0f}s", flush=True)

    # Integrity check: the full-April scores must reproduce the published Phase 4 metrics.
    published = read_json(HANDOFF_DIR / "phase_4.json")["models"]
    for name, probabilities in (("lightgbm", prob_lgb), ("logistic_regression", prob_lr)):
        for metric, function in (("average_precision", average_precision_score), ("roc_auc", roc_auc_score)):
            value = function(target, probabilities)
            expected = published[name][metric]
            if abs(value - expected) > TOLERANCE:
                raise SystemExit(f"{name} {metric} {value:.6f} does not match phase_4.json {expected:.6f}")
            print(f"  verified {name:<20} {metric:<18} {value:.4f}", flush=True)

    strata = pd.Series(target.astype(str)) + "_" + pd.Series(frame["has_history"].to_numpy().astype(str))
    rows = stratified_indices(strata, SAMPLE_ROWS, SEED)
    sample = pd.DataFrame({
        "target": target[rows],
        "prob_lgb": prob_lgb[rows].astype(np.float32),
        "prob_lr": prob_lr[rows].astype(np.float32),
        "has_history": frame["has_history"].to_numpy()[rows],
        "cart_main_category": frame["cart_main_category"].to_numpy()[rows],
        "cart_price": frame["cart_price"].to_numpy()[rows],
    })[SAMPLE_COLUMNS]
    APP_DATA_DIR.mkdir(exist_ok=True)
    sample.to_parquet(SAMPLE_PATH, index=False, compression="zstd")

    features = frame.iloc[rows]
    returning = features[features["has_history"] == 1]
    category_map = (
        frame.groupby("cart_sub_category", observed=True)["cart_main_category"]
        .agg(lambda values: values.value_counts().index[0])
        .astype(str)
        .to_dict()
    )
    defaults = {
        "source": TEST_PATH.relative_to(TEST_PATH.parents[2]).as_posix(),
        "seed": SEED,
        "sample_rows": len(sample),
        "source_rows": len(frame),
        "source_rows_by_has_history": {
            str(flag): int(count) for flag, count in frame["has_history"].value_counts().sort_index().items()
        },
        "stratified_by": ["target", "has_history"],
        "sample_positive_rate": float(sample["target"].mean()),
        "medians_all": numeric_medians(features, metadata),
        "medians_returning": numeric_medians(returning, metadata),
        "sub_to_main_category": category_map,
    }
    MEDIANS_PATH.write_text(json.dumps(defaults, indent=2) + "\n", encoding="utf-8")

    size_mb = SAMPLE_PATH.stat().st_size / 1e6
    print(
        f"Wrote {SAMPLE_PATH.relative_to(APP_DATA_DIR.parent).as_posix()} ({len(sample):,} rows, {size_mb:.2f} MB) "
        f"and {MEDIANS_PATH.name} in {perf_counter() - started:.0f}s"
    )


if __name__ == "__main__":
    main()
