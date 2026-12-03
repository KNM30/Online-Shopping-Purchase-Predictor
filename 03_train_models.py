import argparse
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent
SEED = 42
THREADS = 8
OTHER = "other"
CATEGORY_CAPS = {"cart_main_category": None, "cart_sub_category": 100, "cart_brand": 100}
THRESHOLDS = np.arange(101) / 100
EARLY_STOPPING_ROUNDS = 30

# Phase 2 parquet order, with identifiers projected out at read time.
FEATURE_TYPES = {
    "views_before_cart": pa.int32(),
    "views_of_carted_product": pa.int32(),
    "unique_products_viewed": pa.int32(),
    "unique_brands_viewed": pa.int32(),
    "unique_categories_viewed": pa.int32(),
    "elapsed_seconds_to_first_cart": pa.float32(),
    "cart_price": pa.float32(),
    "invalid_price_flag": pa.int8(),
    "cart_main_category": pa.dictionary(pa.int32(), pa.string()),
    "cart_sub_category": pa.dictionary(pa.int32(), pa.string()),
    "cart_brand": pa.dictionary(pa.int32(), pa.string()),
    "viewed_price_min": pa.float32(),
    "viewed_price_max": pa.float32(),
    "viewed_price_mean": pa.float32(),
    "viewed_price_std": pa.float32(),
    "cart_to_mean_viewed_price_ratio": pa.float32(),
    "hour_of_day": pa.int32(),
    "day_of_week": pa.int32(),
    "is_weekend": pa.int8(),
    "has_history": pa.int8(),
    "prior_completed_sessions": pa.int32(),
    "prior_purchases": pa.int32(),
    "prior_converted_cart_sessions": pa.int32(),
    "prior_cart_conversion_rate": pa.float32(),
    "days_since_last_session": pa.float32(),
    "days_since_last_session_missing": pa.int8(),
    "days_since_last_purchase": pa.float32(),
    "days_since_last_purchase_missing": pa.int8(),
}
NUMERIC_FEATURES = [name for name in FEATURE_TYPES if name not in CATEGORY_CAPS]


def log_memory(stage):
    rss_gib = psutil.Process().memory_info().rss / 1024**3
    print(f"{stage} | process RSS {rss_gib:.2f} GiB", flush=True)
    return round(rss_gib, 3)


def load_split(path):
    types = {**FEATURE_TYPES, "target": pa.uint8()}
    with pq.ParquetFile(path, read_dictionary=list(CATEGORY_CAPS)) as parquet:
        if parquet.schema_arrow.names != ["user_session", "t_0", *types]:
            raise ValueError(f"{path.name}: columns differ from the Phase 2 schema or order")
        table = parquet.read(columns=list(types)).cast(pa.schema(types), safe=True)
    for name, dtype in types.items():
        if pa.types.is_integer(dtype) and table[name].null_count:
            raise ValueError(f"{path.name}: unexpected nulls in {name}")
    frame = table.to_pandas(split_blocks=True)
    target = frame.pop("target").to_numpy()
    if len(target) == 0 or target.min() != 0 or target.max() != 1:
        raise ValueError(f"{path.name}: expected both binary target classes")
    return frame, target


def fit_vocabularies(train):
    vocabularies = {}
    for name, cap in CATEGORY_CAPS.items():
        counts = train[name].value_counts()
        ranked = sorted(
            (value for value, count in counts.items() if count and value != OTHER),
            key=lambda value: (-counts[value], value),
        )
        vocabularies[name] = [*ranked[:cap], OTHER]
    return vocabularies


def cap_categories(frame, vocabularies):
    for name, categories in vocabularies.items():
        frame[name] = pd.Categorical(frame[name]).set_categories(categories).fillna(OTHER)


def numeric_csc(frame, names):
    # Store NaNs explicitly so the sparse imputer can distinguish them from zeros.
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


def lr_matrix(frame, preprocessor, *, fit=False):
    numeric = preprocessor["numeric"]
    encoder = preprocessor["categorical"]
    numeric_input = numeric_csc(frame, preprocessor["numeric_features"])
    numeric_values = numeric.fit_transform(numeric_input) if fit else numeric.transform(numeric_input)
    del numeric_input
    categorical_input = frame[preprocessor["categorical_features"]]
    categorical_values = encoder.fit_transform(categorical_input) if fit else encoder.transform(categorical_input)
    return sparse.hstack((numeric_values, categorical_values), format="csr")


def ranking_scores(target, probabilities):
    return {
        "average_precision": float(average_precision_score(target, probabilities)),
        "roc_auc": float(roc_auc_score(target, probabilities)),
    }


def validation_metrics(target, probabilities):
    positives = int(target.sum())
    # Bin once, then count predictions >= each threshold without 101 full scans.
    buckets = np.searchsorted(THRESHOLDS, probabilities, side="right")
    bucket_count = len(THRESHOLDS) + 1
    predicted = np.bincount(buckets, minlength=bucket_count)[:0:-1].cumsum()[::-1]
    true_positives = np.bincount(
        buckets, weights=target, minlength=bucket_count
    )[:0:-1].cumsum()[::-1]
    f1 = 2 * true_positives / (predicted + positives)
    best_index = max(range(len(THRESHOLDS)), key=lambda i: (f1[i], -abs(i - 50), i))

    def at_threshold(index):
        true_positive = true_positives[index]
        return {
            "threshold": float(THRESHOLDS[index]),
            "f1": float(f1[index]),
            "precision": float(true_positive / predicted[index]) if predicted[index] else 0.0,
            "recall": float(true_positive / positives),
        }

    top_count = (len(target) + 9) // 10
    cutoff_index = len(target) - top_count
    cutoff = np.partition(probabilities, cutoff_index)[cutoff_index]
    above = probabilities > cutoff
    tied = probabilities == cutoff
    tie_fraction = (top_count - np.count_nonzero(above)) / np.count_nonzero(tied)
    top_positives = np.sum(target, where=above) + tie_fraction * np.sum(target, where=tied)
    return {
        **ranking_scores(target, probabilities),
        "brier_score": float(brier_score_loss(target, probabilities)),
        "lift_at_top_10_percent": float((top_positives / top_count) / (positives / len(target))),
        "at_0_50": at_threshold(50),
        "at_optimal_f1": at_threshold(best_index),
    }


def top_features(names, values):
    ranked = sorted(zip(names, values), key=lambda item: (-item[1], item[0]))[:15]
    return [{"feature": str(name), "importance": float(value)} for name, value in ranked]


def train_logistic(train, y_train, val, y_val, vocabularies):
    preprocessor = {
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": list(vocabularies),
        "numeric": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            # Sparse scaling omits centering. The fitted intercept absorbs the shift.
            StandardScaler(with_mean=False, copy=False),
        ),
        "categorical": OneHotEncoder(
            categories=list(vocabularies.values()),
            handle_unknown="ignore", sparse_output=True, dtype=np.float32,
        ),
    }
    model = LogisticRegression(
        solver="lbfgs", max_iter=1000, tol=1e-6, class_weight=None, random_state=SEED,
    )
    train_matrix = lr_matrix(train, preprocessor, fit=True)
    log_memory(f"Logistic regression train CSR ({train_matrix.nnz:,} stored values)")
    model.fit(train_matrix, y_train)
    train_probabilities = model.predict_proba(train_matrix)[:, 1].copy()
    del train_matrix
    gc.collect()
    train_scores = ranking_scores(y_train, train_probabilities)
    del train_probabilities

    val_matrix = lr_matrix(val, preprocessor)
    val_probabilities = model.predict_proba(val_matrix)[:, 1].copy()
    del val_matrix
    names = [
        *preprocessor["numeric"].get_feature_names_out(NUMERIC_FEATURES),
        *preprocessor["categorical"].get_feature_names_out(list(vocabularies)),
    ]
    report = {
        "train": train_scores,
        "validation": validation_metrics(y_val, val_probabilities),
        "importance_type": "absolute_standardized_coefficient",
        "top_15_importances": top_features(names, np.abs(model.coef_[0])),
        "iterations": int(model.n_iter_[0]),
    }
    return model, preprocessor, report


def train_lightgbm(train, y_train, val, y_val):
    model = lgb.LGBMClassifier(
        objective="binary", metric="average_precision", scale_pos_weight=1.0,
        n_jobs=THREADS, random_state=SEED, deterministic=True, force_col_wise=True,
        n_estimators=5000, learning_rate=0.05, num_leaves=31, verbosity=-1,
    )
    model.fit(
        train, y_train, eval_X=val, eval_y=y_val, eval_names=["val"],
        categorical_feature=list(CATEGORY_CAPS),
        callbacks=[
            lgb.early_stopping(EARLY_STOPPING_ROUNDS, first_metric_only=True),
            lgb.log_evaluation(period=25),
        ],
    )
    train_scores = ranking_scores(y_train, model.predict_proba(train)[:, 1])
    report = {
        "train": train_scores,
        "validation": validation_metrics(y_val, model.predict_proba(val)[:, 1]),
        "importance_type": "gain",
        "top_15_importances": top_features(
            model.feature_name_, model.booster_.feature_importance(importance_type="gain")
        ),
        "best_iteration": model.best_iteration_,
    }
    return model, report


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def print_summary(report):
    print("\n=== HANDOFF SUMMARY ===")
    print(f"Validation starts {report['validation_start_utc']} | "
          f"Selected by validation AP: {report['selected_model']}")
    for name, model_report in report["models"].items():
        val = model_report["validation"]
        print(f"{name} | val AP {val['average_precision']:.5f} | "
              f"AUC {val['roc_auc']:.5f} | Brier {val['brier_score']:.5f} | "
              f"top-10% lift {val['lift_at_top_10_percent']:.4f}x")
        if "train" in model_report:
            train = model_report["train"]
            print(f"  Train AP {train['average_precision']:.5f} | AUC {train['roc_auc']:.5f}")
        for label, key in (("default", "at_0_50"), ("tuned", "at_optimal_f1")):
            scores = val[key]
            print(f"  {label} {scores['threshold']:.2f} | F1 {scores['f1']:.5f} | "
                  f"precision {scores['precision']:.5f} | recall {scores['recall']:.5f}")
        if "top_15_importances" in model_report:
            features = ", ".join(
                f"{item['feature']}={item['importance']:.4g}"
                for item in model_report["top_15_importances"]
            )
            print(f"  Top 15 ({model_report['importance_type']}) | {features}")
    for artifact in report["artifacts"].values():
        print(f"{artifact['path']} | {artifact['bytes']:,} bytes")
    print(f"{report['handoff_path']} | runtime {report['runtime_seconds']:.2f} s", flush=True)


def main(smoke=False):
    started = perf_counter()
    scope = Path("smoke") if smoke else Path()
    features_dir = ROOT / "data" / scope / "features"
    models_dir = ROOT / "models" / scope
    handoff_path = ROOT / "outputs" / scope / "handoffs" / "phase_3.json"
    split_windows = {
        "train": ("2019-11-01", "2019-11-15" if smoke else "2020-03-01"),
        "val": ("2019-11-15", "2019-11-22") if smoke else ("2020-03-01", "2020-04-01"),
    }

    pa.set_cpu_count(THREADS)
    pa.set_io_thread_count(THREADS)
    train, y_train = load_split(features_dir / "train.parquet")
    memory = {"after_train_load": log_memory(f"Loaded {len(train):,} train rows")}
    val, y_val = load_split(features_dir / "val.parquet")
    memory["after_val_load"] = log_memory(f"Loaded {len(val):,} validation rows")
    vocabularies = fit_vocabularies(train)
    for frame in (train, val):
        cap_categories(frame, vocabularies)
    del frame
    gc.collect()

    splits = {}
    for name, target in (("train", y_train), ("val", y_val)):
        start, end = split_windows[name]
        splits[name] = {
            "path": (features_dir / f"{name}.parquet").relative_to(ROOT).as_posix(),
            "start_utc": start, "end_exclusive_utc": end,
            "rows": len(target), "positives": int(target.sum()),
            "positive_class_rate": float(target.mean()),
        }
    base_rate = splits["train"]["positive_class_rate"]
    results = {
        "baseline": {"validation": validation_metrics(y_val, np.full(len(y_val), base_rate))}
    }
    with threadpool_limits(limits=THREADS, user_api="blas"):
        print("Training logistic regression", flush=True)
        lr_model, lr_preprocessor, results["logistic_regression"] = train_logistic(
            train, y_train, val, y_val, vocabularies
        )
        gc.collect()
        memory["after_logistic_regression"] = log_memory("Released logistic regression matrices")
        print("Training LightGBM", flush=True)
        lgb_model, results["lightgbm"] = train_lightgbm(train, y_train, val, y_val)
    del train, val, y_train, y_val
    gc.collect()
    memory["after_lightgbm"] = log_memory("Released training and validation data")
    peak_rss = getattr(psutil.Process().memory_info(), "peak_wset", None)
    if peak_rss is not None:
        memory["peak"] = round(peak_rss / 1024**3, 3)

    selected = max(results, key=lambda name: results[name]["validation"]["average_precision"])
    metadata = {
        "test_one_month": smoke,
        "seed": SEED,
        "threads": THREADS,
        "feature_order": list(FEATURE_TYPES),
        "feature_dtypes": {
            name: "category" if name in CATEGORY_CAPS else dtype.to_pandas_dtype().__name__
            for name, dtype in FEATURE_TYPES.items()
        },
        "categorical_vocabularies": vocabularies,
        "categorical_caps": CATEGORY_CAPS,
        "categorical_fallback": OTHER,
        "validation_start_utc": splits["val"]["start_utc"],
        "selected_model": selected,
        "selection_metric": "validation_average_precision",
        "probability_comparison": ">=",
        "threshold_grid": {"min": 0.0, "max": 1.0, "step": 0.01},
        "threshold_tie_break": "closest to 0.50, then higher threshold",
        "thresholds": {
            name: result["validation"]["at_optimal_f1"]["threshold"]
            for name, result in results.items()
        },
        "hyperparameters": {
            "baseline": {"strategy": "training_conversion_rate"},
            "logistic_regression": lr_model.get_params(),
            "lightgbm": {
                **lgb_model.get_params(),
                "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
                "best_iteration": lgb_model.best_iteration_,
            },
        },
    }

    models_dir.mkdir(parents=True, exist_ok=True)
    handoff_path.parent.mkdir(parents=True, exist_ok=True)
    # Every handoff points to a complete artifact set from a single run.
    run_dir = models_dir / f"phase_3-{uuid4().hex[:12]}"
    files = {
        "baseline": "baseline.json",
        "logistic_regression": "logistic_regression.joblib",
        "lr_preprocessor": "lr_preprocessor.joblib",
        "lightgbm": "lightgbm.txt",
        "metadata": "metadata.json",
    }
    with TemporaryDirectory(prefix=".phase_3-", dir=models_dir) as temporary:
        staged = Path(temporary) / "artifacts"
        staged.mkdir()
        write_json(staged / files["baseline"], {"positive_probability": base_rate})
        joblib.dump(lr_model, staged / files["logistic_regression"], compress=3)
        joblib.dump(lr_preprocessor, staged / files["lr_preprocessor"], compress=3)
        lgb_model.booster_.save_model(staged / files["lightgbm"], num_iteration=lgb_model.best_iteration_)
        write_json(staged / files["metadata"], metadata)
        artifacts = {
            key: {
                "path": (run_dir / name).relative_to(ROOT).as_posix(),
                "bytes": (staged / name).stat().st_size,
            }
            for key, name in files.items()
        }
        staged.replace(run_dir)

    report = {
        **metadata,
        "phase": 3,
        "splits": splits,
        "models": results,
        "lift_definition": "Top ceil(10% of rows) with proportional credit for cutoff ties",
        "process_rss_gib": memory,
        "artifacts": artifacts,
        "handoff_path": handoff_path.relative_to(ROOT).as_posix(),
        "runtime_seconds": round(perf_counter() - started, 3),
    }
    with TemporaryDirectory(prefix=".phase_3-", dir=handoff_path.parent) as temporary:
        staged_handoff = Path(temporary) / handoff_path.name
        write_json(staged_handoff, report)
        staged_handoff.replace(handoff_path)
    print_summary(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the baseline, logistic regression, and LightGBM.")
    parser.add_argument("--smoke", action="store_true", help="Use only November 2019 data.")
    main(smoke=parser.parse_args().smoke)
