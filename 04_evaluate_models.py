import argparse
import json
import sys
from datetime import date
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import lightgbm as lgb
import matplotlib
import numpy as np
import psutil
import pyarrow as pa
import pyarrow.parquet as pq
from matplotlib import dates as mdates
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)
from threadpoolctl import threadpool_limits

matplotlib.use("Agg")
import shap
from matplotlib import pyplot as plt


ROOT = Path(__file__).resolve().parent
SEED = 42
THREADS = 8
BATCH_ROWS = 100_000
SHAP_ROWS = 30_000
RECALL_TARGET = 0.20
MODELS = {
    "baseline": ("Base Rate", "#a95524"),
    "logistic_regression": ("Logistic Regression", "#2f6390"),
    "lightgbm": ("LightGBM", "#08786d"),
}
PHASE_3 = import_module("03_train_models")


def load_test(path, metadata):
    order = metadata["feature_order"]
    dtypes = metadata["feature_dtypes"]
    vocabularies = metadata["categorical_vocabularies"]
    fallback = metadata["categorical_fallback"]
    schema = pa.schema([
        (name, pa.dictionary(pa.int32(), pa.string()) if dtypes[name] == "category"
         else pa.type_for_alias(dtypes[name]))
        for name in order
    ] + [("target", pa.uint8())])
    with pq.ParquetFile(path, read_dictionary=list(vocabularies)) as parquet:
        batches = [
            batch.cast(schema, safe=True)
            for batch in parquet.iter_batches(batch_size=BATCH_ROWS, columns=schema.names)
        ]
    table = pa.Table.from_batches(batches, schema=schema)
    for field in schema:
        if pa.types.is_integer(field.type) and table[field.name].null_count:
            raise ValueError(f"{path.name}: unexpected nulls in {field.name}")
    frame = table.to_pandas(split_blocks=True)
    target = frame.pop("target").to_numpy()
    if not len(target) or target.min() != 0 or target.max() != 1:
        raise ValueError(f"{path.name}: expected both binary target classes")
    for name, categories in vocabularies.items():
        frame[name] = frame[name].cat.set_categories(categories).fillna(fallback)
    return frame[order], target


def logistic_probabilities(frame, model, preprocessor):
    probabilities = np.empty(len(frame), dtype=np.float64)
    for start in range(0, len(frame), BATCH_ROWS):
        stop = min(start + BATCH_ROWS, len(frame))
        matrix = PHASE_3.lr_matrix(frame.iloc[start:stop], preprocessor)
        probabilities[start:stop] = model.predict_proba(matrix)[:, 1]
        del matrix
    return probabilities


def threshold_scores(target, probabilities, threshold, positives):
    predicted_positive = probabilities >= threshold
    predicted_count = int(predicted_positive.sum())
    tp = int(target.sum(where=predicted_positive))
    fp = predicted_count - tp
    fn = positives - tp
    tn = len(target) - predicted_count - fn
    return {
        "threshold": threshold,
        "f1": 2 * tp / (predicted_count + positives),
        "precision": tp / predicted_count if predicted_count else 0.0,
        "recall": tp / positives,
    }, {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def precision_at_recall(target, probabilities, recall_target):
    """The operating point on the full PR curve with the highest threshold whose recall still reaches the target."""
    precision, recall, thresholds = precision_recall_curve(target, probabilities)
    # recall[:-1] pairs with the ascending thresholds and never increases, so the last qualifying index wins.
    index = np.flatnonzero(recall[:-1] >= recall_target)[-1]
    return {
        "recall_target": recall_target,
        "threshold": float(thresholds[index]),
        "precision": float(precision[index]),
        "recall": float(recall[index]),
    }


def evaluate(target, probabilities, frozen_threshold):
    positives = int(target.sum())
    top_count = (len(target) + 9) // 10
    cutoff_index = len(target) - top_count
    cutoff = np.partition(probabilities, cutoff_index)[cutoff_index]
    above = probabilities > cutoff
    tied = probabilities == cutoff
    tie_fraction = (top_count - np.count_nonzero(above)) / np.count_nonzero(tied)
    top_positives = target.sum(where=above) + tie_fraction * target.sum(where=tied)
    default, default_matrix = threshold_scores(target, probabilities, 0.50, positives)
    frozen, frozen_matrix = threshold_scores(target, probabilities, frozen_threshold, positives)
    return {
        "average_precision": float(average_precision_score(target, probabilities)),
        "roc_auc": float(roc_auc_score(target, probabilities)),
        "brier_score": float(brier_score_loss(target, probabilities)),
        "lift_at_top_10_percent": float((top_positives / top_count) / (positives / len(target))),
        "at_0_50": default,
        "at_frozen_threshold": frozen,
        "precision_at_recall_0_20": precision_at_recall(target, probabilities, RECALL_TARGET),
    }, {"at_0_50": default_matrix, "at_frozen_threshold": frozen_matrix}


def explain(booster, frame):
    sample = frame.sample(n=min(SHAP_ROWS, len(frame)), random_state=SEED)
    values = shap.TreeExplainer(booster, feature_perturbation="tree_path_dependent").shap_values(sample)
    if isinstance(values, list) and len(values) == 2:
        values = values[1]
    values = np.asarray(values)
    if values.shape == (*sample.shape, 2):
        values = values[:, :, 1]
    if values.shape != sample.shape:
        raise ValueError(f"Unexpected LightGBM SHAP shape {values.shape} for {sample.shape}")
    return sample, values


def chart(title, subtitle, size):
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    fig.suptitle(title, fontsize=19, fontweight="bold")
    ax.set_title(subtitle, fontsize=11, color="#526173", pad=12)
    return fig, ax


def model_comparison(metrics, period):
    fig, ax = chart("Model performance", period, (10, 5.3))
    groups = np.arange(4)
    for offset, (name, (label, color)) in zip((-0.24, 0, 0.24), MODELS.items()):
        scores = metrics[name]
        values = [
            scores["average_precision"], scores["roc_auc"],
            scores["at_frozen_threshold"]["f1"], scores["lift_at_top_10_percent"],
        ]
        bars = ax.bar(groups + offset, values, width=0.22, label=label, color=color)
        ax.bar_label(bars, labels=[*(f"{value:.3f}" for value in values[:3]), f"{values[3]:.2f}×"],
                     padding=4, fontsize=9)
    ax.set_xticks(groups, ["Average precision", "ROC-AUC", "F1 at frozen threshold", "Lift at top 10%"])
    ax.set_ylim(0, 1.24 * max(scores["lift_at_top_10_percent"] for scores in metrics.values()))
    ax.legend(loc="upper left", ncols=3, frameon=False)
    ax.grid(axis="y", alpha=0.45)
    return fig


def pr_chart(target, probabilities, metrics, period):
    fig, ax = chart("Precision–recall curves", period, (8.4, 5.6))
    for name, (label, color) in MODELS.items():
        precision, recall, _ = precision_recall_curve(target, probabilities[name], drop_intermediate=True)
        ax.step(recall, precision, where="post", color=color, linewidth=2.4,
                label=f"{label}  ·  AP {metrics[name]['average_precision']:.3f}")
    prevalence = target.mean()
    ax.axhline(prevalence, color="#17283b", linestyle=(0, (5, 4)), linewidth=1.2,
               label=f"Test base rate  ·  {prevalence:.1%}")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.legend(loc="lower left", frameon=False)
    ax.grid(alpha=0.45)
    return fig


def confusion_chart(matrix, threshold, period):
    fig, ax = chart("LightGBM confusion matrix", f"{period}  ·  Frozen threshold {threshold:.2f}", (7.4, 5.6))
    cells = ("tn", "fp", "fn", "tp")
    counts = np.array([matrix[cell] for cell in cells]).reshape(2, 2)
    shares = counts / counts.sum(axis=1, keepdims=True)
    ax.imshow(shares, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for (row, col), count in np.ndenumerate(counts):
        color = "white" if shares[row, col] >= 0.60 else "#17283b"
        ax.text(col, row - 0.19, cells[row * 2 + col].upper(), ha="center", va="center",
                fontsize=10, color=color)
        ax.text(col, row, f"{count:,}", ha="center", va="center",
                fontsize=22, fontweight="bold", color=color)
        ax.text(col, row + 0.19, f"{shares[row, col]:.2%} of actual class", ha="center", va="center",
                fontsize=10, color=color)
    ax.set_xticks([0, 1], ["No purchase", "Purchase"])
    ax.set_yticks([0, 1], ["No purchase", "Purchase"])
    ax.set(xlabel="Predicted outcome", ylabel="Actual outcome")
    ax.tick_params(length=0, pad=8)
    return fig


def drift_chart(phase_2):
    monthly = phase_2["monthly_conversion_rates"]
    splits = phase_2["splits"]
    smoke = phase_2["test_one_month"]
    subtitle = "November 2019 smoke test · UTC split windows" if smoke else "November 2019 – April 2020 · UTC month"
    fig, ax = chart("Cart-to-purchase conversion over time", subtitle, (10, 5.3))
    split_positions, split_rates = [], []
    for (label, key, color) in (
        ("Train", "train", "#dce8f2"), ("Validation", "val", "#f6e9d5"), ("Test", "test", "#d9eee8")
    ):
        start = date.fromisoformat(splits[key]["start_utc"])
        end = date.fromisoformat(splits[key]["end_exclusive_utc"])
        midpoint = mdates.date2num(start) + (end - start).days / 2
        split_positions.append(midpoint)
        split_rates.append(splits[key]["positive_class_rate"])
        ax.axvspan(start, end, color=color, lw=0, zorder=0)
        ax.text(midpoint, 0.96, label, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=10, fontweight="bold", color="#405166")
    if smoke:
        positions, rates = split_positions, split_rates
        month_rate = next(iter(monthly.values()))["positive_class_rate"]
        ax.axhline(month_rate, color="#526173", linestyle="--", label=f"Full November · {month_rate:.2%}")
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=5))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.set_xlabel("Date of first cart")
    else:
        months = [date.fromisoformat(f"{month}-01") for month in sorted(monthly)]
        month_ends = [*months[1:], date.fromisoformat(splits["test"]["end_exclusive_utc"])]
        positions = [mdates.date2num(start) + (end - start).days / 2 for start, end in zip(months, month_ends)]
        rates = [monthly[month.strftime("%Y-%m")]["positive_class_rate"] for month in months]
        ax.set_xticks(positions, [month.strftime("%b %Y") for month in months])
        ax.set_xlabel("Month of first cart")
    ax.plot(positions, rates, "o-", color="#125668", linewidth=2.3, markersize=6,
            label="Split conversion rate" if smoke else None)
    for index, (position, rate) in enumerate(zip(positions, rates)):
        below = rate == min(rates[max(0, index - 1):index + 2])
        ax.annotate(f"{rate:.2%}", (position, rate), xytext=(0, -7 if below else 7),
                    textcoords="offset points", ha="center", va="top" if below else "bottom",
                    color="#17283b", fontsize=10, fontweight="bold")
    if smoke:
        ax.legend(loc="lower right", frameon=False)
    ax.set(xlim=(date.fromisoformat(splits["train"]["start_utc"]),
                 date.fromisoformat(splits["test"]["end_exclusive_utc"])),
           ylim=(max(0, min(rates) - 0.065), min(1.1, max(rates) + 0.09)),
           ylabel="Cart-to-purchase conversion rate")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.grid(axis="y", alpha=0.55)
    return fig


def shap_chart(sample, values, ranked, period):
    names = [item["feature"] for item in ranked]
    indices = sample.columns.get_indexer(names)
    pretty_names = [name.replace("_", " ").capitalize() for name in names]
    plt.figure()
    shap.summary_plot(
        values[:, indices], sample[names], feature_names=pretty_names, plot_type="dot",
        max_display=len(names), sort=False, show=False, alpha=0.65, plot_size=(10, 7.6),
        rng=np.random.default_rng(SEED),
    )
    fig = plt.gcf()
    fig.suptitle("LightGBM feature contributions", fontsize=19, fontweight="bold")
    ax = fig.axes[0]
    ax.set_title(f"{period}  ·  {len(sample):,} sampled carts  ·  Categories shown in gray",
                 fontsize=10, color="#526173", pad=10)
    ax.set_xlabel("SHAP value (change in log-odds of purchase)")
    fig.tight_layout(rect=(0.01, 0.01, 0.99, 0.99))
    return fig


def save_figures(directory, target, probabilities, metrics, confusion, phase_2, sample, values, ranked, period):
    threshold = metrics["lightgbm"]["at_frozen_threshold"]["threshold"]
    figures = (
        ("01_model_comparison.png", model_comparison, (metrics, period)),
        ("02_pr_curve.png", pr_chart, (target, probabilities, metrics, period)),
        ("03_confusion_matrix.png", confusion_chart, (confusion["at_frozen_threshold"], threshold, period)),
        ("04_monthly_conversion_drift.png", drift_chart, (phase_2,)),
        ("05_shap_summary.png", shap_chart, (sample, values, ranked, period)),
    )
    directory.mkdir(parents=True, exist_ok=True)
    saved = {}
    style = {
        "font.family": "DejaVu Sans", "font.size": 11, "text.color": "#17283b",
        "axes.labelcolor": "#17283b", "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "grid.color": "#c8d2de",
    }
    with plt.rc_context(style), TemporaryDirectory(prefix=".phase_4-", dir=directory) as temporary:
        for filename, plot, args in figures:
            fig = plot(*args)
            fig.savefig(Path(temporary) / filename, dpi=300, facecolor="white")
            plt.close(fig)
        for filename, _, _ in figures:
            destination = directory / filename
            (Path(temporary) / filename).replace(destination)
            saved[destination.stem] = {"path": destination.relative_to(ROOT).as_posix(),
                                       "bytes": destination.stat().st_size, "dpi": 300}
    return saved


def peak_rss_gib():
    if sys.platform == "win32":
        peak_bytes = psutil.Process().memory_info().peak_wset
    else:
        from resource import RUSAGE_SELF, getrusage
        peak = getrusage(RUSAGE_SELF).ru_maxrss
        peak_bytes = peak if sys.platform == "darwin" else peak * 1024
    return round(peak_bytes / 1024**3, 3)


def print_summary(report, period):
    print("\n=== HANDOFF SUMMARY ===")
    test = report["test_split"]
    print(f"{period} | {test['rows']:,} rows | {test['positives']:,} purchases | "
          f"conversion {test['positive_class_rate']:.2%}")
    for name, scores in report["models"].items():
        print(f"{MODELS[name][0]} | AP {scores['average_precision']:.5f} | "
              f"AUC {scores['roc_auc']:.5f} | Brier {scores['brier_score']:.5f} | "
              f"lift@10% {scores['lift_at_top_10_percent']:.4f}x")
        for label, key in (("Default", "at_0_50"), ("Frozen", "at_frozen_threshold")):
            point = scores[key]
            print(f"  {label} >= {point['threshold']:.2f} | F1 {point['f1']:.5f} | "
                  f"precision {point['precision']:.5f} | recall {point['recall']:.5f}")
        point = scores["precision_at_recall_0_20"]
        print(f"  Recall >= {point['recall_target']:.2f} at {point['threshold']:.4f} | "
              f"precision {point['precision']:.5f} | recall {point['recall']:.5f}")
    for key, matrix in report["lightgbm_confusion_matrices"].items():
        threshold = report["models"]["lightgbm"][key]["threshold"]
        counts = " | ".join(f"{name.upper()} {value:,}" for name, value in matrix.items())
        print(f"LightGBM >= {threshold:.2f} | {counts}")
    print(f"{len(report['figures'])} figures | peak RSS {report['peak_rss_gib']:.3f} GiB | "
          f"runtime {report['runtime_seconds']:.2f} s | {report['handoff_path']}", flush=True)


def main(smoke=False):
    started = perf_counter()
    scope = Path("smoke") if smoke else Path()
    test_path = ROOT / "data" / scope / "features" / "test.parquet"
    outputs = ROOT / "outputs" / scope
    phase_3 = json.loads((outputs / "handoffs" / "phase_3.json").read_text(encoding="utf-8"))
    metadata_path = ROOT / phase_3["artifacts"]["metadata"]["path"]
    model_dir = metadata_path.parent
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata["test_one_month"] != smoke or metadata["probability_comparison"] != ">=":
        raise ValueError(f"Incompatible evaluation metadata in {model_dir}")
    thresholds = metadata["thresholds"]
    phase_2 = json.loads((outputs / "handoffs" / "phase_2.json").read_text(encoding="utf-8"))
    test_split = phase_2["splits"]["test"]
    period = "November 2019 smoke holdout" if smoke else "April 2020 test set"

    pa.set_cpu_count(THREADS)
    pa.set_io_thread_count(THREADS)
    frame, target = load_test(test_path, metadata)
    if (len(target), int(target.sum())) != (test_split["rows"], test_split["positives"]):
        raise ValueError(f"{test_path} does not match the Phase 2 test split counts")
    print(f"Loaded {len(target):,} test rows | frozen artifacts {model_dir.relative_to(ROOT)}", flush=True)

    baseline = json.loads((model_dir / "baseline.json").read_text(encoding="utf-8"))
    lr_model = joblib.load(model_dir / "logistic_regression.joblib")
    lr_preprocessor = joblib.load(model_dir / "lr_preprocessor.joblib")
    booster = lgb.Booster(model_file=str(model_dir / "lightgbm.txt"))
    iterations = metadata["hyperparameters"]["lightgbm"]["best_iteration"]
    if booster.current_iteration() != iterations:
        raise ValueError(f"LightGBM model has {booster.current_iteration()} trees; expected {iterations}")

    with threadpool_limits(limits=THREADS):
        probabilities = {
            "baseline": np.full(len(target), baseline["positive_probability"]),
            "logistic_regression": logistic_probabilities(frame, lr_model, lr_preprocessor),
            "lightgbm": booster.predict(frame, num_iteration=iterations, num_threads=THREADS, validate_features=True),
        }
        metrics = {}
        for name, scores in probabilities.items():
            metrics[name], matrices = evaluate(target, scores, thresholds[name])
            if name == "lightgbm":
                confusion = matrices
        print(f"Computed test metrics | explaining up to {SHAP_ROWS:,} LightGBM predictions", flush=True)
        sample, values = explain(booster, frame)
    del frame
    ranked = PHASE_3.top_features(sample.columns, np.abs(values).mean(axis=0))
    print("Rendering five 300 DPI figures", flush=True)
    figures = save_figures(
        outputs / "figures", target, probabilities, metrics, confusion, phase_2, sample, values, ranked, period
    )
    handoff = outputs / "handoffs" / "phase_4.json"
    report = {
        "phase": 4,
        "test_one_month": smoke,
        "seed": SEED,
        "threads": THREADS,
        "model_artifact_directory": model_dir.relative_to(ROOT).as_posix(),
        "test_split": test_split,
        "probability_comparison": metadata["probability_comparison"],
        "lift_definition": "Top ceil(10% of rows) with proportional credit for cutoff ties",
        "models": metrics,
        "lightgbm_confusion_matrices": confusion,
        "shap": {"sample_rows": len(sample), "output": "log_odds", "top_15_mean_absolute_shap": ranked},
        "figures": figures,
        "peak_rss_gib": peak_rss_gib(),
        "runtime_seconds": round(perf_counter() - started, 3),
        "handoff_path": handoff.relative_to(ROOT).as_posix(),
    }
    with TemporaryDirectory(prefix=".phase_4-", dir=handoff.parent) as temporary:
        staged = Path(temporary) / handoff.name
        PHASE_3.write_json(staged, report)
        staged.replace(handoff)
    print_summary(report, period)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the trained models on the holdout split.")
    parser.add_argument("--smoke", action="store_true", help="Use only November 2019 data.")
    main(smoke=parser.parse_args().smoke)
