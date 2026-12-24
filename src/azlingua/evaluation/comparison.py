"""Combine existing synthetic benchmark reports without fitting or loading models."""

import csv
import json
from math import isfinite
from pathlib import Path
from statistics import median

from azlingua.data.loader import PROJECT_ROOT
from azlingua.data.sentiment import LABELS

NAMES = ("dummy",) + tuple(
    f"{model}/{rep}"
    for model in ("naive_bayes", "logistic_regression", "linear_svm")
    for rep in ("word", "char")
)
SOURCES = ("training_benchmark", "inference_benchmark", "serialization")
METRICS = ("accuracy", "macro_precision", "macro_recall", "macro_f1")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def valid_number(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def compare(training, inference, serialization):
    """Join by model ID and preserve the original measurement precision."""
    for report in (training, inference, serialization):
        check(report["dataset"] == "synthetic_az_sentiment_v1", "Unexpected dataset")
        check((report["train_rows"], report["validation_rows"]) == (12, 6), "Row mismatch")
        check(set(report["results"]) == set(NAMES), "Model set mismatch")
    check(training["evaluation_split"] == "validation", "Unexpected evaluation split")
    for key in ("python_version", "sklearn_version", "platform"):
        check(training[key] == inference[key], f"Environment mismatch: {key}")

    rows = []
    for name in NAMES:
        fit = training["results"][name]
        pred = inference["results"][name]
        artifact = serialization["results"][name]
        metrics = fit["metrics"]
        check(artifact["verified"] is True, f"Unverified artifact: {name}")
        for key in ("python_version", "sklearn_version", "joblib_version"):
            check(artifact[key] == inference[key], f"{name}: {key} mismatch")
        check(metrics["label_order"] == artifact["classes"] == list(LABELS), f"{name}: labels")
        check(metrics["samples"] == 6, f"{name}: sample count")
        size = artifact["serialized_bytes"]
        check(type(size) is int and size > 0 and size == pred["serialized_bytes"], f"{name}: size")
        samples = fit["fit_ms"]
        check(len(samples) == training["timing"]["measured_fits_per_model"] > 0
              and all(map(valid_number, samples))
              and median(samples) == fit["median_fit_ms"], f"{name}: training time")
        row = {"model": name}
        for key in METRICS:
            value = metrics[key]
            check(valid_number(value) and value <= 1, f"{name}: {key}")
            row[key] = value
        row["median_fit_ms"] = fit["median_fit_ms"]
        for mode, batch_size in (("single", 1), ("batch", 6)):
            stats = pred[mode]
            p50, p95 = stats["median_ms"], stats["p95_ms"]
            check(stats["batch_size"] == batch_size and stats["calls"] * batch_size
                  == inference["timing"]["repeats_per_request"] * 6 > 0, f"{name}: {mode} calls")
            check(valid_number(p50) and valid_number(p95) and p50 <= p95
                  and stats["median_ms_per_text"] == p50 / batch_size, f"{name}: {mode} latency")
            row[f"{mode}_p50_ms"] = p50
            row[f"{mode}_p95_ms"] = p95
        row["batch_ms_per_text"] = pred["batch"]["median_ms_per_text"]
        row["serialized_bytes"] = size
        row["size_kib"] = size / 1024
        rows.append(row)
    return rows


def main(root: Path = PROJECT_ROOT):
    folder = root / "reports/metrics"
    files = [f"synthetic_{source}.json" for source in SOURCES]
    reports = [json.loads((folder / file).read_text(encoding="utf-8-sig")) for file in files]
    training, inference, _ = reports
    rows = compare(*reports)
    report = {
        "purpose": "Synthetic checks only. Do not rank or select production models.",
        "dataset": training["dataset"],
        "train_rows": training["train_rows"],
        "validation_rows": training["validation_rows"],
        "evaluation_split": training["evaluation_split"],
        "sources": files,
        "batch_size": 6,
        "training_protocol": training["timing"],
        "inference_protocol": inference["timing"],
        "size_format": inference["size_format"],
        "results": rows,
    }
    target = folder / "synthetic_model_comparison.json"
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with target.with_suffix(".csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(report["purpose"])
    print(f"{'Model':28} {'Acc':>7} {'F1':>7} {'Fit ms':>8} {'P50 ms':>8} {'P95 ms':>8} {'KiB':>8}")
    for r in rows:
        print(f"{r['model']:28} {r['accuracy']:7.4f} {r['macro_f1']:7.4f} "
              f"{r['median_fit_ms']:8.3f} {r['single_p50_ms']:8.3f} "
              f"{r['single_p95_ms']:8.3f} {r['size_kib']:8.2f}")
    print(f"Saved {target.name} and {target.with_suffix('.csv').name}")


if __name__ == "__main__":
    main()
