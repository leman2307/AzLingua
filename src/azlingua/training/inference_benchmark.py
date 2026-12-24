"""Measure warm prediction latency and uncompressed fitted pipeline size."""

import io
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import joblib
import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.dummy import DummyClassifier

from azlingua.data.loader import PROJECT_ROOT
from azlingua.training.benchmark import baseline_estimators
from azlingua.training.dummy_baseline import TRAIN, VALIDATION


def serialized_bytes(model):
    """Return the byte count of one in-memory joblib artifact."""
    with io.BytesIO() as buffer:
        joblib.dump(model, buffer, compress=0, protocol=5)
        return buffer.tell()


def measure_latency(model, requests, *, repeats=60):
    """Cycle through prebuilt inputs. Only predict() is timed."""
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if not requests or not len(requests[0]):
        raise ValueError("Expected nonempty requests")
    size = len(requests[0])
    if any(len(request) != size for request in requests):
        raise ValueError("Requests must have equal batch sizes")

    for request in requests:
        model.predict(request)
    elapsed = []
    for _ in range(repeats):
        for request in requests:
            start = perf_counter_ns()
            model.predict(request)
            elapsed.append((perf_counter_ns() - start) / 1_000_000)
    median, p95 = np.percentile(elapsed, [50, 95]).tolist()
    return {
        "batch_size": size,
        "calls": len(elapsed),
        "median_ms": median,
        "p95_ms": p95,
        "median_ms_per_text": median / size,
    }


def run_synthetic_inference(*, repeats=60):
    train_text, labels = zip(*TRAIN)
    texts = [text for text, _ in VALIDATION]
    results = {}
    for name, model in baseline_estimators():
        x_train, batch = train_text, texts
        if isinstance(model, DummyClassifier):
            x_train = np.asarray(train_text, dtype=object).reshape(-1, 1)
            batch = np.asarray(texts, dtype=object).reshape(-1, 1)
        model.fit(x_train, labels)
        singles = [batch[i:i + 1] for i in range(len(batch))]
        individual = [model.predict(item)[0] for item in singles]
        if individual != model.predict(batch).tolist():
            raise ValueError(f"Single and batch predictions disagree for {name}")
        results[name] = {
            "single": measure_latency(model, singles, repeats=repeats),
            "batch": measure_latency(model, [batch], repeats=repeats),
            "serialized_bytes": serialized_bytes(model),
        }
    return {
        "dataset": "synthetic_az_sentiment_v1",
        "purpose": "Synthetic smoke test only. Timings depend on hardware and load.",
        "train_rows": len(TRAIN),
        "validation_rows": len(VALIDATION),
        "python_version": platform.python_version(),
        "sklearn_version": sklearn_version,
        "joblib_version": joblib.__version__,
        "platform": platform.system(),
        "timing": {
            "scope": "warm predict only, including TF-IDF when present",
            "clock": "perf_counter_ns",
            "repeats_per_request": repeats,
            "warmup": "prediction parity check plus one untimed pass per mode",
        },
        "size_format": "joblib, compress=0, protocol=5, complete fitted estimator",
        "results": results,
    }


def main(output_root: Path = PROJECT_ROOT):
    report = run_synthetic_inference()
    path = output_root / "reports/metrics/synthetic_inference_benchmark.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(report["purpose"])
    print("Latency in ms per call. Batch contains six texts.")
    print(f"{'Model':<28} {'1 p50':>8} {'1 p95':>8} {'6 p50':>8} {'6 p95':>8} {'KiB':>9}")
    for name, row in report["results"].items():
        single, batch = row["single"], row["batch"]
        print(f"{name:<28} {single['median_ms']:8.3f} {single['p95_ms']:8.3f} "
              f"{batch['median_ms']:8.3f} {batch['p95_ms']:8.3f} "
              f"{row['serialized_bytes'] / 1024:9.2f}")
    print(f"Saved {path.name}")


if __name__ == "__main__":
    main()
