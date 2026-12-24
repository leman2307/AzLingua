"""Measure training time and validate the seven synthetic sentiment baselines."""

import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.base import clone
from sklearn.dummy import DummyClassifier

from azlingua.data.loader import PROJECT_ROOT
from azlingua.evaluation.metrics import evaluate_sentiment
from azlingua.training.dummy_baseline import TRAIN, VALIDATION
from azlingua.training.tuning import MODELS


def baseline_estimators():
    """Use the original defaults, independent of synthetic search rankings."""
    yield "dummy", DummyClassifier(strategy="most_frequent")
    for name, (builder, _) in MODELS.items():
        for representation in ("word", "char"):
            yield f"{name}/{representation}", builder(representation)


def measure_fit(estimator, x_train, y_train, *, repeats=5):
    """Return the last fitted clone and elapsed milliseconds for each fit."""
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    clone(estimator).fit(x_train, y_train)  # Untimed warm-up.
    samples = []
    for _ in range(repeats):
        fitted = clone(estimator)
        start = perf_counter_ns()
        fitted.fit(x_train, y_train)
        samples.append((perf_counter_ns() - start) / 1_000_000)
    return fitted, samples


def run_synthetic_benchmark(*, repeats=5):
    train_text, train_labels = zip(*TRAIN)
    validation_text, validation_labels = zip(*VALIDATION)
    results = {}
    for name, estimator in baseline_estimators():
        x_train, x_validation = train_text, validation_text
        if isinstance(estimator, DummyClassifier):
            # DummyClassifier expects a feature matrix, not a text sequence.
            x_train = np.asarray(train_text, dtype=object).reshape(-1, 1)
            x_validation = np.asarray(validation_text, dtype=object).reshape(-1, 1)
        model, durations = measure_fit(estimator, x_train, train_labels, repeats=repeats)
        predictions = model.predict(x_validation)
        results[name] = {
            "fit_ms": durations,
            "median_fit_ms": median(durations),
            "metrics": evaluate_sentiment(validation_labels, predictions),
        }
    return {
        "dataset": "synthetic_az_sentiment_v1",
        "purpose": "Synthetic smoke test only. Timing depends on machine and load.",
        "train_rows": len(TRAIN),
        "validation_rows": len(VALIDATION),
        "evaluation_split": "validation",
        "python_version": platform.python_version(),
        "sklearn_version": sklearn_version,
        "platform": platform.system(),
        "timing": {
            "scope": "fit only, including TF-IDF when present",
            "warmup_fits_per_model": 1,
            "measured_fits_per_model": repeats,
            "clock": "perf_counter_ns",
        },
        "results": results,
    }


def main(output_root: Path = PROJECT_ROOT):
    report = run_synthetic_benchmark()
    path = output_root / "reports/metrics/synthetic_training_benchmark.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(report["purpose"])
    print(f"{'Model':<28} {'Median fit (ms)':>15} {'Accuracy':>10} {'Macro F1':>10}")
    for name, result in report["results"].items():
        metrics = result["metrics"]
        print(f"{name:<28} {result['median_fit_ms']:>15.3f} "
              f"{metrics['accuracy']:>10.4f} {metrics['macro_f1']:>10.4f}")
    print(f"Saved {path.name}")


if __name__ == "__main__":
    main()
