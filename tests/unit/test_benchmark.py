"""Synthetic benchmark checks without machine-specific timing thresholds."""

import json
import math
import unittest
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from unittest.mock import patch

from azlingua.training import benchmark
from azlingua.training.dummy_baseline import TRAIN, VALIDATION, run_synthetic_baseline
from azlingua.training.linear_svm import run_synthetic_svm
from azlingua.training.logistic_regression import run_synthetic_lr
from azlingua.training.naive_bayes import run_synthetic_nb
from azlingua.training.word_tfidf import build_word_tfidf


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as folder:
            benchmark.main(Path(folder))
            path = Path(folder) / "reports/metrics/synthetic_training_benchmark.json"
            cls.report = json.loads(path.read_text(encoding="utf-8"))

    def test_fixture_and_models(self):
        self.assertEqual(self.report["train_rows"], 12)
        self.assertEqual(self.report["validation_rows"], 6)
        self.assertEqual(self.report["evaluation_split"], "validation")
        self.assertEqual(len(self.report["results"]), 7)
        self.assertTrue(set(x for x, _ in TRAIN).isdisjoint(x for x, _ in VALIDATION))

    def test_measured_samples_and_median(self):
        for row in self.report["results"].values():
            samples = row["fit_ms"]
            self.assertEqual(len(samples), 5)
            self.assertTrue(all(math.isfinite(t) and t >= 0 for t in samples))
            self.assertEqual(row["median_fit_ms"], median(samples))

    def test_original_baseline_metrics(self):
        results = self.report["results"]
        self.assertEqual(results["dummy"]["metrics"], run_synthetic_baseline()["metrics"])
        for name, run in [
            ("naive_bayes", run_synthetic_nb),
            ("logistic_regression", run_synthetic_lr),
            ("linear_svm", run_synthetic_svm),
        ]:
            for rep, row in run()["results"].items():
                self.assertEqual(results[f"{name}/{rep}"]["metrics"], row["metrics"])

    def test_timing_units_and_fresh_estimators(self):
        estimator = dict(benchmark.baseline_estimators())["naive_bayes/word"]
        x, y = zip(*TRAIN)
        with patch.object(benchmark, "perf_counter_ns", side_effect=[0, 500000, 900000, 2900000]):
            fitted, samples = benchmark.measure_fit(estimator, x, y, repeats=2)
        self.assertEqual(samples, [0.5, 2.0])
        self.assertFalse(hasattr(estimator.named_steps["tfidf"], "vocabulary_"))
        self.assertEqual(fitted.named_steps["tfidf"].vocabulary_,
                         build_word_tfidf().fit(x).vocabulary_)

    def test_only_training_rows_reach_fit(self):
        original = benchmark.measure_fit
        with patch.object(benchmark, "measure_fit", wraps=original) as measured:
            benchmark.run_synthetic_benchmark(repeats=1)
        self.assertEqual(measured.call_count, 7)
        for call in measured.call_args_list:
            _, texts, labels = call.args
            if hasattr(texts, "ravel"):
                texts = texts.ravel()
            self.assertEqual(tuple(zip(texts, labels, strict=True)), TRAIN)

    def test_invalid_repeats(self):
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                benchmark.measure_fit(None, [], [], repeats=value)


if __name__ == "__main__":
    unittest.main()
