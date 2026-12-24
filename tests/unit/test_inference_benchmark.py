"""Verify inference measurements without relying on hardware speed."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import joblib
import numpy as np

from azlingua.training import inference_benchmark as bench
from azlingua.training.dummy_baseline import TRAIN, VALIDATION


class InferenceTests(unittest.TestCase):
    def test_clock_units_percentiles_and_warmup(self):
        model = Mock()
        with patch.object(bench, "perf_counter_ns", side_effect=[0, 1000000, 2000000, 5000000]):
            stats = bench.measure_latency(model, [["a", "b"]], repeats=2)
        self.assertEqual(model.predict.call_count, 3)
        self.assertEqual(stats["calls"], 2)
        self.assertEqual(stats["median_ms"], 2)
        self.assertAlmostEqual(stats["p95_ms"], 2.9)
        self.assertEqual(stats["median_ms_per_text"], 1)

    def test_invalid_requests(self):
        for requests in ([], [[]], [["a"], ["a", "b"]]):
            with self.assertRaises(ValueError):
                bench.measure_latency(Mock(), requests)
        for count in (0, True, -1, 1.5):
            with self.assertRaises(ValueError):
                bench.measure_latency(Mock(), [["a"]], repeats=count)

    def test_size_matches_uncompressed_file(self):
        model = dict(bench.baseline_estimators())["linear_svm/word"]
        model.fit(*zip(*TRAIN))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "pipeline.joblib"
            joblib.dump(model, path, compress=0, protocol=5)
            self.assertEqual(bench.serialized_bytes(model), path.stat().st_size)

    def test_batch_mismatch_stops_benchmark(self):
        model = Mock()
        model.predict.side_effect = lambda x: np.repeat(
            "negative" if len(x) == 1 else "positive", len(x)
        )
        with patch.object(bench, "baseline_estimators", return_value=[("fake", model)]):
            with self.assertRaisesRegex(ValueError, "disagree"):
                bench.run_synthetic_inference(repeats=1)
        model.fit.assert_called_once_with(*zip(*TRAIN))

    def test_report_and_call_counts(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            run = bench.run_synthetic_inference
            with patch.object(bench, "run_synthetic_inference", lambda: run(repeats=2)):
                bench.main(root)
            path = root / "reports/metrics/synthetic_inference_benchmark.json"
            report = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(list(root.rglob("*.joblib")), [])
        self.assertEqual(set(report["results"]), set(dict(bench.baseline_estimators())))
        self.assertEqual(len(report["results"]), 7)
        for row in report["results"].values():
            self.assertGreater(row["serialized_bytes"], 0)
            for mode, size in [("single", 1), ("batch", len(VALIDATION))]:
                stats = row[mode]
                self.assertEqual(stats["batch_size"], size)
                self.assertEqual(stats["calls"] * size, 2 * len(VALIDATION))
                self.assertGreaterEqual(stats["median_ms"], 0)
                self.assertGreaterEqual(stats["p95_ms"], stats["median_ms"])


if __name__ == "__main__":
    unittest.main()
