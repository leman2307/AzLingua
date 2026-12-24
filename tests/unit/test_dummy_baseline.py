"""Regression tests for the synthetic baseline. No LocalDoc access required."""

import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from azlingua.preprocessing.normalization import comparison_key
from azlingua.training import dummy_baseline as baseline


class SyntheticBaselineTests(unittest.TestCase):
    def test_disjoint_texts(self):
        train = {comparison_key(t) for t, _ in baseline.TRAIN}
        validation = {comparison_key(t) for t, _ in baseline.VALIDATION}
        self.assertTrue(train.isdisjoint(validation))

    def test_no_parquet_reads(self):
        with patch("pandas.read_parquet", side_effect=AssertionError("Unexpected read")):
            result = baseline.run_synthetic_baseline()
        self.assertEqual(result["dataset"], "synthetic_az_sentiment_v1")

    def test_majority_prediction(self):
        result = baseline.run_synthetic_baseline()
        self.assertEqual(result["strategy"], "most_frequent")
        self.assertEqual(
            result["prediction_counts"], {"negative": 0, "neutral": 0, "positive": 6}
        )

    def test_metrics_and_matrix(self):
        metrics = baseline.run_synthetic_baseline()["metrics"]
        self.assertEqual(metrics["samples"], 6)
        self.assertAlmostEqual(metrics["accuracy"], 1 / 3)
        self.assertAlmostEqual(metrics["macro_f1"], 1 / 6)
        self.assertEqual(metrics["confusion_matrix"], [[0, 0, 2]] * 3)

    def test_validation_labels_do_not_change_predictions(self):
        changed = tuple((text, "negative") for text, _ in baseline.VALIDATION)
        with patch.object(baseline, "VALIDATION", changed):
            result = baseline.run_synthetic_baseline()
        self.assertEqual(result["prediction_counts"]["positive"], 6)
        self.assertEqual(result["metrics"]["accuracy"], 0.0)

    def test_majority_is_learned_from_training(self):
        changed = tuple((text, "negative") for text, _ in baseline.TRAIN)
        with patch.object(baseline, "TRAIN", changed):
            result = baseline.run_synthetic_baseline()
        self.assertEqual(result["prediction_counts"]["negative"], 6)

    def test_report_round_trip(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            baseline.main(Path(tmp))
            path = Path(tmp) / "reports/metrics/synthetic_dummy_baseline.json"
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved, baseline.run_synthetic_baseline())
