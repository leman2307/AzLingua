"""Local round-trip checks using only synthetic data."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from sklearn.exceptions import NotFittedError

from azlingua.training import serialization as ser
from azlingua.training.dummy_baseline import TRAIN
from azlingua.training.naive_bayes import build_nb_pipeline


class SerializationTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / "word.joblib"
        self.model = build_nb_pipeline("word").fit(*zip(*TRAIN))
        self.meta = ser.save_model(self.model, self.path)

    def test_all_pipelines_reload_from_report(self):
        ser.main(self.root)
        report = self.root / "reports/metrics/synthetic_serialization.json"
        rows = json.loads(report.read_text(encoding="utf-8"))["results"]
        folder = self.root / "artifacts/models/synthetic_v1"
        self.assertEqual(len(rows), 7)
        self.assertEqual(len(list(folder.glob("*.joblib"))), 7)
        for name, metadata in rows.items():
            model = ser.load_model(folder / metadata["filename"], metadata)
            self.assertTrue(metadata["verified"])
            method = "decision_function" if name.startswith("linear_svm/") else "predict_proba"
            self.assertEqual(metadata["score_method"], method)
            self.assertEqual(model.classes_.tolist(), ["negative", "neutral", "positive"])

    def test_unfitted_model_rejected(self):
        with self.assertRaises(NotFittedError):
            ser.save_model(build_nb_pipeline("word"), self.path)

    def test_missing_model(self):
        self.path.unlink()
        with self.assertRaises(FileNotFoundError):
            ser.load_model(self.path, self.meta)

    def test_changed_bytes_rejected_before_loading(self):
        data = bytearray(self.path.read_bytes())
        data[-1] ^= 1
        self.path.write_bytes(data)
        with patch.object(ser.joblib, "load") as loader:
            with self.assertRaisesRegex(ValueError, "integrity"):
                ser.load_model(self.path, self.meta)
            loader.assert_not_called()

    def test_version_and_filename_checks(self):
        for field in ("sklearn_version", "python_version", "joblib_version", "numpy_version", "filename"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                ser.load_model(self.path, {**self.meta, field: "wrong"})

    def test_class_order_checked(self):
        with self.assertRaisesRegex(ValueError, "Class order"):
            ser.load_model(self.path, {**self.meta, "classes": self.meta["classes"][::-1]})

    def test_failed_write_preserves_previous_artifact(self):
        with patch.object(ser.joblib, "dump", side_effect=OSError("write failed")):
            with self.assertRaises(OSError):
                ser.save_model(self.model, self.path)
        self.assertEqual(list(self.root.iterdir()), [self.path])
        restored = ser.load_model(self.path, self.meta)
        ser.verify_outputs(self.model, restored, ["Xidmət əla idi!"])


if __name__ == "__main__":
    unittest.main()
