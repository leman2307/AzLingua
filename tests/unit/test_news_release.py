"""Offline release and prediction tests. No real partitions or reports are read."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from azlingua.inference import news
from azlingua.training import news_release as release
from azlingua.training.dummy_baseline import TRAIN, VALIDATION
from azlingua.training.linear_svm import build_svm_pipeline
from azlingua.training.naive_bayes import build_nb_pipeline


class NewsReleaseTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.train = pd.DataFrame(TRAIN, columns=["text", "labels"])
        self.val = pd.DataFrame(VALIDATION, columns=["text", "labels"])
        self.folder = news.artifact_directory("1.0.0", self.root)
        self.selection = {"model": "naive_bayes/word", "fit_split": "train"}
        self.experiment = {"reproducibility": {"data_sha256": "data", "config_sha256": "config"}}
        self.model = build_nb_pipeline("word").fit(self.train["text"], self.train["labels"])

    def publish(self, version="1.0.0"):
        inputs = (self.selection, self.experiment, self.train, self.val, {})
        with (
            patch.object(release, "frozen_inputs", return_value=(inputs, "evaluation")),
            patch.object(release.final, "fit_selected", return_value=self.model),
            patch("builtins.print"),
        ):
            return release.publish(version, self.root)

    def test_round_trip_and_manifest(self):
        manifest = self.publish()
        path = self.folder / "model.joblib"
        self.assertEqual(path.stat().st_size, manifest["artifact"]["serialized_bytes"])
        self.assertEqual(manifest["fit_split"], "train")
        self.assertTrue(manifest["validation_round_trip_verified"])
        self.assertEqual(json.loads((self.folder / "manifest.json").read_text(encoding="utf-8")),
                         manifest)
        predictor = news.NewsPredictor.from_local(root=self.root)
        texts = self.val["text"].tolist()
        batch = predictor.predict_batch(texts)
        self.assertEqual([x["label"] for x in batch], self.model.predict(texts).tolist())
        self.assertEqual(batch, [predictor.predict(t) for t in texts])
        json.dumps(batch, allow_nan=False)

    def test_probability_output(self):
        self.publish()
        result = news.NewsPredictor.from_local(root=self.root).predict("Əla xidmət!")
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0, places=6)
        self.assertEqual(result["predicted_probability"], result["probabilities"][result["label"]])
        self.assertNotIn("decision_scores", result)

    def test_svm_scores_are_not_probabilities(self):
        self.selection["model"] = "linear_svm/char"
        self.model = build_svm_pipeline("char").fit(self.train["text"], self.train["labels"])
        self.publish()
        result = news.NewsPredictor.from_local(root=self.root).predict("Yeni xəbər")
        self.assertEqual(set(result["decision_scores"]), set(news.LABELS))
        self.assertNotIn("probabilities", result)
        self.assertNotIn("predicted_probability", result)

    def test_unknown_features_warning(self):
        self.publish()
        result = news.NewsPredictor.from_local(root=self.root).predict("zzzzzzzzzz")
        self.assertEqual(result["warning"], "no_known_features")

    def test_invalid_text(self):
        for text in (None, 123, "", "   ", "!!!", "x" * (news.MAX_TEXT_LENGTH + 1)):
            with self.subTest(text_type=type(text)), self.assertRaises(ValueError):
                news.validate_text(text)

    def test_invalid_batch(self):
        self.publish()
        predictor = news.NewsPredictor.from_local(root=self.root)
        for batch in (None, "text", [], ["Bakı", ""], ["test"] * (news.MAX_BATCH_SIZE + 1)):
            with self.assertRaises(ValueError):
                predictor.predict_batch(batch)

    def test_invalid_version(self):
        for version in ("latest", "1", "v1.0.0", "01.0.0", "../1.0.0", "1.0.0/other", None):
            with self.subTest(version=version), self.assertRaises(ValueError):
                news.artifact_directory(version, self.root)

    def test_versions_cannot_be_overwritten(self):
        self.publish()
        with self.assertRaises(FileExistsError):
            self.publish()
        self.publish("1.0.1")
        for version in ("1.0.0", "1.0.1"):
            self.assertEqual(news.NewsPredictor.from_local(version, self.root).version, version)

    def test_missing_artifact(self):
        with self.assertRaises(FileNotFoundError):
            news.NewsPredictor.from_local(root=self.root)

    def test_corrupted_artifact(self):
        self.publish()
        (self.folder / "model.joblib").write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "integrity"):
            news.NewsPredictor.from_local(root=self.root)

    def test_manifest_version_mismatch(self):
        manifest = self.publish()
        manifest["version"] = "3.0.0"
        (self.folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "manifest"):
            news.NewsPredictor.from_local(root=self.root)

    def test_inconsistent_evaluation_blocks_refit(self):
        folder = self.root / "reports/metrics"
        folder.mkdir(parents=True)
        for name, data in (
            (release.final.LOCK, self.selection),
            (release.final.RESULT, {"evaluation_split": "validation"}),
            (release.final.STARTED, {"selection_sha256": "wrong"}),
        ):
            (folder / name).write_text(json.dumps(data), encoding="utf-8")
        with patch.object(release.final, "development", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "Inconsistent"):
                release.publish(root=self.root)
        self.assertFalse(self.folder.exists())

    def test_failed_verification_leaves_no_release(self):
        with patch.object(release, "verify_outputs", side_effect=ValueError("mismatch")):
            with self.assertRaisesRegex(ValueError, "mismatch"):
                self.publish()
        self.assertFalse(self.folder.exists())

    def test_cache_reuses_version(self):
        news.get_predictor.cache_clear()
        self.addCleanup(news.get_predictor.cache_clear)
        with patch.object(news.NewsPredictor, "from_local") as load:
            news.get_predictor("1.0.0")
            news.get_predictor("1.0.0")
            load.assert_called_once_with("1.0.0")


if __name__ == "__main__":
    unittest.main()
