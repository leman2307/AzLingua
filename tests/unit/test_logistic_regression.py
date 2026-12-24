"""Check synthetic sentiment pipelines without opening any dataset files."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from azlingua.data.sentiment import LABELS
from azlingua.training.dummy_baseline import TRAIN, VALIDATION
from azlingua.training.logistic_regression import build_lr_pipeline, main, run_synthetic_lr


class LogisticRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = run_synthetic_lr()

    def test_invalid_representation(self):
        with self.assertRaises(ValueError):
            build_lr_pipeline("unknown")

    def test_training_vocabulary_and_idf_stay_fixed(self):
        texts, labels = zip(*TRAIN)
        for name in ("word", "char"):
            with self.subTest(name=name):
                model = build_lr_pipeline(name)
                model.fit(texts, labels)
                vectorizer = model.named_steps["tfidf"]
                vocab = vectorizer.vocabulary_.copy()
                idf = vectorizer.idf_.copy()
                model.predict(["zzzzzz"] + [text for text, _ in VALIDATION])
                self.assertEqual(vocab, vectorizer.vocabulary_)
                np.testing.assert_array_equal(idf, vectorizer.idf_)
                self.assertEqual(vectorizer.transform(["zzzzzz"]).nnz, 0)

    def test_validation_coverage(self):
        results = self.report["results"]
        self.assertEqual(set(results), {"word", "char"})
        for name, size, zeros in [("word", 68, [0, 3]), ("char", 520, [])]:
            self.assertEqual(results[name]["features"], size)
            self.assertEqual(results[name]["zero_feature_rows"], zeros)
            self.assertEqual(results[name]["metrics"]["samples"], len(VALIDATION))

    def test_probabilities_match_predictions(self):
        for result in self.report["results"].values():
            for row, expected in zip(result["predictions"], VALIDATION, strict=True):
                self.assertEqual((row["text"], row["actual"]), expected)
                scores = row["probabilities"]
                self.assertEqual(set(scores), set(LABELS))
                self.assertTrue(all(0 <= p <= 1 for p in scores.values()))
                self.assertAlmostEqual(sum(scores.values()), 1.0, places=6)
                self.assertEqual(row["predicted"], max(scores, key=scores.get))

    def test_zero_vectors_use_intercept(self):
        texts, labels = zip(*TRAIN)
        model = build_lr_pipeline("word").fit(texts, labels)
        intercept = model.named_steps["classifier"].intercept_
        weights = np.exp(intercept - intercept.max())
        expected = weights / weights.sum()
        for i in (0, 3):
            scores = self.report["results"]["word"]["predictions"][i]["probabilities"]
            np.testing.assert_allclose([scores[k] for k in model.classes_], expected)

    def test_fit_converges(self):
        for name, result in self.report["results"].items():
            classifier = build_lr_pipeline(name).named_steps["classifier"]
            self.assertLess(max(result["iterations"]), classifier.max_iter)

    def test_custom_regularization_and_fresh_estimators(self):
        first = build_lr_pipeline("char", alpha=0.5)
        second = build_lr_pipeline("char")
        self.assertEqual(first.named_steps["classifier"].alpha, 0.5)
        self.assertEqual(second.named_steps["classifier"].alpha, 1.0)
        for step in ("tfidf", "classifier"):
            self.assertIsNot(first.named_steps[step], second.named_steps[step])

    def test_report_round_trip(self):
        with TemporaryDirectory() as folder:
            main(Path(folder))
            path = Path(folder) / "reports/metrics/synthetic_logistic_regression.json"
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), self.report)


if __name__ == "__main__":
    unittest.main()
