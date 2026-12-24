"""Check synthetic sentiment pipelines without opening any dataset files."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from azlingua.data.sentiment import LABELS
from azlingua.training.dummy_baseline import TRAIN, VALIDATION
from azlingua.training.naive_bayes import build_nb_pipeline, main, run_synthetic_nb


class NaiveBayesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = run_synthetic_nb()

    def test_invalid_representation(self):
        with self.assertRaises(ValueError):
            build_nb_pipeline("unknown")

    def test_training_vocabulary_and_idf_stay_fixed(self):
        texts, labels = zip(*TRAIN)
        for name in ("word", "char"):
            with self.subTest(name=name):
                model = build_nb_pipeline(name)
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

    def test_zero_vectors_use_training_priors(self):
        word = self.report["results"]["word"]
        for i in (0, 3):
            scores = word["predictions"][i]["probabilities"]
            np.testing.assert_allclose([scores[k] for k in LABELS], [0.25, 0.25, 0.5])

    def test_report_round_trip(self):
        with TemporaryDirectory() as folder:
            main(Path(folder))
            path = Path(folder) / "reports/metrics/synthetic_naive_bayes.json"
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), self.report)


if __name__ == "__main__":
    unittest.main()
