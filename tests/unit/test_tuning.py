"""Regression checks for the grouped synthetic search."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import cross_validate

from azlingua.data.sentiment import LABELS
from azlingua.evaluation.metrics import evaluate_sentiment
from azlingua.training.dummy_baseline import VALIDATION
from azlingua.training.tuning import build_search, grouped_folds, main, synthetic_pairs


class TuningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.y, cls.g = synthetic_pairs()
        cls.folds = grouped_folds(cls.y, cls.g)
        with TemporaryDirectory() as folder:
            main(Path(folder))
            path = Path(folder) / "reports/metrics/synthetic_tuning.json"
            cls.report = json.loads(path.read_text(encoding="utf-8"))

    def test_fixture_is_training_only(self):
        self.assertEqual(len(self.x), 24)
        self.assertFalse(set(self.x) & {text for text, _ in VALIDATION})
        self.assertEqual(len(set(self.g)), 12)
        for group in set(self.g):
            self.assertEqual(sum(self.g == group), 2)
            self.assertEqual(len(set(self.y[self.g == group])), 1)

    def test_group_isolation_and_coverage(self):
        seen = []
        for train, held in self.folds:
            self.assertFalse(set(self.g[train]) & set(self.g[held]))
            self.assertEqual(set(self.y[train]), set(LABELS))
            self.assertEqual(set(self.y[held]), set(LABELS))
            seen.extend(held)
        self.assertEqual(sorted(seen), list(range(len(self.x))))

    def test_reproducible_folds(self):
        for a, b in zip(self.folds, grouped_folds(self.y, self.g), strict=True):
            np.testing.assert_array_equal(a[1], b[1])

    def test_invalid_groups(self):
        with self.assertRaises(ValueError):
            grouped_folds(self.y, self.g[:-1])
        with self.assertRaises(ValueError):
            grouped_folds(self.y, self.g * 0)

    def test_fold_local_features(self):
        for rep in ("word", "char"):
            search = build_search("naive_bayes", rep, self.folds)
            runs = cross_validate(
                search.estimator, self.x, self.y, cv=search.cv,
                scoring=search.scoring, return_estimator=True, error_score="raise",
            )
            for model, (train, _) in zip(runs["estimator"], self.folds, strict=True):
                fitted = model.named_steps["tfidf"]
                expected = clone(fitted).fit(self.x[train])
                self.assertEqual(fitted.vocabulary_, expected.vocabulary_)
                np.testing.assert_allclose(fitted.idf_, expected.idf_)

    def test_fold_scores_match_project_evaluator(self):
        row = self.report["results"]["naive_bayes"]["word"][0]
        builder = build_search("naive_bayes", "word", self.folds).estimator
        for (train, held), score in zip(self.folds, row["fold_macro_f1"], strict=True):
            params = dict(row["params"])
            params["tfidf__ngram_range"] = tuple(params["tfidf__ngram_range"])
            model = clone(builder).set_params(**params)
            model.fit(self.x[train], self.y[train])
            metrics = evaluate_sentiment(self.y[held], model.predict(self.x[held]))
            self.assertAlmostEqual(score, metrics["macro_f1"])

    def test_grids_and_ranks(self):
        self.assertFalse(self.report["refit"])
        results = self.report["results"]
        self.assertEqual(set(results), {"naive_bayes", "logistic_regression", "linear_svm"})
        for runs in results.values():
            self.assertEqual(set(runs), {"word", "char"})
            for rows in runs.values():
                self.assertEqual(len({json.dumps(r["params"]) for r in rows}), 4)
                for row in rows:
                    scores = row["fold_macro_f1"]
                    self.assertEqual(len(scores), 3)
                    self.assertTrue(all(0 <= value <= 1 for value in scores))
                    self.assertAlmostEqual(row["mean_macro_f1"], np.mean(scores))
                    self.assertAlmostEqual(row["std_macro_f1"], np.std(scores))
                    better = sum(r["mean_macro_f1"] > row["mean_macro_f1"] for r in rows)
                    self.assertEqual(row["rank"], 1 + better)


if __name__ == "__main__":
    unittest.main()
