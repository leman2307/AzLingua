"""Release tests using synthetic data and temporary files only."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from azlingua.evaluation import v1


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root / "reports/metrics"
        self.folder.mkdir(parents=True)
        self.report = {
            "evaluation_split": "test",
            "train_rows": 12, "validation_rows": 6, "test_rows": 3,
            "selection": {"model": "linear_svm/word", "validation_macro_f1": .5,
                          "dummy_validation_macro_f1": .2, "params": {"classifier__C": 1}},
            "metrics": v1.evaluate_sentiment(list(v1.LABELS), list(v1.LABELS)),
        }

    def test_completed_evaluation_is_never_repeated(self):
        for name in (v1.final.LOCK, v1.final.STARTED, v1.final.RESULT):
            (self.folder / name).write_text("{}", encoding="utf-8")
        with patch.object(v1.final, "evaluate", side_effect=AssertionError):
            v1.ensure_evaluation(self.root, True)

    def test_partial_run_stops(self):
        (self.folder / v1.final.STARTED).touch()
        with self.assertRaises(RuntimeError):
            v1.ensure_evaluation(self.root, True)

    def test_first_evaluation_requires_opt_in(self):
        with self.assertRaises(RuntimeError):
            v1.ensure_evaluation(self.root)
        with patch.object(v1.final, "select") as select, patch.object(v1.final, "evaluate") as run:
            v1.ensure_evaluation(self.root, True)
            select.assert_called_once_with(self.root)
            run.assert_called_once_with(self.root)

    def test_incomplete_selection_history(self):
        (self.folder / v1.final.RESULT).touch()
        with self.assertRaises(ValueError):
            v1.ensure_evaluation(self.root, True)

    def test_metric_mismatch(self):
        v1.validate_scores(self.report)
        self.report["metrics"]["macro_f1"] = 0.0
        with self.assertRaises(ValueError):
            v1.validate_scores(self.report)

    def test_wrong_support(self):
        self.report["metrics"]["per_class"]["negative"]["support"] += 1
        with self.assertRaises(ValueError):
            v1.validate_scores(self.report)

    def test_idempotent_docs(self):
        readme = self.root / "README.md"
        readme.write_text("# AzLingua\n\n## Project Status\n\nExisting paragraph.\n", encoding="utf-8")
        manifest = {"artifact": {"serialized_bytes": 123}, "score_method": "decision_function"}
        v1.write_docs(self.root, self.report, manifest)
        before = readme.read_bytes()
        v1.write_docs(self.root, json.loads(json.dumps(self.report)), manifest)
        self.assertEqual(readme.read_bytes(), before)
        self.assertIn(b"Existing paragraph.", before)
        self.assertIn(b"1.0000", before)
        self.assertEqual(before.count(v1.START.encode()), 1)
        self.assertTrue((self.root / "docs/news_model_card.md").exists())
        self.assertTrue((self.root / "docs/release_v1.md").exists())

    def test_invalid_readme_markers(self):
        with self.assertRaises(ValueError):
            v1.update_readme(v1.START, "new section")


if __name__ == "__main__":
    unittest.main()