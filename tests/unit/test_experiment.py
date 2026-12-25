"""Check the synthetic experiment from split validation to refitted predictions."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from azlingua.training import experiment as exp
from azlingua.training.tuning import run_synthetic_search


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as tmp, patch("pandas.read_parquet", side_effect=AssertionError):
            root = Path(tmp)
            exp.main(root)
            report = root / "reports/metrics/synthetic_experiment.json"
            cls.report = json.loads(report.read_text(encoding="utf-8"))
            cls.assert_only_report = list(root.rglob("*.*")) == [report]

    def test_synthetic_output(self):
        self.assertTrue(self.assert_only_report)
        self.assertEqual(self.report["train_rows"], 24)
        self.assertEqual(self.report["train_groups"], 12)
        self.assertEqual(self.report["validation_rows"], 6)
        self.assertEqual(len(self.report["results"]), 7)
        self.assertIsNone(self.report["results"]["dummy"]["cv"])
        for row in self.report["results"].values():
            self.assertEqual(row["validation"]["samples"], 6)

    def test_fold_coverage(self):
        seen = []
        for fold in self.report["folds"]:
            self.assertEqual((fold["fit_rows"], fold["held_rows"]), (16, 8))
            seen.extend(fold["held_groups"])
        self.assertEqual(sorted(seen), list(range(12)))

    def test_selection_matches_training_only_search(self):
        grids = json.loads(json.dumps(run_synthetic_search()))["results"]
        for model, representations in grids.items():
            for rep, candidates in representations.items():
                first = [c for c in candidates if c["rank"] == 1]
                actual = self.report["results"][f"{model}/{rep}"]["cv"]
                self.assertEqual(actual["params"], first[0]["params"])
                self.assertEqual(actual["first_place_count"], len(first))
                self.assertEqual(actual["fold_macro_f1"], first[0]["fold_macro_f1"])

    def test_refit_vocabulary_is_training_only(self):
        train, _ = exp.synthetic_frames()
        fitted, _ = exp.fit_candidates(train)
        for name, (model, _) in fitted.items():
            if name == "dummy":
                continue
            vectorizer = model.named_steps["tfidf"]
            analyze = vectorizer.build_analyzer()
            expected = {token for text in train["text"] for token in analyze(text)}
            self.assertEqual(set(vectorizer.vocabulary_), expected)

    def test_overlap_guards(self):
        for kind in ("source", "group", "text"):
            train, val = exp.synthetic_frames()
            i = val.index[0]
            if kind == "source":
                val = val.rename(index={i: train.index[0]})
            elif kind == "group":
                val.loc[i, "group_id"] = train.iloc[0]["group_id"]
            else:
                val.loc[i, "text"] = "  " + train.iloc[0]["text"] + "  "
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "Overlapping"):
                exp.validate_frames(train, val)

    def test_duplicate_in_different_groups(self):
        train, val = exp.synthetic_frames()
        train.loc[2, "text"] = train.loc[0, "text"]
        with self.assertRaisesRegex(ValueError, "different groups"):
            exp.validate_frames(train, val)

    def test_invalid_labels_stop_before_fit(self):
        train, val = exp.synthetic_frames()
        train.loc[0, "labels"] = "unknown"
        with patch.object(exp, "synthetic_frames", return_value=(train, val)), \
                patch.object(exp, "fit_candidates") as fit:
            with self.assertRaises(ValueError):
                exp.run_synthetic_experiment()
            fit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
