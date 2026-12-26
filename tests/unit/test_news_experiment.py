"""Offline tests using synthetic, nonconsecutive source IDs."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from azlingua.training import news_experiment as exp


def fixtures():
    rows = []
    for label, word in zip(exp.LABELS, ("pis", "adi", "əla")):
        for i in range(4):
            group = 100 + len(rows)
            for suffix in ("xəbər", "hadisə"):
                rows.append((f"{word} {suffix} {i}", label, group, i == 0))
    columns = ["text", "labels", "group_id", "train_only"]
    train = pd.DataFrame(rows, columns=columns)
    train.index = pd.Index(range(10, 10 + 3 * len(train), 3), name="source_id")
    validation = pd.DataFrame([
        ("pis nəticə", "negative", 300, False),
        ("adi məlumat", "neutral", 301, False),
        ("əla yenilik", "positive", 302, False),
    ], columns=columns, index=pd.Index([201, 207, 215], name="source_id"))
    return train, validation


class NewsExperimentTests(unittest.TestCase):
    def setUp(self):
        self.train, self.val = fixtures()
        self.config = exp.default_config()

    def test_protected_rows_never_scored(self):
        folds = exp.training_folds(self.train, self.config)
        self.assertEqual(len(folds), 3)
        seen = []
        for fit, held in folds:
            a, b = self.train.iloc[fit], self.train.iloc[held]
            self.assertFalse(set(a.group_id) & set(b.group_id))
            self.assertFalse(b.train_only.any())
            self.assertEqual(int(a.train_only.sum()), 6)
            self.assertEqual(set(b.labels), set(exp.LABELS))
            seen.extend(b.index)
        self.assertCountEqual(seen, self.train.index[~self.train.train_only])

    def test_unprotected_mixed_group(self):
        self.train.loc[self.train.index[2], "labels"] = "neutral"
        with self.assertRaisesRegex(ValueError, "mixed-label"):
            exp.training_folds(self.train, self.config)

    def test_validation_guards(self):
        for case in ("group", "source", "protected"):
            val = self.val.copy()
            if case == "group":
                val.loc[201, "group_id"] = self.train.iloc[0]["group_id"]
            elif case == "source":
                val = val.rename(index={201: 10})
            else:
                val.loc[201, "train_only"] = True
            with self.subTest(case=case), patch.object(exp, "fit_models") as fit:
                with self.assertRaises(ValueError):
                    exp.run_experiment(self.train, val, self.config)
                fit.assert_not_called()

    def test_failed_audit_blocks_training(self):
        with TemporaryDirectory() as tmp, patch.object(exp, "fit_models") as fit:
            root = Path(tmp)
            folder = root / "reports/metrics"
            folder.mkdir(parents=True)
            for report in ({"status": "FAIL"}, {"status": "PASS", "total_matches": 1}):
                (folder / "news_leakage.json").write_text(json.dumps(report), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "35.7"):
                    exp.main(root)
            fit.assert_not_called()
            self.assertFalse((folder / "news_experiment.json").exists())

    def test_stale_audit_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "reports/metrics"
            folder.mkdir(parents=True)
            saved = {"status": "PASS", "total_matches": 0, "assignment_sha256": "old", "version": 1}
            (folder / "news_leakage.json").write_text(json.dumps(saved), encoding="utf-8")
            with (
                patch.object(exp, "verified_rows", return_value=(None, [], {"version": 1})),
                patch.object(exp, "prepare"),
                patch.object(exp.pd, "read_parquet"),
                patch.object(exp, "audit", return_value={**saved, "assignment_sha256": "new"}),
            ):
                with self.assertRaisesRegex(ValueError, "Stale"):
                    exp.load_development(root)

    def test_synthetic_end_to_end(self):
        with patch.object(exp.pd, "read_parquet", side_effect=AssertionError):
            report = exp.run_experiment(self.train, self.val, self.config)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["evaluation_split"], "validation")
        self.assertEqual(report["train_only_rows"], 6)
        self.assertEqual(len(report["results"]), 7)
        for name, result in report["results"].items():
            self.assertEqual(result["validation"]["samples"], 3)
            self.assertGreaterEqual(result["fit_total_seconds"], 0)
            if name == "dummy":
                self.assertIsNone(result["cv"])
                continue
            cv = result["cv"]
            self.assertEqual(len(cv["candidates"]), 4)
            best = next(c for c in cv["candidates"] if c["rank"] == 1)
            self.assertEqual(best["params"], cv["params"])
            self.assertAlmostEqual(best["mean_macro_f1"], cv["mean_macro_f1"])
            self.assertEqual(len(best["fold_macro_f1"]), 3)

    def test_refit_training_only(self):
        for grid in self.config["parameters"].values():
            for key in grid:
                grid[key] = grid[key][:1]
        self.config["ngrams"] = {"word": [[1, 1]], "char": [[3, 3]]}
        models, _ = exp.fit_models(self.train, self.config)
        for name, (model, cv, _) in models.items():
            if name == "dummy":
                continue
            vectorizer = model.named_steps["tfidf"]
            analyzer = vectorizer.build_analyzer()
            expected = {token for text in self.train.text for token in analyzer(text)}
            self.assertEqual(set(vectorizer.vocabulary_), expected)
            self.assertEqual(len(cv["candidates"]), 1)


if __name__ == "__main__":
    unittest.main()
