"""Synthetic validation-only comparison and error analysis tests."""

import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from azlingua.evaluation import news_comparison as nc
from azlingua.training.news_experiment import default_config, run_experiment


class NewsComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = []
        for label, word in zip(nc.LABELS, ("pis", "adi", "əla")):
            for i in range(4):
                group = len(rows)
                for suffix in ("xəbər", "hadisə"):
                    rows.append((f"{word} {suffix} {i}", label, group, i == 0))
        cols = ["text", "labels", "group_id", "train_only"]
        cls.train = pd.DataFrame(rows, columns=cols).rename_axis("source_id")
        cls.val = pd.DataFrame([
            ("pis nəticə", "negative", 90, False),
            ("adi məlumat", "neutral", 91, False),
            ("əla yenilik", "positive", 92, False),
            ("pis nəticə!", "positive", 93, False),
        ], columns=cols, index=pd.Index([80, 83, 85, 89], name="source_id"))
        config = default_config()
        for grid in config["parameters"].values():
            for key in grid:
                grid[key] = grid[key][:1]
        config["ngrams"] = {"word": [[1, 1]], "char": [[3, 3]]}
        report = run_experiment(cls.train, cls.val, config)
        report.update(dataset="fixture", version=1, assignment_sha256="split",
                      dataset_sha256="fixture", sample_sha256="sample")
        cls.report = json.loads(json.dumps(report))
        cls.result, cls.errors = nc.analyze(cls.report, cls.train, cls.val)

    def test_ranking_and_ties(self):
        rows = self.result["summary"]
        self.assertEqual(len(rows), 7)
        scores = [r["macro_f1"] for r in rows]
        self.assertEqual(scores, sorted(scores, reverse=True))
        for row in rows:
            self.assertEqual(row["rank"], 1 + sum(s > row["macro_f1"] for s in scores))

    def test_confusion_counts(self):
        for row in self.result["summary"]:
            detail = self.result["details"][row["model"]]
            self.assertEqual(sum(x["count"] for x in detail["errors_by_direction"]), row["errors"])
            self.assertEqual(detail["validation"], self.report["results"][row["model"]]["validation"])

    def test_private_errors_and_aggregate_report(self):
        stats = self.result["error_analysis"]
        self.assertEqual(stats["pipelines_excluding_dummy"], 6)
        self.assertEqual(stats["all_correct"] + len(self.errors), len(self.val))
        self.assertEqual(sum(stats["error_count_distribution"].values()), len(self.val))
        self.assertGreater(len(self.errors), 0)
        self.assertTrue(self.errors["wrong_pipelines"].between(1, 6).all())
        public = json.dumps(self.result, ensure_ascii=False, allow_nan=False)
        for text in self.val["text"]:
            self.assertNotIn(text, public)

    def test_test_split_rejected(self):
        with self.assertRaises(ValueError):
            nc.analyze({**self.report, "evaluation_split": "test"}, self.train, self.val)

    def test_stale_data_rejected(self):
        changed = self.val.copy()
        changed.loc[80, "text"] = "Changed"
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            nc.analyze(self.report, self.train, changed)

    def test_group_overlap_rejected(self):
        changed = self.val.copy()
        changed.loc[80, "group_id"] = self.train.iloc[0]["group_id"]
        with self.assertRaisesRegex(ValueError, "Group overlap"):
            nc.analyze(self.report, self.train, changed)

    def test_mismatched_metrics_stop_export(self):
        changed = deepcopy(self.report)
        changed["results"]["dummy"]["validation"]["macro_f1"] = -1
        with self.assertRaisesRegex(ValueError, "metrics differ"):
            nc.analyze(changed, self.train, self.val)

    def test_changed_selection_rejected(self):
        changed = deepcopy(self.report)
        changed["results"]["naive_bayes/word"]["cv"]["params"]["classifier__alpha"] = 999
        with self.assertRaisesRegex(ValueError, "Inconsistent CV"):
            nc.analyze(changed, self.train, self.val)

    def test_export_and_no_test_partition_reads(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            metrics = root / "reports/metrics"
            metrics.mkdir(parents=True)
            (metrics / "news_experiment.json").write_text(json.dumps(self.report), encoding="utf-8")
            audit = dict(status="PASS", total_matches=0, dataset="fixture", version=1,
                         dataset_sha256="fixture", assignment_sha256="split", sample_sha256="sample")
            (metrics / "news_leakage.json").write_text(json.dumps(audit), encoding="utf-8")
            spec = dict(dataset_id="fixture", version=1, sha256="fixture")
            opened = []

            def read(path):
                opened.append(path.stem)
                frame = {"train": self.train, "validation": self.val}[path.stem]
                return frame.reset_index().assign(split=path.stem)

            with (
                patch.object(nc, "snapshot", return_value=(spec, None)),
                patch.object(nc.pd, "read_parquet", side_effect=read),
                patch("builtins.print"),
            ):
                nc.main(root)
            self.assertEqual(opened, ["train", "validation"])
            self.assertEqual(len(pd.read_csv(metrics / "news_model_comparison.csv")), 7)
            self.assertTrue((metrics / "news_model_comparison.json").exists())
            self.assertTrue((root / "reports/figures/news_validation_confusion.png").exists())
            local = root / "data/interim/az_news_sentiment/v1/validation_errors.parquet"
            self.assertEqual(len(pd.read_parquet(local)), len(self.errors))


if __name__ == "__main__":
    unittest.main()
