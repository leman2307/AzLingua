"""Synthetic checks for training inputs and classification metrics."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from azlingua.data import sentiment
from azlingua.evaluation.metrics import evaluate_sentiment


class MetricTests(unittest.TestCase):
    def test_perfect_predictions(self):
        labels = ["positive", "negative", "neutral"]
        result = evaluate_sentiment(labels, labels)
        self.assertEqual(result["macro_f1"], 1.0)
        json.dumps(result, allow_nan=False)

    def test_confusion_matrix_orientation_and_macro_f1(self):
        actual = ["negative", "negative", "neutral", "positive"]
        predicted = ["negative", "neutral", "neutral", "positive"]
        result = evaluate_sentiment(actual, predicted)
        self.assertEqual(result["label_order"], ["negative", "neutral", "positive"])
        self.assertEqual(result["confusion_matrix"], [[1, 1, 0], [0, 1, 0], [0, 0, 1]])
        self.assertEqual(result["accuracy"], 0.75)
        self.assertAlmostEqual(result["macro_f1"], 7 / 9)
        self.assertEqual(result["per_class"]["negative"]["support"], 2)
        self.assertEqual(result["per_class"]["neutral"]["precision"], 0.5)

    def test_single_prediction_class(self):
        result = evaluate_sentiment(sentiment.LABELS, ["neutral"] * 3)
        self.assertAlmostEqual(result["macro_f1"], 1 / 6)
        self.assertEqual(result["per_class"]["negative"]["precision"], 0.0)

    def test_missing_class_stays_in_macro_average(self):
        result = evaluate_sentiment(["positive"], ["positive"])
        self.assertAlmostEqual(result["macro_f1"], 1 / 3)

    def test_invalid_inputs(self):
        for truth, pred in [([], []), (["negative"], []), (["positive"], ["other"])]:
            with self.subTest(pred=pred), self.assertRaises(ValueError):
                evaluate_sentiment(truth, pred)

    def test_index_mismatch(self):
        with self.assertRaises(ValueError):
            evaluate_sentiment(pd.Series(["neutral"], index=[1]), pd.Series(["neutral"]))


class DevelopmentDataTests(unittest.TestCase):
    def setUp(self):
        self.frames = {}
        stats = {"rows": 3, "groups": 3, "classes": dict.fromkeys(sentiment.LABELS, 1)}
        for offset, name in [(0, "train"), (3, "validation")]:
            ids = list(range(offset, offset + 3))
            texts = [f"İŞIQ {i}" for i in ids]
            self.frames[name] = pd.DataFrame({
                "source_id": ids, "group_id": ids, "split": name,
                "text": texts, "key": [f"işıq {i}" for i in ids],
                "labels": sentiment.LABELS,
                "has_mixed_labels": False, "exclude_from_test": False,
            })
        self.reports = {
            "datasets": {"datasets": {"localdoc_sentiment": {
                "labels": list(sentiment.LABELS), "revision": "fixture",
            }}},
            "localdoc_splits": {
                "revision": "fixture", "assignment_sha256": "fixture",
                "train_only_rows": 0, "splits": dict.fromkeys(self.frames, stats),
            },
            "localdoc_cross_split_near_duplicates": {
                "status": "PASS", "total_matches": 0, "assignment_sha256": "fixture",
            },
            "localdoc_split_overlap": {
                "exact_and_group_checks": "PASS", "cleaning_review_required": False,
            },
        }

    def load(self):
        self.opened = []

        def read(path, columns):
            self.opened.append(path.name)
            return self.frames[path.stem][columns].copy()

        with (
            patch.object(sentiment, "_read_json", lambda p: self.reports[p.stem]),
            patch.object(sentiment.pd, "read_parquet", read),
        ):
            return sentiment.load_development_data(root=Path("fixture"))

    def test_only_development_files_and_columns(self):
        train, validation = self.load()
        self.assertEqual(self.opened, ["train.parquet", "validation.parquet"])
        self.assertEqual(list(train.columns), ["text", "labels"])
        self.assertEqual(validation.loc[3, "text"], "İŞIQ 3")

    def test_shared_key_rejected(self):
        self.frames["validation"].loc[0, ["text", "key"]] = ["İŞIQ 0", "işıq 0"]
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.load()

    def test_protected_validation_record_rejected(self):
        self.frames["validation"].loc[0, "exclude_from_test"] = True
        with self.assertRaisesRegex(ValueError, "Protected"):
            self.load()

    def test_stale_audit_rejected_before_loading(self):
        self.reports["localdoc_splits"]["assignment_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "Stale"):
            self.load()
        self.assertEqual(self.opened, [])

    def test_class_count_mismatch(self):
        self.frames["train"].loc[0, "labels"] = "neutral"
        with self.assertRaisesRegex(ValueError, "Class mismatch"):
            self.load()
