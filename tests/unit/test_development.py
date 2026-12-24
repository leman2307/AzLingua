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

    def load(self, **options):
        self.opened = []

        def read(path, columns):
            self.opened.append(path.name)
            return self.frames[path.stem][columns].copy()

        with (
            patch.object(sentiment, "_read_json", lambda p: self.reports[p.stem]),
            patch.object(sentiment.pd, "read_parquet", read),
        ):
            return sentiment.load_development_data(root=Path("fixture"), **options)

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

    def test_group_view_preserves_default_data_and_source_index(self):
        for name in self.frames:
            self.frames[name] = self.frames[name].iloc[::-1]
        default = self.load()
        grouped = self.load(include_groups=True)
        self.assertEqual(self.opened, ["train.parquet", "validation.parquet"])
        for plain, frame in zip(default, grouped, strict=True):
            self.assertEqual(list(frame.columns), ["text", "labels", "group_id"])
            self.assertEqual(frame.index.name, "source_id")
            self.assertTrue(frame.index.is_monotonic_increasing)
            pd.testing.assert_frame_equal(frame.drop(columns="group_id"), plain)

    def test_grouped_training_frame_supports_cross_validation(self):
        from azlingua.training.tuning import grouped_folds

        # Nine synthetic groups with two rows each, deliberately out of order.
        ids = list(range(10, 28))
        self.frames["train"] = pd.DataFrame({
            "source_id": ids,
            "group_id": [i - i % 2 for i in ids],
            "split": "train",
            "text": [f"Sample {i}" for i in ids],
            "key": [f"sample {i}" for i in ids],
            "labels": [label for label in sentiment.LABELS for _ in range(6)],
            "has_mixed_labels": False,
            "exclude_from_test": False,
        }).iloc[::-1]
        self.reports["localdoc_splits"]["splits"]["train"] = {
            "rows": 18, "groups": 9, "classes": dict.fromkeys(sentiment.LABELS, 6),
        }
        train, validation = self.load(include_groups=True)
        self.assertEqual(train.index.tolist(), ids)
        self.assertEqual(train["group_id"].tolist(), [i - i % 2 for i in ids])
        self.assertFalse(set(train["group_id"]) & set(validation["group_id"]))
        folds = grouped_folds(train["labels"], train["group_id"])
        self.assertEqual(len(folds), 3)
        for fit, held in folds:
            fit_groups = set(train.iloc[fit]["group_id"])
            held_groups = set(train.iloc[held]["group_id"])
            self.assertFalse(fit_groups & held_groups)
            self.assertEqual(fit_groups | held_groups, set(train["group_id"]))

    def test_group_view_rejects_invalid_group_identifier(self):
        self.frames["train"].loc[0, "group_id"] = 100
        with self.assertRaisesRegex(ValueError, "Invalid group identifiers"):
            self.load(include_groups=True)

    def test_group_view_preserves_overlap_guard(self):
        self.frames["validation"].loc[0, ["source_id", "group_id"]] = [0, 0]
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.load(include_groups=True)

    def test_group_view_rejects_stale_audit_before_reading(self):
        self.reports["localdoc_cross_split_near_duplicates"]["status"] = "FAIL"
        with self.assertRaisesRegex(ValueError, "Unresolved"):
            self.load(include_groups=True)
        self.assertEqual(self.opened, [])

    def test_group_flag_requires_bool(self):
        with self.assertRaisesRegex(TypeError, "include_groups"):
            self.load(include_groups="False")
        self.assertEqual(self.opened, [])
