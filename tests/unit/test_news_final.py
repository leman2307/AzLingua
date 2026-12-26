"""Exercise selection and holdout gates using temporary synthetic fixtures only."""

import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pandas as pd

from azlingua.evaluation import news_final as final
from azlingua.evaluation.metrics import evaluate_sentiment


def frame(start):
    return pd.DataFrame({
        "text": [f"Pis {start}", f"Adi {start}", f"Əla {start}"],
        "labels": ["negative", "neutral", "positive"],
        "group_id": list(range(start, start + 3)),
        "train_only": False,
    }, index=pd.Index(range(start, start + 3), name="source_id"))


def fixtures():
    common = {
        "dataset": "fixture", "version": 1, "dataset_sha256": "raw",
        "assignment_sha256": "split", "validation_rows": 3,
        "evaluation_split": "validation",
    }
    experiment = {
        **common, "results": {},
        "reproducibility": {
            "config_sha256": "config", "data_sha256": "data",
            "config": {"seed": 42},
        },
    }
    table = {**common, "config_sha256": "config", "data_sha256": "data",
             "summary": [], "details": {}}
    labels = ["negative", "neutral", "positive"]
    for name in final.comparison.NAMES:
        pred = labels if name in ("linear_svm/word", "linear_svm/char") else ["positive"] * 3
        metrics = evaluate_sentiment(labels, pred)
        experiment["results"][name] = {
            "validation": metrics,
            "cv": None if name == "dummy" else {"params": {"classifier__C": 1.0}},
        }
        table["summary"].append({"model": name, **{k: metrics[k] for k in final.comparison.METRICS}})
        table["details"][name] = {"validation": deepcopy(metrics)}
    return experiment, table


class FinalEvaluationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "reports/metrics"
        self.folder.mkdir(parents=True)
        self.exp, self.table = fixtures()
        self.record = final.selection_record(self.exp, self.table)
        self.inputs = (self.record, self.exp, frame(10), frame(20), {"seed": 42})

    def test_tie_break_independent_of_row_order(self):
        self.table["summary"].reverse()
        self.assertEqual(final.choose_model(self.exp, self.table), "linear_svm/char")

    def test_non_validation_report_rejected(self):
        self.table["evaluation_split"] = "test"
        with self.assertRaises(ValueError):
            final.choose_model(self.exp, self.table)

    def test_missing_model_rejected(self):
        self.table["summary"].pop()
        with self.assertRaises(ValueError):
            final.choose_model(self.exp, self.table)

    def test_stale_comparison_rejected(self):
        self.table["summary"][1]["macro_f1"] = 0.99
        with self.assertRaisesRegex(ValueError, "macro_f1"):
            final.choose_model(self.exp, self.table)

    def test_selection_never_opens_test(self):
        with (
            patch.object(final, "development", return_value=self.inputs),
            patch.object(final, "fit_selected"),
            patch.object(final, "verified_test", side_effect=AssertionError),
            patch("builtins.print"),
        ):
            final.select(self.root)
            with self.assertRaises(FileExistsError):
                final.select(self.root)
        self.assertEqual(final.comparison.read_json(self.folder / final.LOCK), self.record)

    def test_fit_uses_only_training_rows(self):
        model = Mock()
        model.predict.return_value = self.inputs[3]["labels"].tolist()
        with patch.object(final.comparison, "build_model", return_value=model):
            final.fit_selected(*self.inputs)
        model.fit.assert_called_once()
        x, y = model.fit.call_args.args
        pd.testing.assert_series_equal(x, self.inputs[2]["text"])
        pd.testing.assert_series_equal(y, self.inputs[2]["labels"])
        pd.testing.assert_series_equal(model.predict.call_args.args[0], self.inputs[3]["text"])

    def test_validation_drift_stops_evaluation(self):
        model = Mock()
        model.predict.return_value = ["negative"] * 3
        with patch.object(final.comparison, "build_model", return_value=model):
            with self.assertRaisesRegex(ValueError, "validation metrics"):
                final.fit_selected(*self.inputs)

    def test_missing_lock_blocks_holdout(self):
        with patch.object(final, "verified_test", side_effect=AssertionError):
            with self.assertRaises(FileNotFoundError):
                final.evaluate(self.root)

    def test_changed_selection_blocks_holdout(self):
        final.write_once(self.folder / final.LOCK, {**self.record, "model": "dummy"})
        with (
            patch.object(final, "development", return_value=self.inputs),
            patch.object(final, "verified_test", side_effect=AssertionError),
        ):
            with self.assertRaisesRegex(ValueError, "Frozen"):
                final.evaluate(self.root)

    def test_failed_integrity_gate_prevents_prediction(self):
        final.write_once(self.folder / final.LOCK, self.record)
        model = Mock()
        with (
            patch.object(final, "development", return_value=self.inputs),
            patch.object(final, "fit_selected", return_value=model),
            patch.object(final, "verified_test", side_effect=ValueError("leakage")),
        ):
            with self.assertRaisesRegex(ValueError, "leakage"):
                final.evaluate(self.root)
        model.predict.assert_not_called()
        self.assertFalse((self.folder / final.STARTED).exists())

    def test_single_evaluation_and_plot_from_report(self):
        final.write_once(self.folder / final.LOCK, self.record)
        model = Mock()
        model.predict.return_value = ["negative", "neutral", "positive"]
        with (
            patch.object(final, "development", return_value=self.inputs),
            patch.object(final, "fit_selected", return_value=model),
            patch.object(final, "verified_test", return_value=frame(30)) as holdout,
            patch("builtins.print"),
        ):
            final.evaluate(self.root)
            with self.assertRaises(FileExistsError):
                final.evaluate(self.root)
            final.plot(self.root)
        holdout.assert_called_once()
        model.predict.assert_called_once()
        result = final.comparison.read_json(self.folder / final.RESULT)
        self.assertEqual(result["metrics"]["macro_f1"], 1.0)
        self.assertEqual(result["test_rows"], 3)
        self.assertNotIn("Pis 30", json.dumps(result))
        self.assertTrue((self.root / "reports/figures/news_heldout_confusion.png").is_file())

    def test_failed_prediction_prevents_automatic_retry(self):
        final.write_once(self.folder / final.LOCK, self.record)
        model = Mock()
        model.predict.side_effect = RuntimeError("interrupted")
        with (
            patch.object(final, "development", return_value=self.inputs),
            patch.object(final, "fit_selected", return_value=model),
            patch.object(final, "verified_test", return_value=frame(30)),
        ):
            with self.assertRaises(RuntimeError):
                final.evaluate(self.root)
            with self.assertRaises(FileExistsError):
                final.evaluate(self.root)
        model.predict.assert_called_once()
        self.assertFalse((self.folder / final.RESULT).exists())


if __name__ == "__main__":
    unittest.main()
