"""Synthetic checks for the news quality audit and blinded review."""

import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from azlingua.data import news_audit as news


class NewsAuditTests(unittest.TestCase):
    def setUp(self):
        raw = pd.DataFrame({
            "text": [f"Başlıq {i}" for i in range(36)],
            "sentiment": ["Negative", "Neutral", "Positive"] * 12,
        })
        _, self.rows = news.audit(raw)
        self.sample = news.select_sample(self.rows)

    def test_normalization_conflicts_and_invalid_rows(self):
        raw = pd.DataFrame({
            "text": ["İŞIQ", "  işıq ", "Bakı", "BAKI", None, "A", "B"],
            "sentiment": ["Neutral", "Neutral", "Negative", "Positive", "Neutral", "", "X"],
        })
        before = raw.copy()
        stats, rows = news.audit(raw)
        pd.testing.assert_frame_equal(raw, before)
        self.assertEqual(stats["missing_or_blank_text"], 1)
        self.assertEqual(stats["missing_or_blank_label"], 1)
        self.assertEqual(stats["unknown_nonblank_label"], 1)
        self.assertEqual(stats["normalized_extra_rows"], 2)
        self.assertEqual(stats["conflicting_groups"], 1)
        self.assertEqual(stats["conflicting_rows"], 2)
        self.assertEqual(rows.index.tolist(), [0])

    def test_balanced_reproducible_sample(self):
        self.assertEqual(self.sample["label"].value_counts().to_dict(),
                         dict.fromkeys(news.LABELS, 10))
        self.assertTrue(self.sample["key"].is_unique)
        pd.testing.assert_frame_equal(self.sample, news.select_sample(self.rows.iloc[::-1]))

    def test_insufficient_pool(self):
        with self.assertRaises(ValueError):
            news.select_sample(self.rows.iloc[:20])

    def test_pause_resume_and_blinding(self):
        sample = self.sample.iloc[:2]
        identity = {"source_ids": sample.index.tolist()}
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as output:
            path = Path(tmp) / "review.json"
            with patch("builtins.input", side_effect=["bad", "NZ", "q"]):
                news.review(sample, path, identity)
            self.assertEqual(news.load_answers(path, identity), ["nz"])
            with patch("builtins.input", return_value="P U"):
                news.review(sample, path, identity)
            self.assertEqual(news.load_answers(path, identity), ["nz", "pu"])
            self.assertNotIn("Başlıq", path.read_text(encoding="utf-8"))
            for label in ("Negative", "Neutral", "Positive"):
                self.assertNotIn(label, output.getvalue())
            with self.assertRaises(ValueError):
                news.load_answers(path, {"source_ids": [99]})

    def test_incomplete_review_rejected(self):
        with self.assertRaises(ValueError):
            news.summarize(self.sample, ["nz"])

    def test_uncertainty_and_two_axes(self):
        result = news.summarize(self.rows.iloc[:3], ["nz", "zz", "pu"])
        self.assertEqual(result["event_tone"]["matches"], 3)
        self.assertEqual(result["expressed_opinion"]["definite"], 2)
        self.assertEqual(result["expressed_opinion"]["agreement_on_definite"], 0.5)
        self.assertNotIn("Başlıq", str(result))

    def test_all_uncertain(self):
        result = news.summarize(self.sample, ["uu"] * 30)
        self.assertIsNone(result["event_tone"]["agreement_on_definite"])
        self.assertEqual(result["expressed_opinion"]["coverage"], 0)


if __name__ == "__main__":
    unittest.main()
