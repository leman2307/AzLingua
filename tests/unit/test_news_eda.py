"""Test news preprocessing and descriptive counts without the Kaggle CSV."""

import unittest

import pandas as pd

from azlingua.data.news_eda import describe, prepare


class NewsEdaTests(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame({
            "text": ["  İŞIQ   yoxdur! ", "Bakı 2025", "Əla xəbər! 😊"],
            "label": ["negative", "neutral", "positive"],
        }, index=[3, 7, 12])

    def test_raw_text_and_ids(self):
        original = self.rows.copy()
        frame = prepare(self.rows, [7])
        pd.testing.assert_frame_equal(self.rows, original)
        self.assertEqual(frame["source_id"].tolist(), [3, 7, 12])
        self.assertEqual(frame["text"].tolist(), original["text"].tolist())
        self.assertEqual(frame["exclude_from_test"].tolist(), [False, True, False])

    def test_azerbaijani_casing_negation_and_emoji(self):
        frame = prepare(self.rows, [])
        self.assertEqual(frame.loc[0, "clean_text"], "İŞIQ yoxdur!")
        self.assertEqual(frame.loc[0, "key"], "işıq yoxdur!")
        self.assertEqual(frame.loc[2, "clean_text"], "Əla xəbər! 😊")
        stats, _ = describe(frame)
        for token in ("işıq", "yoxdur", "bakı", "2025", "😊"):
            self.assertEqual(stats["top_tokens"][token], 1)

    def test_aggregate_counts(self):
        stats, lengths = describe(prepare(self.rows, [12]))
        self.assertEqual(lengths.tolist(), [2, 2, 3])
        self.assertEqual(stats["total_tokens"], 7)
        self.assertEqual(stats["tokens"]["median"], 2)
        self.assertEqual(stats["cleaning_changed_rows"], 1)
        self.assertEqual(stats["protected_rows"], 1)

    def test_review_ids_must_be_known_and_unique(self):
        for ids in ([9], [7, 7]):
            with self.assertRaises(ValueError):
                prepare(self.rows, ids)

    def test_cleaning_collisions_stop_processing(self):
        self.rows.loc[7, "text"] = "işıq yoxdur!"
        with self.assertRaisesRegex(ValueError, "colliding"):
            prepare(self.rows, [])

    def test_tokenless_headline_rejected(self):
        self.rows.loc[3, "text"] = "!!!"
        with self.assertRaisesRegex(ValueError, "token"):
            describe(prepare(self.rows, []))

    def test_token_collisions_are_counted(self):
        self.rows.loc[7, "text"] = "İşıq yoxdur?"
        stats, _ = describe(prepare(self.rows, []))
        self.assertEqual(stats["repeated_token_sequences"], 1)


if __name__ == "__main__":
    unittest.main()
