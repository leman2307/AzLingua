"""Unit tests for deterministic duplicate and conflict handling."""

import unittest

import pandas as pd

from azlingua.preprocessing.deduplication import partition_localdoc


def frame(*rows):
    return pd.DataFrame(rows, columns=["text", "labels"])


class DeduplicationTests(unittest.TestCase):
    def test_first_row_and_link(self):
        raw = frame(("  İŞIQ  VAR", "neutral"), ("işıq var", "neutral"))
        raw.index = [9, 9]
        parts = partition_localdoc(raw)
        self.assertEqual(parts["retained"]["text"].tolist(), ["  İŞIQ  VAR"])
        self.assertEqual(parts["duplicates"]["representative_id"].tolist(), [0])

    def test_conflicts_override_majority(self):
        raw = frame(("A", "positive"), ("A", "positive"), ("a", "negative"))
        parts = partition_localdoc(raw)
        self.assertTrue(parts["retained"].empty)
        self.assertTrue(parts["duplicates"].empty)
        self.assertEqual(len(parts["conflicts"]), 3)
        self.assertTrue(parts["conflicts"]["representative_id"].isna().all())

    def test_distinct_signals(self):
        texts = ["Əla", "Əla?", "Əla 😒", "Əla deyil", "Əla!"]
        parts = partition_localdoc(frame(*[(x, "neutral") for x in texts]))
        self.assertEqual(parts["retained"]["text"].tolist(), texts)

    def test_unicode(self):
        parts = partition_localdoc(frame(("I\u0307", "neutral"), ("i", "neutral"),
                                          ("I", "neutral")))
        self.assertEqual(parts["retained"]["source_id"].tolist(), [0, 2])

    def test_reversible_partition(self):
        raw = frame(("A", "positive"), ("b", "neutral"), ("B", "neutral"),
                    ("a", "negative"), ("C", "negative"))
        before = raw.copy()
        parts = partition_localdoc(raw)
        restored = pd.concat(parts.values()).sort_values("source_id")
        self.assertEqual(restored["source_id"].tolist(), list(range(len(raw))))
        pd.testing.assert_frame_equal(raw, before)
        pd.testing.assert_frame_equal(restored[raw.columns].reset_index(drop=True), raw)

    def test_invalid_input(self):
        for raw in (frame(), frame((" ", "neutral")), frame((None, "positive")),
                    frame(("X", "other")), pd.DataFrame({"x": [1]})):
            with self.assertRaises(ValueError):
                partition_localdoc(raw)

    def test_repeatability(self):
        raw = frame(("A", "neutral"), ("a", "neutral"), ("B", "positive"))
        first, second = partition_localdoc(raw), partition_localdoc(raw)
        for name in first:
            pd.testing.assert_frame_equal(first[name], second[name])
