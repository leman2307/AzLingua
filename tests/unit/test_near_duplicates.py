"""Regression tests for near-duplicate screening and split protection."""

import unittest

import pandas as pd

from azlingua.preprocessing.near_duplicates import (
    assign_group_ids,
    calculate_similarity,
    find_near_duplicates,
    generate_candidate_pairs,
    mark_reviewed_groups,
)

class ScreeningTests(unittest.TestCase):
    def test_identity_and_symmetry(self):
        self.assertEqual(calculate_similarity("İşıq", "İşıq"), 1.0)
        self.assertEqual(
            calculate_similarity("tide", "diet"), calculate_similarity("diet", "tide")
        )

    def test_prefix_only(self):
        a, b = "a" * 12 + "b" * 18, "a" * 12 + "c" * 18
        self.assertEqual(generate_candidate_pairs([b, a]), [(a, b)])

    def test_suffix_only(self):
        a, b = "b" * 18 + "a" * 12, "c" * 18 + "a" * 12
        self.assertEqual(generate_candidate_pairs([a, b]), [(a, b)])

    def test_pair_found_twice_is_emitted_once(self):
        a, b = "a" * 30, "a" * 15 + "b" + "a" * 14
        self.assertEqual(generate_candidate_pairs([a, b]), [(a, b)])

    def test_short_text_filter(self):
        self.assertEqual(generate_candidate_pairs(["a" * 29, "a" * 30]), [])

    def test_invalid_keys(self):
        for keys in (["a", "a"], [" "], [None]):
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                generate_candidate_pairs(keys)

    def test_threshold_is_inclusive(self):
        a, b = "a" * 40, "a" * 38 + "bb"
        self.assertEqual(find_near_duplicates([(a, b)]), [(a, b, 0.95)])
        self.assertEqual(find_near_duplicates([(a, b)], threshold=0.951), [])

    def test_invalid_threshold(self):
        for value in (-0.1, 1.1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                find_near_duplicates([], threshold=value)


class GroupingTests(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame(
            {
                "source_id": [80, 10, 42, 7],
                "key": ["a", "b", "c", "d"],
                "labels": ["positive", "positive", "negative", "neutral"],
            },
            index=[8, 5, 3, 2],
        )
        self.pairs = [("a", "b", 0.98), ("b", "c", 0.96)]

    def test_transitive_group_and_singleton(self):
        out = assign_group_ids(self.rows, self.pairs)
        self.assertEqual(out["group_id"].tolist(), [10, 10, 10, 7])
        self.assertEqual(out["group_size"].tolist(), [3, 3, 3, 1])
        flags = [True, True, True, False]
        self.assertEqual(out["is_near_duplicate"].tolist(), flags)
        self.assertEqual(out["has_mixed_labels"].tolist(), flags)

    def test_no_matches(self):
        out = assign_group_ids(self.rows, [])
        self.assertTrue(out["group_id"].equals(self.rows["source_id"]))
        self.assertTrue(out["group_size"].eq(1).all())
        self.assertFalse(out["has_mixed_labels"].any())

    def test_order_independence(self):
        first = assign_group_ids(self.rows, self.pairs)
        second = assign_group_ids(self.rows.iloc[::-1], reversed(self.pairs))
        pd.testing.assert_frame_equal(first, second.iloc[::-1])

    def test_unknown_endpoint(self):
        with self.assertRaises(ValueError):
            assign_group_ids(self.rows, [("a", "unknown", 0.99)])

    def test_duplicate_source_id(self):
        with self.assertRaises(ValueError):
            assign_group_ids(self.rows.assign(source_id=1), self.pairs)

    def test_negation_preserves_text_and_labels(self):
        prefix = "Bu mağazadan alış-veriş etməyi bütün dostlarıma tövsiyə "
        texts = [prefix + "edirəm.", prefix + "etmirəm."]
        rows = pd.DataFrame(
            {
                "source_id": [1, 2],
                "text": texts,
                "key": [text.lower() for text in texts],
                "labels": ["positive", "negative"],
            }
        )
        before = rows.copy()
        pairs = find_near_duplicates(generate_candidate_pairs(rows["key"]))
        self.assertEqual(len(pairs), 1)
        out = assign_group_ids(rows, pairs)
        pd.testing.assert_frame_equal(rows, before)
        pd.testing.assert_frame_equal(out[before.columns], before)
        self.assertTrue(out["has_mixed_labels"].all())

    def test_review_exclusion_reaches_indirect_matches(self):
        out = assign_group_ids(self.rows, self.pairs)
        flags = mark_reviewed_groups(out, ["a"])
        self.assertEqual(flags.tolist(), [True, True, True, False])

    def test_unknown_review_key(self):
        out = assign_group_ids(self.rows, self.pairs)
        with self.assertRaises(ValueError):
            mark_reviewed_groups(out, ["missing"])
