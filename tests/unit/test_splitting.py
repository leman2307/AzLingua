"""Test split assignment without downloading the LocalDoc dataset."""

import unittest

import pandas as pd

from azlingua.data.splitting import assign_splits


def sample():
    # Each class has 50 two-row groups. Splitting individual rows would leak.
    rows = []
    for label in ("negative", "neutral", "positive"):
        for _ in range(50):
            group_id = len(rows)
            for _ in range(2):
                source_id = len(rows)
                rows.append((source_id, f"key-{source_id}", group_id, label, False))
    return pd.DataFrame(
        rows, columns=["source_id", "key", "group_id", "labels", "exclude_from_test"]
    )


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.rows = sample()

    def test_per_class_allocation(self):
        out = assign_splits(self.rows)
        for _, part in out.groupby("labels"):
            self.assertEqual(
                part["split"].value_counts().to_dict(),
                {"train": 80, "validation": 10, "test": 10},
            )

    def test_whole_groups(self):
        out = assign_splits(self.rows)
        self.assertTrue(out.groupby("group_id")["split"].nunique().eq(1).all())

    def test_input_preserved(self):
        before = self.rows.copy()
        out = assign_splits(self.rows)
        pd.testing.assert_frame_equal(self.rows, before)
        pd.testing.assert_frame_equal(out.drop(columns="split"), before)

    def test_seed_and_order(self):
        expected = assign_splits(self.rows, seed=42)
        shuffled = self.rows.sample(frac=1, random_state=123)
        pd.testing.assert_frame_equal(expected, assign_splits(shuffled, seed=42))

    def test_seed_changes_assignments(self):
        a = assign_splits(self.rows, seed=42)
        b = assign_splits(self.rows, seed=43)
        self.assertFalse(a["split"].equals(b["split"]))

    def test_review_flag_protects_entire_group(self):
        baseline = assign_splits(self.rows)
        for name in ("test", "validation"):
            with self.subTest(split=name):
                rows = self.rows.copy()
                index = baseline.index[baseline["split"].eq(name)][0]
                rows.loc[index, "exclude_from_test"] = True
                group_id = rows.at[index, "group_id"]
                out = assign_splits(rows)
                members = out.loc[out["group_id"].eq(group_id), "split"]
                self.assertEqual(members.tolist(), ["train", "train"])

    def test_mixed_labels_recomputed_from_source(self):
        # Keep class totals fixed and pair two differently labeled rows.
        self.rows["has_mixed_labels"] = False
        self.rows.loc[[0, 100], "group_id"] = 999
        self.rows.loc[[1, 101], "group_id"] = 1000
        out = assign_splits(self.rows)
        mixed = out.loc[out["group_id"].isin([999, 1000])]
        self.assertEqual(mixed["split"].tolist(), ["train"] * 4)

    def test_empty_input(self):
        with self.assertRaises(ValueError):
            assign_splits(self.rows.iloc[:0])

    def test_missing_key(self):
        self.rows.loc[0, "key"] = None
        with self.assertRaises(ValueError):
            assign_splits(self.rows)

    def test_duplicate_identifiers(self):
        for column in ("source_id", "key"):
            with self.subTest(column=column), self.assertRaises(ValueError):
                rows = self.rows.copy()
                rows.loc[1, column] = rows.at[0, column]
                assign_splits(rows)

    def test_non_boolean_review_flag(self):
        self.rows["exclude_from_test"] = "False"
        with self.assertRaises(ValueError):
            assign_splits(self.rows)

    def test_unexpected_label(self):
        self.rows.loc[0, "labels"] = "unknown"
        with self.assertRaises(ValueError):
            assign_splits(self.rows)

    def test_too_few_eligible_groups(self):
        self.rows.loc[:81, "exclude_from_test"] = True
        with self.assertRaisesRegex(ValueError, "Too few eligible"):
            assign_splits(self.rows)

    def test_impossible_class_balance(self):
        # Ten groups remain, but 82 rows in one group make 80/10/10 impossible.
        self.rows.loc[:81, "group_id"] = 0
        with self.assertRaisesRegex(ValueError, "off target"):
            assign_splits(self.rows)
