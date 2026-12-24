"""Small leakage regressions that run without any LocalDoc files."""

import runpy
import unittest
from difflib import SequenceMatcher
from itertools import combinations
from random import Random

import pandas as pd

from azlingua.data.loader import PROJECT_ROOT
from azlingua.data.splitting import assign_splits
from azlingua.preprocessing.global_matches import find_edges


def audit_function(script, name):
    return runpy.run_path(str(PROJECT_ROOT / "scripts" / script))[name]


class GlobalMatchTests(unittest.TestCase):
    def test_short_azerbaijani_pair(self):
        text = "Məhsul çox yaxşıdır"
        self.assertLess(len(text), 30)
        self.assertEqual(len(list(find_edges([text, text + "!"]))), 1)

    def test_inclusive_threshold(self):
        a = "a" * 20
        self.assertEqual(list(find_edges([a, a[:-1] + "b"]))[0][2], 0.95)
        self.assertFalse(list(find_edges([a, a[:-2] + "bb"])))

    def test_both_boundaries_changed(self):
        middle = "0123456789" * 4
        keys = ["a" + middle + "b", "c" + middle + "d"]
        self.assertEqual(len(list(find_edges(keys))), 1)

    def test_filters_match_exhaustive_reference(self):
        rng = Random(42)
        left = ["".join(rng.choices("abcd", k=n)) for n in range(1, 61)]
        right = [s[:len(s) // 2] + "x" + s[len(s) // 2:] for s in left]
        keys = sorted(set(left + right))
        expected = set()
        for a, b in combinations(keys, 2):
            score = SequenceMatcher(None, a, b, autojunk=False).ratio()
            if score >= 0.95:
                expected.add((a, b, score))
        self.assertCountEqual(find_edges(reversed(keys)), expected)
        scan = audit_function("audit_cross_split_near_duplicates.py", "scan")
        cross = sum(
            SequenceMatcher(None, *sorted((a, b)), autojunk=False).ratio() >= 0.95
            for a in left for b in right
        )
        self.assertGreater(cross, 0)
        self.assertEqual(scan(left, right)["matches"], cross)


class RepairTests(unittest.TestCase):
    def setUp(self):
        size = 1500
        self.rows = pd.DataFrame({
            "source_id": range(size),
            "key": [f"key-{i}" for i in range(size)],
            "labels": ["negative", "neutral", "positive"] * 500,
            "group_id": range(size),
            "exclude_from_test": False,
        })
        self.old = assign_splits(self.rows)
        self.rows["baseline_group_id"] = self.rows["group_id"]
        self.rows["baseline_excluded"] = False

    def member(self, split, label="neutral"):
        mask = self.old["split"].eq(split) & self.old["labels"].eq(label)
        return self.old.index[mask][0]

    def test_crossing_component_moves_only_to_training(self):
        ids = [self.member(name) for name in ("train", "validation", "test")]
        self.rows.loc[ids, "group_id"] = min(ids)
        out = assign_splits(self.rows.sample(frac=1, random_state=5))
        self.assertTrue(out.loc[ids, "split"].eq("train").all())
        self.assertTrue(out.drop(ids)["split"].equals(self.old.drop(ids)["split"]))

    def test_new_mixed_group_inside_test_is_protected(self):
        ids = [self.member("test", label) for label in ("negative", "positive")]
        self.rows.loc[ids, "group_id"] = min(ids)
        self.assertTrue(assign_splits(self.rows).loc[ids, "split"].eq("train").all())

    def test_new_review_flag_protects_holdout(self):
        i = self.member("validation")
        self.rows.at[i, "exclude_from_test"] = True
        self.assertEqual(assign_splits(self.rows).at[i, "split"], "train")

    def test_fragmented_baseline_is_rejected(self):
        self.rows.at[1, "baseline_group_id"] = 0
        with self.assertRaisesRegex(ValueError, "fragmented"):
            assign_splits(self.rows)

    def test_missing_baseline_metadata_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Incomplete baseline"):
            assign_splits(self.rows.drop(columns="baseline_excluded"))


class AuditAlarmTests(unittest.TestCase):
    def check_parts(self, duplicate_group):
        parts = {}
        texts = ["test", "test https://example.com", "other"]
        for i, name in enumerate(("train", "validation", "test")):
            parts[name] = pd.DataFrame([{
                "source_id": i,
                "group_id": 0 if duplicate_group else i,
                "split": name,
                "text": texts[i],
                "key": texts[i],
                "labels": "neutral",
                "exclude_from_test": False,
            }])
        original = pd.concat(parts.values(), ignore_index=True).drop(columns="split")
        return audit_function("audit_split_overlap.py", "audit")(parts, original)

    def test_group_leakage_fails(self):
        self.assertEqual(self.check_parts(True)["exact_and_group_checks"], "FAIL")

    def test_url_removal_collision_requires_review(self):
        result = self.check_parts(False)
        self.assertEqual(result["exact_and_group_checks"], "PASS")
        self.assertTrue(result["cleaning_review_required"])
        self.assertEqual(result["shared_distinct_values"]["train_vs_validation"]["cleaned_key"], 1)
