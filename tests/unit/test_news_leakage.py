"""Synthetic coverage for independent cross-split leakage detection."""

import json
import unittest
from difflib import SequenceMatcher
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from azlingua.data import news_leakage as nl
from azlingua.data.news_eda import prepare
from azlingua.preprocessing.normalization import comparison_key


class NewsLeakageTests(unittest.TestCase):
    def setUp(self):
        rows = pd.DataFrame({
            "text": ["İşıq yoxdur", "Konsert başladı", "Sabah yağış gözlənilir",
                     "Yeni körpü açıldı", "Qiymətlər artdı", "Festival bitdi"],
            "label": ["negative", "positive", "neutral", "positive", "negative", "neutral"],
        }, index=[2, 5, 9, 10, 15, 20])
        self.source = prepare(rows, [2])
        self.parts = {}
        for i, name in enumerate(nl.PARTS):
            block = self.source.iloc[i * 2:i * 2 + 2].copy()
            block["split"] = name
            block["group_id"] = block["source_id"]
            block["has_mixed_labels"] = False
            block["train_only"] = block["exclude_from_test"]
            self.parts[name] = block

    def replace_text(self, name, text):
        frame = self.parts[name]
        idx = frame.index[0]
        for table in (self.source, frame):
            table.loc[idx, ["text", "clean_text", "key"]] = [text, text, comparison_key(text)]

    def test_clean_and_order_independent(self):
        result = nl.audit(self.source, self.parts)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["total_pairs"], 12)
        self.assertEqual(len(result["comparisons"]), 3)
        shuffled = {name: frame.iloc[::-1] for name, frame in self.parts.items()}
        self.assertEqual(result["assignment_sha256"],
                         nl.audit(self.source, shuffled)["assignment_sha256"])

    def test_duplicate_source_id(self):
        self.parts["test"].loc[4, "source_id"] = 2
        with self.assertRaisesRegex(ValueError, "Duplicate source"):
            nl.audit(self.source, self.parts)

    def test_missing_row(self):
        self.parts["test"] = self.parts["test"].iloc[:1]
        with self.assertRaisesRegex(ValueError, "Missing, extra"):
            nl.audit(self.source, self.parts)

    def test_modified_label(self):
        self.parts["validation"].loc[2, "labels"] = "positive"
        with self.assertRaisesRegex(ValueError, "modified"):
            nl.audit(self.source, self.parts)

    def test_wrong_partition_tag(self):
        self.parts["validation"].loc[2, "split"] = "train"
        with self.assertRaisesRegex(ValueError, "split tag"):
            nl.audit(self.source, self.parts)

    def test_shared_group(self):
        self.parts["validation"].loc[3, "group_id"] = 5
        report = nl.audit(self.source, self.parts)
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["comparisons"]["train_vs_validation"]["shared_values"]["group_id"], 1)

    def test_protected_group_in_test(self):
        self.parts["test"].loc[4, "group_id"] = 2
        self.parts["test"].loc[4, "train_only"] = True
        with self.assertRaisesRegex(ValueError, "Protected group"):
            nl.audit(self.source, self.parts)

    def test_invalid_mixed_label_flag(self):
        self.parts["train"].loc[1, "has_mixed_labels"] = True
        with self.assertRaisesRegex(ValueError, "Mixed-label"):
            nl.audit(self.source, self.parts)

    def test_token_overlap_despite_punctuation(self):
        self.replace_text("test", "İşıq yoxdur?!?!")
        report = nl.audit(self.source, self.parts)
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["comparisons"]["train_vs_test"]["shared_values"]["token_key"], 1)

    def test_validation_test_near_match(self):
        self.replace_text("test", "Sabah yağış gözlənilir!")
        report = nl.audit(self.source, self.parts)
        self.assertEqual(report["status"], "FAIL")
        match = report["comparisons"]["validation_vs_test"]["matches"][0]
        self.assertEqual((match["left_id"], match["right_id"]), (9, 15))
        self.assertNotIn("Sabah", json.dumps(report))

    def test_upper_bound_matches_exhaustive_search(self):
        left = pd.DataFrame({"source_id": range(4), "key": ["tide", "a" * 20, "şəhər", "abc"]})
        right = pd.DataFrame({"source_id": range(4), "key": ["diet", "a" * 19 + "b", "şəhər", "xyz"]})
        for threshold in (0.5, 0.95, 1.0):
            expected = {
                (i, j) for i, a in enumerate(left["key"]) for j, b in enumerate(right["key"])
                if max(SequenceMatcher(None, a, b, autojunk=False).ratio(),
                       SequenceMatcher(None, b, a, autojunk=False).ratio()) >= threshold
            }
            hits = nl.near_pairs(left, right, threshold)["matches"]
            self.assertEqual({(h["left_id"], h["right_id"]) for h in hits}, expected)

    def test_failure_replaces_stale_pass(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "reports/metrics/news_leakage.json"
            target.parent.mkdir(parents=True)
            target.write_text('{"status":"PASS"}', encoding="utf-8")
            with patch.object(nl, "verified_rows", side_effect=ValueError("stale")):
                with self.assertRaises(ValueError):
                    nl.main(root)
            self.assertEqual(json.loads(target.read_text(encoding="utf-8"))["status"], "FAIL")


if __name__ == "__main__":
    unittest.main()
