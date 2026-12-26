"""Synthetic unit tests for headline grouping and stratified split export."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from azlingua.data import news_split as ns
from azlingua.preprocessing.normalization import comparison_key


def headlines(texts, labels=None, protected=()):
    return pd.DataFrame({
        "source_id": [10 + 3 * i for i in range(len(texts))],
        "text": texts,
        "clean_text": texts,
        "key": [comparison_key(t) for t in texts],
        "labels": labels if labels is not None else ["neutral"] * len(texts),
        "exclude_from_test": [i in protected for i in range(len(texts))],
    })


def balanced_rows():
    labels = [label for label in ns.LABELS for _ in range(20)]
    return headlines([f"Xəbər {i}" for i in range(60)], labels, protected=(0, 20, 40))


class NewsSplitTests(unittest.TestCase):
    def test_similar_headlines_merge(self):
        text = "Bakıda yeni kitab sərgisinin açılışı sabah keçiriləcək"
        rows, stats = ns.group_headlines(headlines([text, text + "dir"]))
        self.assertEqual(stats["matched_pairs"], 1)
        self.assertEqual(rows["group_id"].tolist(), [10, 10])

    def test_identical_tokens_merge_without_candidates(self):
        with patch.object(ns, "candidate_pairs", return_value=[]):
            rows, _ = ns.group_headlines(headlines(["İŞIQ var!", "işıq var?"]))
        self.assertEqual(rows["group_id"].nunique(), 1)

    def test_transitive_group_and_review_protection(self):
        base = "Bakıda yeni kitab sərgisinin açılışı sabah keçiriləcək"
        frame = headlines([base, base + " 1", base + " 2"], protected=(2,))
        with patch.object(ns, "candidate_pairs", return_value=[(1, 2), (0, 1)]):
            rows, _ = ns.group_headlines(frame.iloc[::-1])
        self.assertEqual(rows["group_id"].tolist(), [10, 10, 10])
        self.assertEqual(int(rows["exclude_from_test"].sum()), 1)
        self.assertTrue(rows["train_only"].all())
        self.assertTrue(ns.allocate_groups(rows)["split"].eq("train").all())

    def test_mixed_label_group_stays_in_training(self):
        frame = headlines(["Yeni qərar!", "Yeni qərar?"], ["negative", "positive"])
        rows, _ = ns.group_headlines(frame)
        self.assertTrue(rows["has_mixed_labels"].all())
        self.assertTrue(ns.allocate_groups(rows)["split"].eq("train").all())

    def test_tokenless_text_rejected(self):
        with self.assertRaisesRegex(ValueError, "Empty token"):
            ns.group_headlines(headlines(["!!!"]))

    def test_balanced_singletons_and_complete_coverage(self):
        frame = balanced_rows()
        grouped, _ = ns.group_headlines(frame)
        result = ns.allocate_groups(grouped)
        self.assertCountEqual(result["source_id"], frame["source_id"])
        self.assertEqual(result["group_id"].nunique(), 60)
        for part, count in (("train", 14), ("validation", 3), ("test", 3)):
            block = result.loc[result["split"].eq(part)]
            self.assertEqual(block["labels"].value_counts().to_dict(),
                             dict.fromkeys(ns.LABELS, count))
        self.assertTrue(result.loc[result["exclude_from_test"], "split"].eq("train").all())

    def test_whole_groups_and_deterministic_assignment(self):
        frame = balanced_rows()
        duplicate = frame.iloc[[5]].copy()
        duplicate["source_id"] = 999
        frame = pd.concat([frame, duplicate], ignore_index=True)
        first, _ = ns.group_headlines(frame)
        second, _ = ns.group_headlines(frame.sample(frac=1, random_state=17))
        a = ns.allocate_groups(first, seed=42)
        b = ns.allocate_groups(second, seed=42)
        pd.testing.assert_frame_equal(a, b)
        self.assertTrue(a.groupby("group_id")["split"].nunique().eq(1).all())
        self.assertEqual(a.loc[a["source_id"].eq(999), "group_id"].item(), 25)

    def test_export_uses_only_temporary_synthetic_data(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            relative = Path("az_news_sentiment/v1")
            folder = root / "data/interim" / relative
            folder.mkdir(parents=True)
            balanced_rows().to_parquet(folder / "headlines.parquet", index=False)
            spec = {"version": 1, "dataset_id": "az_news_sentiment", "sha256": "fixture"}
            with patch.object(ns, "snapshot", return_value=(spec, None)), patch("builtins.print"):
                ns.main(root)
            report = json.loads((root / "reports/metrics/news_splits.json").read_text(encoding="utf-8"))
            self.assertEqual(report["rows"], 60)
            self.assertEqual(report["train_only_rows"], 3)
            frames = []
            for part in ("train", "validation", "test"):
                data = pd.read_parquet(root / "data/processed" / relative / f"{part}.parquet")
                self.assertEqual(len(data), report["splits"][part]["rows"])
                self.assertTrue(data["split"].eq(part).all())
                frames.append(data)
            combined = pd.concat(frames)
            self.assertTrue(combined["source_id"].is_unique)
            self.assertEqual(len(combined), 60)


if __name__ == "__main__":
    unittest.main()
