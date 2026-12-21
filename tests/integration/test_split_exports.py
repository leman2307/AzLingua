"""Check the local split artifacts without printing any dataset text."""

import hashlib
import json
import unittest

import pandas as pd

from azlingua.data.loader import PROJECT_ROOT
from azlingua.data.splitting import assign_splits
from azlingua.utils.seed import RANDOM_SEED

NAMES = ("train", "validation", "test")


class SplitExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        grouped = PROJECT_ROOT / "data/interim/localdoc/grouped.parquet"
        folder = PROJECT_ROOT / "data/processed/localdoc"
        paths = {name: folder / f"{name}.parquet" for name in NAMES}
        if not grouped.exists() and not any(p.exists() for p in paths.values()):
            raise unittest.SkipTest("LocalDoc artifacts unavailable")
        cls.original = pd.read_parquet(grouped)
        cls.parts = {name: pd.read_parquet(path) for name, path in paths.items()}
        cls.rows = pd.concat(cls.parts.values(), ignore_index=True)
        report = PROJECT_ROOT / "reports/metrics/localdoc_splits.json"
        cls.report = json.loads(report.read_text(encoding="utf-8-sig"))

    def test_file_membership_and_isolation(self):
        for name, part in self.parts.items():
            self.assertFalse(part.empty)
            self.assertTrue(part["split"].eq(name).all())
        self.assertTrue(self.rows["source_id"].is_unique)
        self.assertTrue(self.rows["key"].is_unique)
        self.assertTrue(self.rows.groupby("group_id")["split"].nunique().eq(1).all())

    def test_reconstructed_dataset(self):
        actual = self.rows.sort_values("source_id").reset_index(drop=True)
        self.assertTrue(actual.equals(assign_splits(self.original, seed=RANDOM_SEED)))

    def test_protected_groups(self):
        groups = self.original.groupby("group_id")
        protected = groups["exclude_from_test"].any() | groups["labels"].nunique().gt(1)
        mask = self.rows["group_id"].isin(protected.index[protected])
        self.assertEqual(int(mask.sum()), self.report["train_only_rows"])
        self.assertTrue(self.rows.loc[mask, "split"].eq("train").all())

    def test_report_counts(self):
        report = self.report
        self.assertEqual(report["seed"], RANDOM_SEED)
        self.assertEqual(report["rows"], len(self.rows))
        self.assertEqual(report["groups"], self.rows["group_id"].nunique())
        for name, part in self.parts.items():
            stats = report["splits"][name]
            self.assertEqual(stats["rows"], len(part))
            self.assertEqual(stats["groups"], part["group_id"].nunique())
            self.assertEqual(stats["classes"], part["labels"].value_counts().to_dict())
            self.assertEqual(stats["percent"], round(100 * len(part) / len(self.rows), 4))

    def test_assignment_fingerprint(self):
        digest = hashlib.sha256(b"source_id,group_id,split\n")
        for row in self.rows.sort_values("source_id").itertuples():
            line = f"{row.source_id},{row.group_id},{row.split}\n"
            digest.update(line.encode("utf-8"))
        self.assertEqual(digest.hexdigest(), self.report["assignment_sha256"])
