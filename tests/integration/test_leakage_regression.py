"""Replay the LocalDoc leakage regression using local artifacts only."""

import hashlib
import json
import runpy
import unittest

import pandas as pd

from azlingua.data.loader import PROJECT_ROOT
from azlingua.data.splitting import assign_splits
from azlingua.preprocessing.global_matches import find_edges
from azlingua.preprocessing.normalization import comparison_key


def fingerprint(rows):
    fields = ["source_id", "group_id", "split"]
    text = rows.sort_values("source_id")[fields].to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_report(name):
    path = PROJECT_ROOT / "reports/metrics" / f"localdoc_{name}.json"
    return json.loads(path.read_text(encoding="utf-8-sig"))


def run_audit(name):
    path = PROJECT_ROOT / "scripts" / f"{name}.py"
    return runpy.run_path(str(path))["audit"]


class LeakageRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        interim = PROJECT_ROOT / "data/interim/localdoc"
        folder = PROJECT_ROOT / "data/processed/localdoc"
        paths = {n: folder / f"{n}.parquet" for n in ("train", "validation", "test")}
        if not (interim / "grouped.parquet").exists() and not any(
            path.exists() for path in paths.values()
        ):
            raise unittest.SkipTest("LocalDoc artifacts unavailable")

        cls.parts = {n: pd.read_parquet(path) for n, path in paths.items()}
        cls.grouped = pd.read_parquet(interim / "grouped.parquet")
        cls.retained = pd.read_parquet(interim / "retained.parquet")
        cls.current = pd.concat(cls.parts.values()).set_index("source_id").sort_index()
        cls.report = read_report("remediation")
        old = cls.grouped.assign(
            group_id=cls.grouped["baseline_group_id"],
            exclude_from_test=cls.grouped["baseline_excluded"],
        ).drop(columns=["baseline_group_id", "baseline_excluded"])
        cls.before = assign_splits(old).set_index("source_id").sort_index()
        cls.edges = pd.read_parquet(interim / "near_duplicate_pairs.parquet")

    def test_source_records_and_labels_preserved(self):
        source = self.retained.set_index("source_id").sort_index()
        self.assertEqual(len(source), 41723)
        self.assertTrue(self.current[source.columns].equals(source))

    def test_assignment_history(self):
        self.assertEqual(self.report["status"], "APPLIED")
        self.assertEqual(
            fingerprint(self.before.reset_index()), self.report["baseline_assignment_sha256"]
        )
        self.assertEqual(
            fingerprint(self.current.reset_index()), self.report["assignment_sha256"]
        )

    def test_only_eleven_holdout_rows_moved_to_train(self):
        changed = self.before["split"].ne(self.current["split"])
        moves = self.before.loc[changed, "split"].value_counts().to_dict()
        self.assertEqual(moves, {"validation": 6, "test": 5})
        self.assertEqual(moves, self.report["moved_to_train"])
        self.assertTrue(self.current.loc[changed, "split"].eq("train").all())

    def test_original_eleven_crossings_are_resolved(self):
        left = self.edges["source_id_a"]
        right = self.edges["source_id_b"]
        self.assertEqual(len(self.edges), 111)
        self.assertTrue(left.isin(self.current.index).all())
        self.assertTrue(right.isin(self.current.index).all())
        crossed = left.map(self.before["split"]).ne(right.map(self.before["split"]))
        self.assertEqual(int(crossed.sum()), 11)
        components = left[crossed].map(self.current["group_id"])
        self.assertEqual(components.nunique(), 10)
        for field in ("group_id", "split"):
            values = self.current[field]
            self.assertTrue(left.map(values).eq(right.map(values)).all())
        affected = self.current["group_id"].isin(components)
        self.assertTrue(self.current.loc[affected, "split"].eq("train").all())
        self.assertTrue(
            self.current.loc[~affected, "split"].equals(self.before.loc[~affected, "split"])
        )

    def test_recompute_global_matches(self):
        keys = self.current["text"].map(comparison_key)
        self.assertTrue(keys.is_unique)
        ids = dict(zip(keys, keys.index, strict=True))
        found = {(ids[a], ids[b]): score for a, b, score in find_edges(keys)}
        saved = {
            (r.source_id_a, r.source_id_b): r.similarity
            for r in self.edges.itertuples()
        }
        self.assertEqual(len(found), 111)
        self.assertEqual(found, saved)

    def test_exact_and_cleaned_audit(self):
        report = run_audit("audit_split_overlap")(self.parts, self.grouped)
        self.assertEqual(report["exact_and_group_checks"], "PASS")
        self.assertFalse(report["cleaning_review_required"])
        self.assertEqual(report["protected_rows"], 40)
        self.assertEqual(report, read_report("split_overlap"))

    def test_independent_cross_split_audit(self):
        report = run_audit("audit_cross_split_near_duplicates")(PROJECT_ROOT)
        self.assertEqual(report["total_matches"], 0)
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report, read_report("cross_split_near_duplicates"))
