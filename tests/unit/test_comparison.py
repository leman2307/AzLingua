"""Exercise report merging without depending on local reports or artifacts."""

import csv
import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from azlingua.evaluation.comparison import NAMES, SOURCES, compare, main


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        base = dict(dataset="synthetic_az_sentiment_v1", train_rows=12, validation_rows=6)
        env = dict(python_version="3", sklearn_version="1", platform="Windows")
        labels = ["negative", "neutral", "positive"]
        fit = dict(fit_ms=[1, 3], median_fit_ms=2, metrics=dict(
            samples=6, label_order=labels, accuracy=0.5, macro_precision=0.4,
            macro_recall=0.5, macro_f1=0.3))
        pred = dict(serialized_bytes=1024,
                    single=dict(batch_size=1, calls=6, median_ms=1, p95_ms=2, median_ms_per_text=1),
                    batch=dict(batch_size=6, calls=1, median_ms=3, p95_ms=4, median_ms_per_text=0.5))
        artifact = dict(**env, joblib_version="1", classes=labels, verified=True, serialized_bytes=1024)
        self.train = dict(**base, **env, evaluation_split="validation",
                          timing={"measured_fits_per_model": 2},
                          results={n: deepcopy(fit) for n in NAMES})
        self.infer = dict(**base, **env, joblib_version="1", size_format="joblib",
                          timing={"repeats_per_request": 1},
                          results={n: deepcopy(pred) for n in reversed(NAMES)})
        self.saved = dict(**base, results={n: deepcopy(artifact) for n in NAMES})
        self.inputs = (self.train, self.infer, self.saved)

    def test_join_by_name_and_units(self):
        self.infer["results"]["dummy"]["single"]["p95_ms"] = 12
        rows = compare(*self.inputs)
        self.assertEqual(len(rows), 7)
        self.assertEqual(rows[0]["model"], "dummy")
        self.assertEqual(rows[0]["single_p95_ms"], 12)
        self.assertEqual(rows[0]["size_kib"], 1)
        self.assertEqual(rows[0]["batch_ms_per_text"], 0.5)

    def test_missing_model(self):
        self.infer["results"].pop("dummy")
        with self.assertRaisesRegex(ValueError, "Model set"):
            compare(*self.inputs)

    def test_mismatched_inputs(self):
        for key, value in (("dataset", "other"), ("evaluation_split", "test"),
                           ("validation_rows", 7), ("sklearn_version", "other")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare({**self.train, key: value}, self.infer, self.saved)

    def test_invalid_artifact(self):
        for key, value in (("verified", False), ("serialized_bytes", 99), ("classes", [])):
            saved = deepcopy(self.saved)
            saved["results"]["dummy"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare(self.train, self.infer, saved)

    def test_invalid_timings(self):
        for key, value in (("p95_ms", 0), ("calls", 0), ("median_ms", float("nan"))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                infer = deepcopy(self.infer)
                infer["results"]["dummy"]["single"][key] = value
                compare(self.train, infer, self.saved)

    def test_bad_training_median(self):
        self.train["results"]["dummy"]["median_fit_ms"] = 1
        with self.assertRaisesRegex(ValueError, "training time"):
            compare(*self.inputs)

    def test_json_and_csv_agree(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "reports/metrics"
            folder.mkdir(parents=True)
            for name, data in zip(SOURCES, self.inputs, strict=True):
                (folder / f"synthetic_{name}.json").write_text(json.dumps(data), encoding="utf-8")
            main(Path(tmp))
            path = folder / "synthetic_model_comparison.json"
            rows = json.loads(path.read_text(encoding="utf-8"))["results"]
            with path.with_suffix(".csv").open(encoding="utf-8", newline="") as stream:
                csv_rows = list(csv.DictReader(stream))
            self.assertEqual(csv_rows, [{k: str(v) for k, v in r.items()} for r in rows])


if __name__ == "__main__":
    unittest.main()
