"""Check configuration, provenance and parameter propagation."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from azlingua.training import experiment as exp
from azlingua.training.experiment_config import (
    fingerprint, load_config, reproducibility, validate_config,
)


class ExperimentConfigTests(unittest.TestCase):
    def test_invalid_seed_and_fold_count(self):
        for key, value in (("seed", True), ("seed", -1), ("seed", 2**32),
                           ("n_splits", 1), ("n_splits", 4)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_config({**load_config(), key: value})

    def test_rejects_unknown_data_source_before_training(self):
        with TemporaryDirectory() as tmp, patch.object(exp, "fit_candidates") as fit:
            path = Path(tmp) / "invalid.json"
            path.write_text(json.dumps({**load_config(), "dataset": "external"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                exp.run_synthetic_experiment(path)
            fit.assert_not_called()

    def test_invalid_grid_values(self):
        for values in ([], [True], [0], [-1], [float("nan")], [1, 1.0]):
            config = load_config()
            config["parameters"]["linear_svm"]["classifier__C"] = values
            with self.subTest(values=values), self.assertRaises(ValueError):
                validate_config(config)

    def test_invalid_ngrams(self):
        for ranges in ([], [[0, 2]], [[3, 2]], [[1]], [[1, 2], [1, 2]]):
            config = load_config()
            config["ngrams"]["word"] = ranges
            with self.subTest(ranges=ranges), self.assertRaises(ValueError):
                validate_config(config)

    def test_fingerprint_preserves_candidate_order(self):
        self.assertEqual(fingerprint({"a": 1, "b": 2}), fingerprint({"b": 2, "a": 1}))
        self.assertNotEqual(fingerprint([1, 2]), fingerprint([2, 1]))

    def test_data_fingerprint_tracks_row_content(self):
        train, val = exp.synthetic_frames()
        before = reproducibility(load_config(), train, val)
        train.loc[0, "text"] += "!"
        after = reproducibility(load_config(), train, val)
        self.assertNotEqual(before["data_sha256"], after["data_sha256"])
        self.assertEqual(before["config_sha256"], after["config_sha256"])

    def test_custom_seed_folds_and_grid_are_used(self):
        config = load_config()
        config.update(seed=7, n_splits=2)
        config["parameters"]["linear_svm"]["classifier__C"] = [0.25]
        config["ngrams"]["word"] = [[1, 1]]
        train, _ = exp.synthetic_frames()
        with patch.object(exp, "grouped_folds", wraps=exp.grouped_folds) as split:
            models, folds = exp.fit_candidates(train, config)
        self.assertEqual(split.call_args.kwargs["seed"], 7)
        self.assertEqual(len(folds), 2)
        svm, selection = models["linear_svm/word"]
        self.assertEqual(selection["candidates"], 1)
        self.assertEqual(svm.named_steps["classifier"].random_state, 7)
        self.assertEqual(svm.named_steps["classifier"].C, 0.25)
        self.assertEqual(svm.named_steps["tfidf"].ngram_range, (1, 1))


if __name__ == "__main__":
    unittest.main()
