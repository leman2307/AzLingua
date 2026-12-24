"""Character TF-IDF checks using synthetic texts only."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import issparse
from sklearn.base import clone

from azlingua.training.char_tfidf import (
    build_char_tfidf,
    prepare_char_text,
    run_synthetic_check,
)
from azlingua.training.word_tfidf import build_word_tfidf


class CharacterTfidfTests(unittest.TestCase):
    def test_az_preprocessing(self):
        text = "İŞIQ I\u0307Ş yaxşı deyil! 👍🏽 https://example.com"
        self.assertEqual(prepare_char_text(text), "işıq iş yaxşı deyil 👍🏽")

    def test_word_boundaries(self):
        grams = build_char_tfidf().build_analyzer()("kitab yaxşı")
        self.assertIn(" ki", grams)
        self.assertIn("ab ", grams)
        self.assertNotIn("b y", grams)
        self.assertTrue(all(3 <= len(g) <= 5 for g in grams))

    def test_shared_stem(self):
        texts = ["kitab"]
        word = build_word_tfidf().fit(texts)
        char = build_char_tfidf().fit(texts)
        self.assertEqual(word.transform(["kitablar"]).nnz, 0)
        self.assertGreater(char.transform(["kitablar"]).nnz, 0)

    def test_validation_does_not_change_features(self):
        v = build_char_tfidf().fit(["yaxşı xidmət", "gözəl gün"])
        vocab, idf = v.vocabulary_.copy(), v.idf_.copy()
        matrix = v.transform(["xidmətlər", "zzz", ""])
        self.assertGreater(matrix[0:1].nnz, 0)
        self.assertEqual(matrix[1:].nnz, 0)
        self.assertEqual(v.vocabulary_, vocab)
        np.testing.assert_array_equal(v.idf_, idf)

    def test_sparse_and_normalized(self):
        x = build_char_tfidf().fit_transform(["çox yaxşı", "pis deyil"])
        self.assertTrue(issparse(x))
        self.assertEqual(x.dtype, np.float32)
        self.assertTrue(np.isfinite(x.data).all())
        np.testing.assert_allclose(x.multiply(x).sum(axis=1), 1.0, atol=1e-6)

    def test_clone_and_custom_range(self):
        v = clone(build_char_tfidf(ngram_range=(3, 3)))
        v.fit(["məhsul xidmət"])
        self.assertTrue(all(len(g) == 3 for g in v.vocabulary_))

    def test_synthetic_comparison(self):
        with patch("pandas.read_parquet", side_effect=AssertionError("External data")):
            report = run_synthetic_check()
        self.assertEqual(report["word"]["validation"]["zero_row_indices"], [0, 3])
        char = report["char_wb"]
        self.assertEqual(char["train"]["shape"][0], 12)
        self.assertEqual(char["validation"]["shape"][0], 6)
        self.assertEqual(char["train"]["shape"][1], char["validation"]["shape"][1])
        self.assertEqual(char["validation"]["zero_row_indices"], [])
        self.assertTrue(all(report["char_matches_for_zero_word_rows"].values()))
