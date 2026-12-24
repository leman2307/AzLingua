"""Synthetic regression tests for Azerbaijani word TF-IDF."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import issparse
from sklearn.base import clone

from azlingua.training.word_tfidf import (
    build_word_tfidf,
    run_synthetic_check,
    tokenize_az,
)


class WordTfidfTests(unittest.TestCase):
    def test_case_and_nfc(self):
        self.assertEqual(tokenize_az("İŞIQ İŞ I\u0307Ş"), ["işıq", "iş", "iş"])

    def test_emoji_order_and_url_removal(self):
        self.assertEqual(
            tokenize_az("Əla👍🏽 https://example.com pis 👩‍💻"),
            ["əla", "👍🏽", "pis", "👩‍💻"],
        )

    def test_negation_bigram(self):
        vectorizer = build_word_tfidf()
        vectorizer.fit(["Yaxşı deyil!", "O gəlmədi."])
        self.assertIn("yaxşı deyil", vectorizer.vocabulary_)
        self.assertIn("o gəlmədi", vectorizer.vocabulary_)

    def test_validation_cannot_change_vocabulary_or_idf(self):
        v = build_word_tfidf().fit(["əla xidmət", "pis xidmət"])
        vocab, idf = v.vocabulary_.copy(), v.idf_.copy()
        matrix = v.transform(["yeni xidmət", "naməlum", ""])
        self.assertNotIn("yeni", v.vocabulary_)
        self.assertEqual(v.vocabulary_, vocab)
        np.testing.assert_array_equal(v.idf_, idf)
        self.assertEqual(np.diff(matrix.tocsr().indptr).tolist(), [1, 0, 0])

    def test_sparse_normalized_weights(self):
        x = build_word_tfidf().fit_transform(["əla xidmət", "razı deyiləm"])
        self.assertTrue(issparse(x))
        self.assertEqual(x.dtype, np.float32)
        self.assertTrue(np.isfinite(x.data).all())
        np.testing.assert_allclose(x.multiply(x).sum(axis=1), 1.0, atol=1e-6)

    def test_unigram_only_clone(self):
        v = clone(build_word_tfidf(ngram_range=(1, 1)))
        v.fit(["sürətli xidmət"])
        self.assertEqual(set(v.vocabulary_), {"sürətli", "xidmət"})

    def test_synthetic_only(self):
        with patch("pandas.read_parquet", side_effect=AssertionError("External data")):
            report = run_synthetic_check()
        self.assertEqual(report["train"]["shape"][0], 12)
        self.assertEqual(report["validation"]["shape"][0], 6)
        self.assertEqual(report["train"]["shape"][1], report["validation"]["shape"][1])
        self.assertEqual(report["train"]["zero_row_indices"], [])
        self.assertEqual(report["validation"]["zero_row_indices"], [0, 3])
