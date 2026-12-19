"""Regression tests for Azerbaijani text normalization."""

import unittest

from azlingua.preprocessing.normalization import (
    comparison_key,
    lowercase_az,
    normalize_unicode,
)


class NormalizationTests(unittest.TestCase):
    def test_case_pairs(self):
        self.assertEqual(lowercase_az("I İ ı i"), "ı i ı i")

    def test_decomposed_letters(self):
        self.assertEqual(normalize_unicode("I\u0307 S\u0327 G\u0306"), "İ Ş Ğ")
        self.assertEqual(lowercase_az("I\u0307STƏK"), "istək")

    def test_az_words(self):
        self.assertEqual(lowercase_az("İŞIQ, BAKI, GÖZƏL, ÇÜNKİ"), "işıq, bakı, gözəl, çünki")

    def test_case_sensitive_input(self):
        text = "  ƏLA!\nBu, yaxşı deyil. 😕  "
        self.assertEqual(normalize_unicode(text), text)

    def test_key(self):
        self.assertEqual(comparison_key("  BU\tYAXŞI\nDEYİL!!! 😕 "), "bu yaxşı deyil!!! 😕")

    def test_negation_and_punctuation(self):
        self.assertNotEqual(comparison_key("Yaxşıdır"), comparison_key("Yaxşı deyil"))
        self.assertNotEqual(comparison_key("Əla!"), comparison_key("Əla?"))

    def test_empty(self):
        self.assertEqual(comparison_key(" \t\n"), "")
        self.assertEqual(normalize_unicode(""), "")

    def test_idempotence(self):
        for fn in (normalize_unicode, lowercase_az, comparison_key):
            value = fn("  I\u0307ŞIQ\tYAXŞIDIR! 👩‍💻 ")
            self.assertEqual(fn(value), value)

    def test_invalid_input(self):
        for fn in (normalize_unicode, lowercase_az, comparison_key):
            for value in (None, 42, b"abc"):
                with self.assertRaises(TypeError):
                    fn(value)
