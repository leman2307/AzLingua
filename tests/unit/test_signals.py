"""Tests for emoji sequences and Azerbaijani cue matching."""

import unittest

from azlingua.preprocessing.signals import analyze_signals, negation_cues


class SignalTests(unittest.TestCase):
    def test_sequences(self):
        self.assertEqual(
            analyze_signals("🇦🇿👩‍💻👍🏽❤️1️⃣").emojis,
            ("🇦🇿", "👩‍💻", "👍🏽", "❤️", "1️⃣"),
        )

    def test_repetition(self):
        self.assertEqual(analyze_signals("😂😂😭").emojis, ("😂", "😂", "😭"))

    def test_preserves_text(self):
        text = "Pis deyil!!! 👌"
        self.assertEqual(analyze_signals(text).text, text)

    def test_uppercase(self):
        self.assertEqual(negation_cues("BƏYƏNMİRƏM, İŞLƏMİR"), ("bəyənmirəm", "işləmir"))

    def test_phrase(self):
        self.assertEqual(negation_cues("Heç bir problem yoxdur."), ("heç bir", "yoxdur"))

    def test_boundary(self):
        self.assertEqual(negation_cues("Heç! Bir də?"), ("heç",))

    def test_not_substrings(self):
        self.assertEqual(negation_cues("Yoxlama, yoxsa, alma, dondurma, kitab."), ())

    def test_cues_are_not_polarity(self):
        for text in ("Pis deyil", "Yaxşı deyil"):
            self.assertEqual(negation_cues(text), ("deyil",))

    def test_link(self):
        result = analyze_signals("İşləmir 😕 https://example.az/deyil")
        self.assertEqual(result.negation_cues, ("işləmir",))
        self.assertEqual(result.emojis, ("😕",))

    def test_markup(self):
        result = analyze_signals("<p>Heç<br>nə olmadı 😐</p>", html=True)
        self.assertEqual(result.negation_cues, ("heç nə", "olmadı"))

    def test_empty(self):
        result = analyze_signals("  ")
        self.assertEqual((result.text, result.emojis, result.negation_cues), ("", (), ()))

    def test_invalid(self):
        with self.assertRaises(TypeError):
            analyze_signals(None)
