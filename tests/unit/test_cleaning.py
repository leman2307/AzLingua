import unittest

from azlingua.preprocessing.cleaning import clean_text, normalize_whitespace


class CleaningTests(unittest.TestCase):
    def test_spaces(self):
        self.assertEqual(normalize_whitespace(" \tA\nB\u00a0C "), "A B C")

    def test_url(self):
        self.assertEqual(clean_text("Bax https://example.az/a?q=1 sonra"), "Bax sonra")

    def test_www(self):
        self.assertEqual(clean_text("WWW.example.az əla"), "əla")

    def test_html(self):
        value = "<p>Əla &amp; rahat</p><p>Çox<br>yaxşı</p>"
        self.assertEqual(clean_text(value, html=True), "Əla & rahat Çox yaxşı")

    def test_hidden(self):
        self.assertEqual(clean_text("A<script>x</script>B<style>x</style>", html=True), "A B")

    def test_plain(self):
        self.assertEqual(clean_text("2 < 3 və 6 > 5 <3"), "2 < 3 və 6 > 5 <3")

    def test_url_option(self):
        self.assertEqual(clean_text("https://example.az", urls=False), "https://example.az")

    def test_semantics(self):
        value = "I\u0307ŞIQ yaxşı deyil!!! 😕"
        self.assertEqual(clean_text(value), "İŞIQ yaxşı deyil!!! 😕")

    def test_punctuation(self):
        self.assertEqual(clean_text("https://example.az/a!!!😊"), "!!!😊")

    def test_email(self):
        self.assertEqual(clean_text("info@example.az"), "info@example.az")

    def test_empty(self):
        for value in ("", "   ", "https://example.az"):
            self.assertEqual(clean_text(value), "")

    def test_invalid(self):
        with self.assertRaises(TypeError):
            clean_text(None)

    def test_repeat(self):
        value = clean_text(" 🧡  Bu\tpis deyil! www.example.az  ")
        self.assertEqual(clean_text(value), value)
