"""Offline acquisition tests with a miniature CSV and mocked HTTP responses."""

import hashlib
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from azlingua.data import news


class NewsTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = "sentiment,text\nNeutral,İşıq\nPositive,Əla\nNegative,Pis\n".encode()
        spec, _ = news.snapshot(news.PROJECT_ROOT)
        spec.update(rows=3, expected_size_bytes=len(self.data),
                    sha256=hashlib.sha256(self.data).hexdigest(),
                    label_counts={"Neutral": 1, "Positive": 1, "Negative": 1})
        folder = self.root / "configs"
        folder.mkdir()
        (folder / "az_news_sentiment.json").write_text(json.dumps(spec), encoding="utf-8")
        self.spec, self.path = news.snapshot(self.root)

    def archive(self, name="labeled-sentiment.csv"):
        stream = io.BytesIO()
        with ZipFile(stream, "w") as z:
            z.writestr(name, self.data)
        stream.seek(0)
        return stream

    def test_version_and_raw_bytes(self):
        with patch.object(news, "urlopen", return_value=self.archive()) as get:
            path = news.acquire(self.root)
        self.assertIn("datasetVersionNumber=1", get.call_args.args[0].full_url)
        self.assertEqual(path.parent.name, "v1")
        self.assertEqual(path.read_bytes(), self.data)
        self.assertEqual(news.load_news(self.root)["text"].tolist(), ["İşıq", "Əla", "Pis"])

    def test_offline_missing(self):
        with patch.object(news, "urlopen", side_effect=AssertionError):
            with self.assertRaises(FileNotFoundError):
                news.acquire(self.root, offline=True)

    def test_cache_never_downloads(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_bytes(self.data)
        with patch.object(news, "urlopen", side_effect=AssertionError):
            self.assertEqual(news.acquire(self.root), self.path)

    def test_corrupt_cache_is_preserved(self):
        self.path.parent.mkdir(parents=True)
        damaged = self.data[:-1] + b"!"
        self.path.write_bytes(damaged)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            news.acquire(self.root)
        self.assertEqual(self.path.read_bytes(), damaged)

    def test_unexpected_archive(self):
        for response in (self.archive("../wrong.csv"), io.BytesIO(b"<html>")):
            with patch.object(news, "urlopen", return_value=response):
                with self.assertRaises(ValueError):
                    news.acquire(self.root)
            self.assertFalse(self.path.exists())

    def test_bad_download_never_published(self):
        with patch.object(news, "download", return_value=self.data[:-1]):
            with self.assertRaisesRegex(ValueError, "size"):
                news.acquire(self.root)
        self.assertFalse(self.path.exists())

    def test_metadata_mismatch(self):
        for field, value in (("rows", 99), ("columns", ["other"]), ("label_counts", {})):
            with self.subTest(field=field), self.assertRaises(ValueError):
                news.verify(self.data, {**self.spec, field: value})


if __name__ == "__main__":
    unittest.main()
