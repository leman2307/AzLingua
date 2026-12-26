"""Acquire and read the pinned Kaggle news snapshot without altering its rows."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

import pandas as pd

from azlingua.data.loader import PROJECT_ROOT

ID = "az_news_sentiment"
MAX_ARCHIVE = 2_000_000


def snapshot(root):
    manifest = Path(root) / "configs" / f"{ID}.json"
    spec = json.loads(manifest.read_text(encoding="utf-8-sig"))
    version = spec["version"]
    if type(version) is not int or version < 1 or spec["dataset_id"] != ID:
        raise ValueError("Invalid dataset ID or version")
    base = (Path(root) / "data/raw" / ID / f"v{version}").resolve()
    path = (base / spec["filename"]).resolve()
    if path.parent != base or path.name != spec["filename"]:
        raise ValueError("Invalid CSV filename")
    return spec, path


def download(spec):
    url = ("https://www.kaggle.com/api/v1/datasets/download/"
           f"{spec['repository']}?datasetVersionNumber={spec['version']}")
    request = Request(url, headers={"User-Agent": "AzLingua-dataset-research"})
    with urlopen(request, timeout=60) as response:
        raw = response.read(MAX_ARCHIVE + 1)
    if len(raw) > MAX_ARCHIVE:
        raise ValueError("Archive exceeds the configured size limit")
    try:
        with ZipFile(io.BytesIO(raw)) as archive:
            if archive.namelist() != [spec["filename"]]:
                raise ValueError("Unexpected archive contents")
            member = archive.getinfo(spec["filename"])
            if member.file_size != spec["expected_size_bytes"]:
                raise ValueError("Unexpected CSV size in archive")
            return archive.read(member)
    except BadZipFile as error:
        raise ValueError("Kaggle response is not a valid ZIP archive") from error


def verify(payload, spec):
    if len(payload) != spec["expected_size_bytes"]:
        raise ValueError("CSV size mismatch")
    if hashlib.sha256(payload).hexdigest() != spec["sha256"]:
        raise ValueError("CSV SHA-256 mismatch")
    frame = pd.read_csv(io.BytesIO(payload), encoding="utf-8-sig", keep_default_na=False)
    if list(frame.columns) != spec["columns"] or len(frame) != spec["rows"]:
        raise ValueError("Unexpected CSV schema or row count")
    if frame["sentiment"].value_counts().to_dict() != spec["label_counts"]:
        raise ValueError("Unexpected raw label counts")
    return frame


def load_news(root: Path = PROJECT_ROOT) -> pd.DataFrame:
    """Offline read. Preserve the original casing, columns, duplicates and order."""
    spec, path = snapshot(root)
    return verify(path.read_bytes(), spec)


def acquire(root: Path = PROJECT_ROOT, *, offline=False):
    spec, path = snapshot(root)
    cached = path.exists()
    if not cached:
        if offline:
            raise FileNotFoundError(f"Missing snapshot: {path}")
        payload = download(spec)
        verify(payload, spec)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as stream:
            temp = Path(stream.name)
        try:
            temp.write_bytes(payload)
            # Publish without overwriting another process's snapshot.
            try:
                if os.name == "nt":
                    temp.rename(path)
                else:
                    path.hardlink_to(temp)
            except FileExistsError:
                pass
        finally:
            temp.unlink(missing_ok=True)
    frame = load_news(root)
    print(f"{ID} v{spec['version']} | {'cached' if cached else 'downloaded'} | verified")
    print(f"{len(frame)} rows | {path.stat().st_size} bytes | SHA-256 OK")
    print(frame["sentiment"].value_counts().sort_index().to_dict())
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Verify a local copy only")
    print(acquire(offline=parser.parse_args().offline))
