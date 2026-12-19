"""Download and verify pinned raw datasets without modifying existing files."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = (ROOT / "data/raw").resolve()


def verify(path: Path, spec: dict) -> None:
    if path.stat().st_size != spec["expected_size_bytes"]:
        raise ValueError(f"Size mismatch: {path}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != spec["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}")


def fetch(dataset: dict, spec: dict) -> Path:
    """Verify cached files or download to a temporary file before publishing."""
    path = (ROOT / dataset["local_directory"] / spec["local_name"]).resolve()
    if not path.is_relative_to(RAW):
        raise ValueError(f"Unexpected destination: {path}")
    if path.exists():
        verify(path, spec)
        return path

    url = (
        f"https://huggingface.co/datasets/{dataset['repository']}"
        f"/resolve/{dataset['revision']}/{spec['remote_path']}"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as out:
        temp = Path(out.name)
    try:
        print(f"Downloading {spec['remote_path']}")
        with urlopen(url, timeout=60) as response, temp.open("wb") as out:
            while chunk := response.read(256 * 1024):
                out.write(chunk)
                if out.tell() > spec["expected_size_bytes"]:
                    raise ValueError(f"Unexpected download size: {path}")
        verify(temp, spec)
        temp.rename(path)
    finally:
        temp.unlink(missing_ok=True)
    return path


def main() -> None:
    config = json.loads((ROOT / "configs/datasets.json").read_text(encoding="utf-8-sig"))
    for name, dataset in config["datasets"].items():
        total = 0
        for spec in dataset["files"]:
            path = fetch(dataset, spec)
            if dataset["format"] == "parquet":
                frame = pd.read_parquet(path, engine="pyarrow")
            elif dataset["format"] == "csv":
                # Preserve literal strings such as "NA" for the later quality audit.
                frame = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
            else:
                raise ValueError(f"Unsupported format for {name}")
            if set(frame.columns) != set(dataset["columns"].values()):
                raise ValueError(f"Unexpected columns in {path}: {list(frame.columns)}")
            total += len(frame)
            print(f"{name}/{spec['split']}: {len(frame):,} rows | SHA-256 and schema OK")
        if total != dataset["published_records"]:
            raise ValueError(f"{name}: unexpected row count {total}")
    print("All configured datasets verified.")


if __name__ == "__main__":
    main()
