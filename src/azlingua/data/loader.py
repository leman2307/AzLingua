"""Read verified raw snapshots without cleaning, relabeling or splitting."""

import hashlib
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def load_dataset(
    dataset_id: str = "localdoc_sentiment",
    split: str = "train",
    *,
    root: Path = PROJECT_ROOT,
) -> pd.DataFrame:
    """Load one pinned local split, preserving its original columns and row order."""
    root = Path(root).resolve()
    config = root / "configs" / "datasets.json"
    datasets = json.loads(config.read_text(encoding="utf-8-sig"))["datasets"]
    if dataset_id not in datasets:
        raise ValueError(f"Unknown dataset {dataset_id!r}. Choose from {list(datasets)}")
    dataset = datasets[dataset_id]
    splits = {item["split"]: item for item in dataset["files"]}
    if split not in splits:
        raise ValueError(f"Unknown split {split!r} for {dataset_id}. Use {list(splits)}")
    spec = splits[split]
    path = (root / dataset["local_directory"] / spec["local_name"]).resolve()
    if not path.is_relative_to((root / "data/raw").resolve()):
        raise ValueError("Dataset path must stay under data/raw")
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing. Run python scripts/download_datasets.py")
    if path.stat().st_size != spec["expected_size_bytes"]:
        raise ValueError(f"Unexpected file size for {path.name}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {path.name}")

    if dataset["format"] == "parquet":
        frame = pd.read_parquet(path, engine="pyarrow")
    elif dataset["format"] == "csv":
        # Keep empty fields and literal strings such as NA for explicit inspection.
        frame = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    else:
        raise ValueError(f"Unsupported format: {dataset['format']}")

    if set(frame.columns) != set(dataset["columns"].values()):
        raise ValueError(f"Unexpected columns: {list(frame.columns)}")
    if len(splits) == 1 and len(frame) != dataset["published_records"]:
        raise ValueError(f"Unexpected row count: {len(frame)}")
    return frame
