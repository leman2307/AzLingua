"""Load only the two development partitions of LocalDoc sentiment data."""

import json
from pathlib import Path

import pandas as pd

from azlingua.data.loader import PROJECT_ROOT
from azlingua.preprocessing.normalization import comparison_key

LABELS = ("negative", "neutral", "positive")
COLUMNS = [
    "source_id", "group_id", "text", "labels", "key", "split",
    "exclude_from_test", "has_mixed_labels",
]


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _validate(frame, name, stats):
    if frame.empty or frame.isna().any().any():
        raise ValueError(f"Empty partition or missing values in {name}")
    if not frame["split"].eq(name).all():
        raise ValueError(f"Incorrect partition tag in {name}")
    for col in ("source_id", "group_id"):
        if not pd.api.types.is_integer_dtype(frame[col]):
            raise ValueError(f"Expected integer {col} in {name}")
    for col in ("exclude_from_test", "has_mixed_labels"):
        if not pd.api.types.is_bool_dtype(frame[col]):
            raise ValueError(f"Expected boolean {col} in {name}")
    if not frame["source_id"].is_unique or not frame["key"].is_unique:
        raise ValueError(f"Duplicate ID or key in {name}")
    if not frame["text"].map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError(f"Invalid text in {name}")
    if not frame["text"].map(comparison_key).eq(frame["key"]).all():
        raise ValueError(f"Stale comparison key in {name}")

    counts = frame["labels"].value_counts().to_dict()
    if set(counts) != set(LABELS) or counts != stats["classes"]:
        raise ValueError(f"Class mismatch in {name}")
    if len(frame) != stats["rows"] or frame["group_id"].nunique() != stats["groups"]:
        raise ValueError(f"Size mismatch in {name}")
    groups = frame.groupby("group_id")
    if not groups["source_id"].transform("min").eq(frame["group_id"]).all():
        raise ValueError(f"Invalid group identifiers in {name}")
    mixed = groups["labels"].transform("nunique").gt(1)
    if not mixed.eq(frame["has_mixed_labels"]).all():
        raise ValueError(f"Invalid mixed-label flags in {name}")
    if name == "validation" and (mixed | frame["exclude_from_test"]).any():
        raise ValueError("Protected row in validation")


def load_development_data(
    *, root: Path = PROJECT_ROOT, include_groups: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return validated train and validation frames indexed by source ID.

    Set include_groups=True to retain group_id for split construction and
    overlap checks. Pass only the text column to the feature pipeline.
    """
    if not isinstance(include_groups, bool):
        raise TypeError("include_groups must be a boolean")
    root = Path(root)
    metrics = root / "reports/metrics"
    report = _read_json(metrics / "localdoc_splits.json")
    audit = _read_json(metrics / "localdoc_cross_split_near_duplicates.json")
    exact = _read_json(metrics / "localdoc_split_overlap.json")
    config = _read_json(root / "configs/datasets.json")["datasets"]["localdoc_sentiment"]
    if report["revision"] != config["revision"] or tuple(config["labels"]) != LABELS:
        raise ValueError("Dataset revision or label order changed")
    if audit["assignment_sha256"] != report["assignment_sha256"]:
        raise ValueError("Stale similarity audit")
    if audit["status"] != "PASS" or audit["total_matches"] != 0:
        raise ValueError("Unresolved cross-split matches")
    if exact["exact_and_group_checks"] != "PASS" or exact["cleaning_review_required"]:
        raise ValueError("Review the overlap audit before loading data")

    folder = root / "data/processed/localdoc"
    frames = []
    for name in ("train", "validation"):
        frame = pd.read_parquet(folder / f"{name}.parquet", columns=COLUMNS)
        _validate(frame, name, report["splits"][name])
        frames.append(frame)

    train, validation = frames
    for column in ("source_id", "group_id", "key"):
        if train[column].isin(validation[column]).any():
            raise ValueError(f"Train/validation overlap in {column}")
    protected = train["exclude_from_test"] | train["has_mixed_labels"]
    if int(protected.sum()) != report["train_only_rows"]:
        raise ValueError("Protected row count changed")

    columns = ["text", "labels"]
    if include_groups:
        columns.append("group_id")

    def model_view(frame):
        return frame.set_index("source_id")[columns].sort_index()

    return model_view(train), model_view(validation)
