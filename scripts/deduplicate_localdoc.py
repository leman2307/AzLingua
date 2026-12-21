"""Create local-only LocalDoc partitions and an aggregate report."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from azlingua.data.loader import PROJECT_ROOT, load_dataset
from azlingua.preprocessing.deduplication import partition_localdoc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    destination = (args.output_root or root).resolve()
    raw = load_dataset("localdoc_sentiment", root=root)
    audit = json.loads((root / "reports/metrics/dataset_audit.json").read_text(
        encoding="utf-8-sig"
    ))
    config = json.loads((root / "configs/datasets.json").read_text(encoding="utf-8-sig"))
    revision = config["datasets"]["localdoc_sentiment"]["revision"]
    if revision != audit["revisions"]["localdoc_sentiment"]:
        raise ValueError("Audit revision mismatch")
    ref = audit["splits"]["localdoc_sentiment/train"]["normalized"]
    parts = partition_localdoc(raw)
    kept, repeats, conflicts = (parts[k] for k in ("retained", "duplicates", "conflicts"))
    if not kept["key"].is_unique or set(kept["key"]) & set(conflicts["key"]):
        raise ValueError("Non-unique or conflicting representative")
    if not conflicts.groupby("key")["labels"].nunique().gt(1).all():
        raise ValueError("Invalid conflict group")
    expected = repeats["key"].map(kept.set_index("key")["source_id"])
    if expected.isna().any() or not expected.astype("Int64").equals(repeats["representative_id"]):
        raise ValueError("Unresolved duplicate reference")

    report = {
        "dataset": "localdoc_sentiment/train",
        "revision": revision,
        "source_id": "zero-based raw row position",
        "comparison": "NFC, Azerbaijani lowercase, collapsed whitespace",
        "raw_rows": len(raw),
        "rows": {name: len(df) for name, df in parts.items()},
        "conflict_groups": int(conflicts["key"].nunique()),
        "retained_classes": kept["labels"].value_counts().to_dict(),
        "near_duplicates_processed": False,
    }
    if (
        report["retained_classes"] != ref["unique_consistent_classes"]
        or len(conflicts) != ref["rows_in_conflicts"]
        or report["conflict_groups"] != ref["conflicting_texts"]
        or len(kept) != ref["unique_consistent_texts"]
    ):
        raise ValueError("Results differ from the pinned data audit")

    folder = destination / "data/interim/localdoc"
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as temp:
        files = []
        for name, frame in parts.items():
            path = Path(temp) / f"{name}.parquet"
            frame.to_parquet(path, engine="pyarrow", index=False)
            pd.testing.assert_frame_equal(pd.read_parquet(path), frame)
            files.append(path)
        restored = pd.concat([pd.read_parquet(p) for p in files]).sort_values("source_id")
        if restored["source_id"].tolist() != list(range(len(raw))):
            raise ValueError("Missing or repeated source IDs")
        pd.testing.assert_frame_equal(
            restored[raw.columns].reset_index(drop=True), raw.reset_index(drop=True)
        )
        for path in files:
            path.replace(folder / path.name)

    output = destination / "reports/metrics/localdoc_deduplication.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(report, indent=2)
    output.write_text(content + "\n", encoding="utf-8")
    print(content)
    print("Round-trip verification: PASS")


if __name__ == "__main__":
    main()
