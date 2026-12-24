"""Audit exported LocalDoc splits without logging individual texts."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import pandas as pd

from azlingua.data.loader import PROJECT_ROOT
from azlingua.preprocessing.cleaning import clean_text
from azlingua.preprocessing.normalization import comparison_key

NAMES = ("train", "validation", "test")
FIELDS = ("source_id", "group_id", "text", "normalized_key")


def audit(parts, original):
    frames = []
    for name in NAMES:
        frame = parts[name]
        if frame.empty or frame.isna().any().any():
            raise ValueError(f"Empty split or missing values in {name}")
        if not frame["split"].eq(name).all():
            raise ValueError(f"Incorrect split field in {name}")
        frames.append(frame)

    rows = pd.concat(frames, ignore_index=True).sort_values("source_id")
    rows = rows.reset_index(drop=True)
    baseline = original.sort_values("source_id").reset_index(drop=True)
    same_rows = rows.drop(columns="split").equals(baseline)

    # Recompute from raw text so incorrect stored keys cannot hide a match.
    rows["normalized_key"] = rows["text"].map(comparison_key)
    rows["cleaned_key"] = rows["text"].map(lambda x: comparison_key(clean_text(x)))
    group = rows.groupby("group_id")
    protected = group["exclude_from_test"].transform("any") | (
        group["labels"].transform("nunique").gt(1)
    )
    checks = {
        "matches_grouped_dataset": same_rows,
        "unique_source_ids": rows["source_id"].is_unique,
        "unique_normalized_keys": rows["normalized_key"].is_unique,
        "valid_stored_keys": rows["normalized_key"].eq(rows["key"]).all(),
        "no_blank_keys": rows["normalized_key"].ne("").all(),
        "protected_groups_train_only": rows.loc[protected, "split"].eq("train").all(),
    }
    checks = {key: bool(value) for key, value in checks.items()}
    by_split = {name: rows.loc[rows["split"].eq(name)] for name in NAMES}
    overlaps = {}
    for left, right in combinations(NAMES, 2):
        overlaps[f"{left}_vs_{right}"] = {
            field: len(set(by_split[left][field]) & set(by_split[right][field]))
            for field in (*FIELDS, "cleaned_key")
        }

    exact_ok = all(checks.values()) and all(
        counts[field] == 0 for counts in overlaps.values() for field in FIELDS
    )
    blanks = int(rows["cleaned_key"].eq("").sum())
    review = bool(blanks or any(c["cleaned_key"] for c in overlaps.values()))
    return {
        "rows": len(rows),
        "groups": int(rows["group_id"].nunique()),
        "protected_rows": int(protected.sum()),
        "checks": checks,
        "shared_distinct_values": overlaps,
        "exact_and_group_checks": "PASS" if exact_ok else "FAIL",
        "cleaning": "clean_text(html=False, urls=True) then comparison_key",
        "blank_cleaned_rows": blanks,
        "cleaning_review_required": review,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    folder = root / "data/processed/localdoc"
    parts = {n: pd.read_parquet(folder / f"{n}.parquet") for n in NAMES}
    original = pd.read_parquet(root / "data/interim/localdoc/grouped.parquet")
    report = audit(parts, original)
    target = (args.output_root or root) / "reports/metrics/localdoc_split_overlap.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(report, indent=2)
    target.write_text(content + "\n", encoding="utf-8")
    print(content)
    if report["exact_and_group_checks"] != "PASS":
        raise SystemExit("Split integrity check failed. Review the report.")
    if report["cleaning_review_required"]:
        raise SystemExit("Review cleaning collisions or blank texts before training.")


if __name__ == "__main__":
    main()
