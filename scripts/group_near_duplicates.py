"""Build local grouping artifacts and publish only aggregate statistics."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from azlingua.data.loader import PROJECT_ROOT, load_dataset
from azlingua.preprocessing.deduplication import partition_localdoc
from azlingua.preprocessing.near_duplicates import (
    BLOCK_LENGTH,
    MIN_TEXT_LENGTH,
    SIMILARITY_THRESHOLD,
    assign_group_ids,
    find_near_duplicates,
    generate_candidate_pairs,
    mark_reviewed_groups,
)
from review_selection import review_items


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def build(root):
    metrics = root / "reports/metrics"
    config = read_json(root / "configs/datasets.json")
    revision = config["datasets"]["localdoc_sentiment"]["revision"]
    previous = read_json(metrics / "localdoc_deduplication.json")
    if previous["revision"] != revision:
        raise ValueError("Step 22 revision mismatch")

    rows = pd.read_parquet(root / "data/interim/localdoc/retained.parquet")
    expected = partition_localdoc(load_dataset("localdoc_sentiment", root=root))
    pd.testing.assert_frame_equal(rows, expected["retained"])

    reviewed, fingerprint = review_items(root)
    manual = read_json(metrics / "manual_review.json")
    if fingerprint != manual["sample_sha256"] or len(reviewed) != manual["total"]:
        raise ValueError("Step 22A sample mismatch")

    candidates = generate_candidate_pairs(rows["key"])
    matches = find_near_duplicates(candidates)
    grouped = assign_group_ids(rows, matches)
    grouped["exclude_from_test"] = mark_reviewed_groups(grouped, reviewed.index)
    pd.testing.assert_frame_equal(rows, grouped[rows.columns])

    ids = grouped.set_index("key")["source_id"].to_dict()
    pairs = pd.DataFrame(
        [(ids[a], ids[b], score) for a, b, score in matches],
        columns=["source_id_a", "source_id_b", "similarity"],
    )
    lookup = grouped.set_index("source_id")
    left, right = pairs["source_id_a"], pairs["source_id_b"]
    pairs["group_id"] = left.map(lookup["group_id"])
    pairs["different_labels"] = left.map(lookup["labels"]) != right.map(lookup["labels"])
    if not pairs["group_id"].eq(right.map(lookup["group_id"])).all():
        raise ValueError("Matched pair spans multiple groups")

    screen = {
        "candidate_pairs_checked": len(candidates),
        "pairs_at_or_above_0.95": len(matches),
        "distinct_keys_in_pairs": len(set(left) | set(right)),
        "pairs_with_different_labels": int(pairs["different_labels"].sum()),
    }
    if screen != read_json(metrics / "selection_review.json")["screen"]:
        raise ValueError("Phase 2 screening mismatch")

    groups = grouped.groupby("group_id")
    sizes = groups.size()
    if grouped["group_id"].isna().any() or not grouped["group_id"].eq(
        groups["source_id"].transform("min")
    ).all():
        raise ValueError("Invalid group IDs")
    if groups["exclude_from_test"].nunique().ne(1).any():
        raise ValueError("Partial group exclusion")

    report = {
        "dataset": previous["dataset"],
        "revision": revision,
        "method": "Adjacent prefix/suffix screening, SequenceMatcher, connected components",
        "min_text_length": MIN_TEXT_LENGTH,
        "block_length": BLOCK_LENGTH,
        "similarity_threshold": SIMILARITY_THRESHOLD,
        "autojunk": False,
        "screen": screen,
        "rows": len(grouped),
        "groups": len(sizes),
        "singleton_groups": int(sizes.eq(1).sum()),
        "near_duplicate_groups": int(sizes.gt(1).sum()),
        "mixed_label_groups": int(groups["labels"].nunique().gt(1).sum()),
        "group_size_distribution": sizes.value_counts().sort_index().to_dict(),
        "reviewed_rows": len(reviewed),
        "excluded_from_test": int(grouped["exclude_from_test"].sum()),
    }
    return grouped, pairs, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    destination = (args.output_root or root).resolve()
    grouped, pairs, report = build(root)

    folder = destination / "data/interim/localdoc"
    metrics = destination / "reports/metrics"
    folder.mkdir(parents=True, exist_ok=True)
    metrics.mkdir(parents=True, exist_ok=True)
    content = json.dumps(report, indent=2) + "\n"

    with TemporaryDirectory(dir=folder) as temp:
        staged = Path(temp)
        for name, frame in [
            ("grouped.parquet", grouped),
            ("near_duplicate_pairs.parquet", pairs),
        ]:
            path = staged / name
            frame.to_parquet(path, engine="pyarrow", index=False)
            pd.testing.assert_frame_equal(pd.read_parquet(path), frame)

        summary = staged / "localdoc_near_duplicates.json"
        summary.write_text(content, encoding="utf-8")
        for path in staged.glob("*.parquet"):
            path.replace(folder / path.name)
        summary.replace(metrics / summary.name)

    print(content)
    print("Grouping and round-trip checks: PASS")


if __name__ == "__main__":
    main()
