"""Export local LocalDoc splits and a reproducible aggregate report."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from azlingua.data.loader import PROJECT_ROOT
from azlingua.data.splitting import assign_splits
from azlingua.utils.seed import RANDOM_SEED
from group_near_duplicates import build, read_json

TARGETS = {"train": 0.8, "validation": 0.1, "test": 0.1}


def verify_input(root):
    """Rebuild the grouping from the pinned snapshot before export."""
    grouped = pd.read_parquet(root / "data/interim/localdoc/grouped.parquet")
    expected, _, report = build(root)
    pd.testing.assert_frame_equal(grouped, expected)
    saved = read_json(root / "reports/metrics/localdoc_near_duplicates.json")
    if json.loads(json.dumps(report)) != saved:
        raise ValueError("Grouping report mismatch. Check Step 23 outputs.")
    return grouped, saved


def summarize(rows, source):
    ordered = rows.sort_values("source_id")
    mapping = ordered[["source_id", "group_id", "split"]].to_csv(
        index=False, lineterminator="\n"
    )
    splits = {}
    for name in TARGETS:
        part = rows.loc[rows["split"].eq(name)]
        splits[name] = {
            "rows": len(part),
            "percent": round(100 * len(part) / len(rows), 4),
            "groups": int(part["group_id"].nunique()),
            "classes": part["labels"].value_counts().sort_index().to_dict(),
        }

    return {
        "dataset": source["dataset"],
        "revision": source["revision"],
        "seed": RANDOM_SEED,
        "target_fractions": TARGETS,
        "method": "Seeded class-wise baseline, then move crossing or protected groups to train",
        "assignment_sha256": hashlib.sha256(mapping.encode("utf-8")).hexdigest(),
        "rows": len(rows),
        "groups": int(rows["group_id"].nunique()),
        "review_exclusion_rows": int(rows["exclude_from_test"].sum()),
        "mixed_label_rows": int(rows["has_mixed_labels"].sum()),
        "train_only_rows": int((rows["exclude_from_test"] | rows["has_mixed_labels"]).sum()),
        "splits": splits,
    }


def export(root, destination):
    original, source = verify_input(root)
    rows = assign_splits(original, seed=RANDOM_SEED)
    pd.testing.assert_frame_equal(
        rows[original.columns], original.sort_values("source_id").reset_index(drop=True)
    )
    folder = destination / "data/processed/localdoc"
    report_path = destination / "reports/metrics/localdoc_splits.json"
    folder.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=folder) as temporary:
        stage = Path(temporary)
        restored = []
        for name in TARGETS:
            part = rows.loc[rows["split"].eq(name)].reset_index(drop=True)
            path = stage / f"{name}.parquet"
            part.to_parquet(path, engine="pyarrow", index=False)
            saved = pd.read_parquet(path)
            pd.testing.assert_frame_equal(part, saved)
            restored.append(saved)

        combined = pd.concat(restored, ignore_index=True)
        combined = combined.sort_values("source_id").reset_index(drop=True)
        pd.testing.assert_frame_equal(rows, combined)
        if combined.groupby("group_id")["split"].nunique().ne(1).any():
            raise ValueError("A group crosses split boundaries")
        protected = combined["exclude_from_test"] | combined["has_mixed_labels"]
        if not combined.loc[protected, "split"].eq("train").all():
            raise ValueError("A protected record is outside training")

        report = summarize(combined, source)
        if report_path.exists() and read_json(report_path) != report:
            raise ValueError("Existing split report differs. Use --output-root to compare.")
        summary = stage / report_path.name
        summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        for name in TARGETS:
            filename = f"{name}.parquet"
            (stage / filename).replace(folder / filename)
        summary.replace(report_path)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    report = export(args.root.resolve(), (args.output_root or args.root).resolve())
    print(json.dumps(report, indent=2))
    print("Split export and round-trip checks: PASS")


if __name__ == "__main__":
    main()
