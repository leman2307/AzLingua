"""Build a local remediation plan without modifying the active splits."""

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from azlingua.data.loader import PROJECT_ROOT
from azlingua.data.splitting import assign_splits
from azlingua.preprocessing.global_matches import find_edges
from azlingua.preprocessing.near_duplicates import assign_group_ids

NAMES = ("train", "validation", "test")


def investigate(root):
    metrics = root / "reports/metrics"
    audit = json.loads((metrics / "localdoc_cross_split_near_duplicates.json").read_text())
    split_report = json.loads((metrics / "localdoc_splits.json").read_text())
    if audit["assignment_sha256"] != split_report["assignment_sha256"]:
        raise ValueError("Stale Step 25.2 report")
    old = pd.read_parquet(root / "data/interim/localdoc/grouped.parquet")
    if "baseline_group_id" in old:
        raise SystemExit("Already remediated. Use the archived baseline for this preview.")
    parts = [pd.read_parquet(root / f"data/processed/localdoc/{n}.parquet") for n in NAMES]
    saved = pd.concat(parts).sort_values("source_id").reset_index(drop=True)
    if not saved.equals(assign_splits(old)):
        raise ValueError("Run Step 24 integrity checks before continuing")

    edges = sorted(find_edges(saved["key"]))
    index = saved.set_index("key")
    ids = index["source_id"].to_dict()
    split = index["split"].to_dict()
    cross = [(a, b) for a, b, _ in edges if split[a] != split[b]]
    counts = Counter(frozenset((split[a], split[b])) for a, b in cross)
    for pair, stats in audit["comparisons"].items():
        if counts[frozenset(pair.split("_vs_"))] != stats["matches"]:
            raise ValueError("Pair counts differ from Step 25.2")

    # Preserve every existing component, including any future manual links.
    links = [(group.iloc[0], key, 1.0)
             for _, group in saved[saved["group_size"] > 1].groupby("group_id")["key"]
             for key in group.iloc[1:]]
    proposed = assign_group_ids(saved, edges + links)
    merged = proposed.groupby("group_id")
    proposed["exclude_from_test"] = merged["exclude_from_test"].transform("any")
    changed = merged["split"].transform("nunique").gt(1)
    protected = proposed["exclude_from_test"] | proposed["has_mixed_labels"]
    # Keep unaffected holdouts stable. Move affected components to train only.
    proposed.loc[changed | protected, "split"] = "train"
    if proposed.groupby("group_id")["split"].nunique().max() != 1:
        raise ValueError("Inconsistent proposed groups")
    new_split = proposed.set_index("key")["split"].to_dict()
    remaining = sum(new_split[a] != new_split[b] for a, b, _ in edges)
    if remaining:
        raise ValueError("Unresolved cross-split edges")
    moved = saved["split"].ne(proposed["split"])
    report = {
        "baseline_assignment_sha256": audit["assignment_sha256"],
        "minimum_ratio": 0.95,
        "global_pairs": len(edges),
        "cross_split_pairs": len(cross),
        "distinct_cross_split_rows": len({key for pair in cross for key in pair}),
        "cross_split_components": int(proposed.loc[changed, "group_id"].nunique()),
        "groups_before": int(saved["group_id"].nunique()),
        "groups_proposed": int(proposed["group_id"].nunique()),
        "proposed_moves_to_train": saved.loc[moved, "split"].value_counts().to_dict(),
        "proposed_rows": proposed["split"].value_counts().to_dict(),
        "remaining_pairs_in_proposal": remaining,
        "status": "PREVIEW_ONLY",
    }
    pairs = pd.DataFrame(
        [(ids[a], ids[b], score, split[a] != split[b]) for a, b, score in edges],
        columns=["source_id_a", "source_id_b", "similarity", "cross_split"],
    )
    return pairs, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()
    pairs, report = investigate(PROJECT_ROOT)
    local = args.output_root / "data/interim/localdoc/remediation"
    metrics = args.output_root / "reports/metrics"
    local.mkdir(parents=True, exist_ok=True)
    metrics.mkdir(parents=True, exist_ok=True)
    pairs.to_parquet(local / "candidate_edges.parquet", index=False)
    content = json.dumps(report, indent=2)
    (metrics / "localdoc_remediation_preview.json").write_text(content + "\n", encoding="utf-8")
    print(content)


if __name__ == "__main__":
    main()
