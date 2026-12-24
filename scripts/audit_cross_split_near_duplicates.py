"""Screen cross-split pairs using a lossless filter for a 0.95 match ratio."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path

import pandas as pd

from azlingua.data.loader import PROJECT_ROOT
from azlingua.preprocessing.normalization import comparison_key

NAMES = ("train", "validation", "test")
WIDTH = 6


def scan(left, right):
    """Count matches without storing texts, labels or individual scores."""
    # Index disjoint blocks of the smaller split. Count repeated blocks too.
    index = defaultdict(list)
    for i, text in enumerate(right):
        for start in range(0, len(text) - WIDTH + 1, WIDTH):
            index[text[start : start + WIDTH]].append(i)

    # Fall back to direct comparison when no intact block is guaranteed.
    fallback = [
        i for i, text in enumerate(right)
        if len(text) // WIDTH <= (2 * len(text)) // 19
    ]
    candidates = scored = matches = 0
    for a in left:
        grams = {a[j : j + WIDTH] for j in range(len(a) - WIDTH + 1)}
        hits = Counter(fallback)
        for gram in grams:
            hits.update(index.get(gram, ()))

        for i, count in hits.items():
            b = right[i]
            # At a ratio >= 19/20, at most floor((m+n)/20) characters
            # are unmatched in total. Each can break at most one block.
            budget = (len(a) + len(b)) // 20
            if abs(len(a) - len(b)) > budget:
                continue
            if count < len(b) // WIDTH - budget:
                continue
            candidates += 1
            first, second = sorted((a, b))
            matcher = SequenceMatcher(None, first, second, autojunk=False)
            if matcher.quick_ratio() < 0.95:
                continue
            scored += 1
            if matcher.ratio() >= 0.95:
                matches += 1

    return {
        "possible_pairs": len(left) * len(right),
        "block_candidates": candidates,
        "fully_scored": scored,
        "matches": matches,
    }


def audit(root):
    metrics = root / "reports/metrics"
    source = json.loads((metrics / "localdoc_splits.json").read_text(encoding="utf-8"))
    keys = {}
    frames = []
    for name in NAMES:
        frame = pd.read_parquet(root / f"data/processed/localdoc/{name}.parquet")
        if not frame["split"].eq(name).all() or len(frame) != source["splits"][name]["rows"]:
            raise ValueError(f"Incorrect membership or size in {name}")
        normalized = frame["text"].map(comparison_key)
        if not normalized.equals(frame["key"]) or normalized.eq("").any():
            raise ValueError(f"Invalid comparison keys in {name}")
        keys[name] = normalized.tolist()
        frames.append(frame)

    rows = pd.concat(frames, ignore_index=True).sort_values("source_id")
    mapping = rows[["source_id", "group_id", "split"]].to_csv(index=False, lineterminator="\n")
    digest = hashlib.sha256(mapping.encode("utf-8")).hexdigest()
    if digest != source["assignment_sha256"]:
        raise ValueError("Split assignment fingerprint mismatch")

    results = {}
    for left, right in combinations(NAMES, 2):
        results[f"{left}_vs_{right}"] = scan(keys[left], keys[right])
    total = sum(item["matches"] for item in results.values())
    return {
        "assignment_sha256": digest,
        "comparison": "comparison_key, lexicographic order, SequenceMatcher, autojunk=False",
        "minimum_ratio": 0.95,
        "block_width": WIDTH,
        "comparisons": results,
        "total_matches": total,
        "status": "REVIEW_REQUIRED" if total else "PASS",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    report = audit(args.root)
    path = (args.output_root or args.root) / "reports/metrics/localdoc_cross_split_near_duplicates.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(report, indent=2)
    path.write_text(content + "\n", encoding="utf-8")
    print(content)
    if report["total_matches"]:
        raise SystemExit("Review required before training. Split files unchanged.")


if __name__ == "__main__":
    main()
