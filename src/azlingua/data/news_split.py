"""Group similar news headlines and create reproducible 70/15/15 partitions."""

import json
import random
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer

from azlingua.data.loader import PROJECT_ROOT
from azlingua.data.news import snapshot
from azlingua.data.news_audit import LABELS
from azlingua.training.word_tfidf import tokenize_az
from azlingua.utils.seed import RANDOM_SEED

RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}
CANDIDATE_COSINE = 0.55
MIN_RATIO = 0.95
BLOCK_SIZE = 256


def candidate_pairs(keys):
    """Use stateless character hashing only for duplicate candidate generation."""
    vectorizer = HashingVectorizer(
        analyzer="char", ngram_range=(3, 3), lowercase=False,
        alternate_sign=False, n_features=2**20, norm="l2", dtype=np.float32,
    )
    matrix = vectorizer.transform(keys)
    other = matrix.T.tocsr()
    for start in range(0, len(keys), BLOCK_SIZE):
        block = (matrix[start:start + BLOCK_SIZE] @ other).tocoo()
        keep = (block.data >= CANDIDATE_COSINE) & (block.row + start < block.col)
        for i, j in zip(block.row[keep], block.col[keep]):
            yield int(i) + start, int(j)


def group_headlines(frame):
    rows = frame.sort_values("source_id").reset_index(drop=True).copy()
    keys = rows["key"].tolist()
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def merge(i, j):
        a, b = find(i), find(j)
        parent[max(a, b)] = min(a, b)

    first = {}
    for i, text in enumerate(rows["clean_text"]):
        token_key = tuple(tokenize_az(text))
        if not token_key:
            raise ValueError("Empty token sequence")
        merge(i, first.setdefault(token_key, i))

    candidates = matches = 0
    for i, j in candidate_pairs(keys):
        candidates += 1
        a, b = keys[i], keys[j]
        if 2 * min(len(a), len(b)) < MIN_RATIO * (len(a) + len(b)):
            continue
        if (SequenceMatcher(None, a, b, autojunk=False).ratio() >= MIN_RATIO
                or SequenceMatcher(None, b, a, autojunk=False).ratio() >= MIN_RATIO):
            matches += 1
            merge(i, j)

    ids = rows["source_id"].tolist()
    rows["group_id"] = [ids[find(i)] for i in range(len(rows))]
    groups = rows.groupby("group_id")
    rows["has_mixed_labels"] = groups["labels"].transform("nunique").gt(1)
    rows["train_only"] = (
        groups["exclude_from_test"].transform("any") | rows["has_mixed_labels"]
    )
    return rows, {"candidate_pairs": candidates, "matched_pairs": matches}


def allocate_groups(rows, seed=RANDOM_SEED):
    """Allocate whole single-class groups by remaining per-class capacity."""
    rng = random.Random(seed)
    sizes = rows.groupby("group_id").size().to_dict()
    assigned = dict.fromkeys(rows.loc[rows["train_only"], "group_id"].unique(), "train")
    for label in LABELS:
        subset = rows.loc[rows["labels"].eq(label)]
        remaining = {part: len(subset) * ratio for part, ratio in RATIOS.items()}
        remaining["train"] -= int(subset["train_only"].sum())
        groups = sorted(subset.loc[~subset["train_only"], "group_id"].unique())
        rng.shuffle(groups)
        groups.sort(key=sizes.get, reverse=True)
        for group in groups:
            part = max(remaining, key=remaining.get)
            assigned[group] = part
            remaining[part] -= sizes[group]
    result = rows.copy()
    result["split"] = result["group_id"].map(assigned)
    if result["split"].isna().any():
        raise ValueError("Unassigned rows")
    return result


def main(root: Path = PROJECT_ROOT):
    spec, _ = snapshot(root)
    relative = Path("az_news_sentiment") / f"v{spec['version']}"
    source = root / "data/interim" / relative / "headlines.parquet"
    output = root / "data/processed" / relative
    metrics = root / "reports/metrics"
    raw = pd.read_parquet(source)
    grouped, stats = group_headlines(raw)
    rows = allocate_groups(grouped)
    report = {
        "dataset": spec["dataset_id"],
        "version": spec["version"],
        "dataset_sha256": spec["sha256"],
        "seed": RANDOM_SEED,
        "target_ratios": RATIOS,
        "candidate_char_trigram_cosine": CANDIDATE_COSINE,
        "sequence_matcher_threshold": MIN_RATIO,
        "candidate_search": "Approximate. Independent cross-split audit pending.",
        **stats,
        "rows": len(rows),
        "groups": int(rows["group_id"].nunique()),
        "multirow_groups": int(rows.groupby("group_id").size().gt(1).sum()),
        "mixed_label_groups": int(rows.loc[rows["has_mixed_labels"], "group_id"].nunique()),
        "reviewed_rows": int(rows["exclude_from_test"].sum()),
        "train_only_rows": int(rows["train_only"].sum()),
        "splits": {},
    }
    output.mkdir(parents=True, exist_ok=True)
    metrics.mkdir(parents=True, exist_ok=True)
    for part in RATIOS:
        frame = rows.loc[rows["split"].eq(part)].sort_values("source_id")
        frame.to_parquet(output / f"{part}.parquet", index=False)
        report["splits"][part] = {
            "rows": len(frame),
            "groups": int(frame["group_id"].nunique()),
            "classes": {label: int(frame["labels"].eq(label).sum()) for label in LABELS},
        }
    content = json.dumps(report, indent=2, allow_nan=False)
    (metrics / "news_splits.json").write_text(content + "\n", encoding="utf-8")
    print(content)


if __name__ == "__main__":
    main()
