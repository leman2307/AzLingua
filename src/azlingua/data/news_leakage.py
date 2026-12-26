"""Audit news partitions independently of the candidate-generation heuristic."""

import hashlib
import json
from collections import Counter
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from azlingua.data.loader import PROJECT_ROOT
from azlingua.data.news_eda import prepare, verified_rows
from azlingua.data.news_split import MIN_RATIO
from azlingua.training.word_tfidf import tokenize_az

PARTS = ("train", "validation", "test")
FIELDS = ("source_id", "group_id", "text", "key", "token_key")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_partitions(source, parts):
    require(set(parts) == set(PARTS), "Expected train, validation and test")
    require(source["source_id"].is_unique, "Duplicate source IDs in reference data")
    required = set(source.columns) | {"group_id", "has_mixed_labels", "train_only", "split"}
    for name, frame in parts.items():
        require(not frame.empty and set(frame.columns) == required, f"Invalid schema: {name}")
        require(not frame.isna().any().any(), f"Missing values: {name}")
        require(frame["split"].eq(name).all(), f"Incorrect split tag: {name}")
        for col in ("source_id", "group_id"):
            require(pd.api.types.is_integer_dtype(frame[col]), f"Invalid {col}: {name}")
        for col in ("exclude_from_test", "has_mixed_labels", "train_only"):
            require(pd.api.types.is_bool_dtype(frame[col]), f"Invalid {col}: {name}")

    rows = pd.concat([parts[name] for name in PARTS], ignore_index=True)
    require(rows["source_id"].is_unique, "Duplicate source IDs across partitions")
    actual = rows[source.columns].sort_values("source_id").reset_index(drop=True)
    expected = source.sort_values("source_id").reset_index(drop=True)
    require(actual.equals(expected), "Missing, extra or modified source rows")
    groups = rows.groupby("group_id")
    require(groups["source_id"].transform("min").eq(rows["group_id"]).all(),
            "Invalid group identifiers")
    mixed = groups["labels"].transform("nunique").gt(1)
    protected = groups["exclude_from_test"].transform("any") | mixed
    require(rows["has_mixed_labels"].eq(mixed).all(), "Mixed-label flags changed")
    require(rows["train_only"].eq(protected).all(), "Training-only flags changed")
    require(rows.loc[protected, "split"].eq("train").all(), "Protected group outside train")
    rows["token_key"] = rows["clean_text"].map(lambda text: tuple(tokenize_az(text)))
    require(rows["token_key"].map(len).gt(0).all(), "Empty token sequence")
    return rows


def character_counts(keys):
    alphabet = {ch: i for i, ch in enumerate(sorted(set("".join(keys))))}
    counts = np.zeros((len(keys), len(alphabet)), dtype=np.int32)
    for i, text in enumerate(keys):
        for ch, count in Counter(text).items():
            counts[i, alphabet[ch]] = count
    return counts


def near_pairs(left, right, threshold=MIN_RATIO):
    """Use an upper bound on matching characters before bidirectional scoring."""
    require(0 < threshold <= 1, "Invalid similarity threshold")
    a, b = left["key"].tolist(), right["key"].tolist()
    left_ids, right_ids = left["source_id"].tolist(), right["source_id"].tolist()
    counts = character_counts(a + b)
    x, y = counts[:len(a)], counts[len(a):]
    lengths = y.sum(axis=1)
    hits = []
    scored = 0
    for start in range(0, len(x), 128):
        block = x[start:start + 128]
        totals = block.sum(axis=1)[:, None] + lengths[None, :]
        distance = cdist(block, y, metric="cityblock")
        # 2 * multiset intersection = total length - L1 distance.
        for offset, j in zip(*np.where(totals - distance >= threshold * totals - 1e-9)):
            i = start + int(offset)
            j = int(j)
            scored += 1
            score = max(
                SequenceMatcher(None, a[i], b[j], autojunk=False).ratio(),
                SequenceMatcher(None, b[j], a[i], autojunk=False).ratio(),
            )
            if score >= threshold:
                hits.append({"left_id": int(left_ids[i]), "right_id": int(right_ids[j]),
                             "similarity": score})
    return {"pairs_considered": len(a) * len(b), "pairs_scored": scored,
            "near_matches": len(hits), "matches": hits}


def audit(source, parts):
    rows = validate_partitions(source, parts)
    comparisons = {}
    for first, second in combinations(PARTS, 2):
        left = rows.loc[rows["split"].eq(first)]
        right = rows.loc[rows["split"].eq(second)]
        overlap = {col: len(set(left[col]) & set(right[col])) for col in FIELDS}
        comparisons[f"{first}_vs_{second}"] = {
            "shared_values": overlap, **near_pairs(left, right),
        }
    leaked = any(any(item["shared_values"].values()) or item["near_matches"]
                 for item in comparisons.values())
    assignment = rows.sort_values("source_id")[["source_id", "group_id", "split"]]
    payload = assignment.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return {
        "status": "FAIL" if leaked else "PASS",
        "rows": len(rows),
        "groups": int(rows["group_id"].nunique()),
        "train_only_rows": int(rows["train_only"].sum()),
        "assignment_sha256": hashlib.sha256(payload).hexdigest(),
        "method": "Bidirectional SequenceMatcher on normalized keys, autojunk=False",
        "threshold": MIN_RATIO,
        "total_pairs": sum(c["pairs_considered"] for c in comparisons.values()),
        "total_matches": sum(c["near_matches"] for c in comparisons.values()),
        "comparisons": comparisons,
    }


def main(root: Path = PROJECT_ROOT):
    target = root / "reports/metrics/news_leakage.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    result = {"status": "FAIL", "error": "Audit incomplete"}
    try:
        eligible, reviewed, metadata = verified_rows(root)
        source = prepare(eligible, reviewed)
        folder = root / "data/processed/az_news_sentiment" / f"v{metadata['version']}"
        parts = {name: pd.read_parquet(folder / f"{name}.parquet") for name in PARTS}
        result = {**metadata, **audit(source, parts)}
    except Exception as exc:
        result["error"] = type(exc).__name__
        raise
    finally:
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(target)
    for name, item in result["comparisons"].items():
        print(name, item["shared_values"], "| near matches:", item["near_matches"])
    print("Status:", result["status"], "| Report:", target.name)
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
