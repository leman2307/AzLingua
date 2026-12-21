"""Detect highly similar texts using deterministic candidate screening."""

from collections.abc import Iterable
from difflib import SequenceMatcher

import pandas as pd
from scipy.cluster.hierarchy import DisjointSet

MIN_TEXT_LENGTH = 30
BLOCK_LENGTH = 12
SIMILARITY_THRESHOLD = 0.95


def generate_candidate_pairs(
    keys: Iterable[str],
    min_length: int = MIN_TEXT_LENGTH,
    block_length: int = BLOCK_LENGTH,
) -> list[tuple[str, str]]:
    """Find candidate pairs using adjacent prefix and suffix matches."""

    if min_length < 1 or block_length < 1:
        raise ValueError("Lengths must be positive")

    if block_length > min_length:
        raise ValueError("Block length cannot exceed minimum text length")

    keys = list(keys)

    if not all(isinstance(key, str) and key.strip() for key in keys):
        raise ValueError("Comparison keys must be non-empty strings")

    if len(keys) != len(set(keys)):
        raise ValueError("Comparison keys must be unique")

    candidates = set()

    for reverse in (False, True):
        ordered_keys = sorted(
            keys,
            key=lambda text: text[::-1] if reverse else text,
        )

        for first, second in zip(ordered_keys, ordered_keys[1:]):
            if min(len(first), len(second)) < min_length:
                continue

            if reverse:
                matches = first[-block_length:] == second[-block_length:]
            else:
                matches = first[:block_length] == second[:block_length]

            if matches:
                candidates.add(tuple(sorted((first, second))))

    return sorted(candidates)


def calculate_similarity(first: str, second: str) -> float:
    """Calculate a deterministic character-level similarity score."""

    if not isinstance(first, str) or not isinstance(second, str):
        raise TypeError("Both inputs must be strings")

    first, second = sorted((first, second))

    matcher = SequenceMatcher(
        None,
        first,
        second,
        autojunk=False,
    )

    return matcher.ratio()


def find_near_duplicates(
    candidates: Iterable[tuple[str, str]],
    threshold: float = SIMILARITY_THRESHOLD,
) -> list[tuple[str, str, float]]:
    """Return candidate pairs meeting the similarity threshold."""

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between 0 and 1")

    matches = []

    for first, second in candidates:
        first, second = sorted((first, second))

        matcher = SequenceMatcher(
            None,
            first,
            second,
            autojunk=False,
        )

        if matcher.real_quick_ratio() < threshold:
            continue

        score = matcher.ratio()

        if score >= threshold:
            matches.append((first, second, score))

    return matches

def assign_group_ids(
    rows: pd.DataFrame,
    pairs: Iterable[tuple[str, str, float]],
) -> pd.DataFrame:
    """Group matched keys without changing source records or labels."""

    ids = rows["source_id"]
    keys = rows["key"]

    if ids.isna().any() or not ids.is_unique or not pd.api.types.is_integer_dtype(ids):
        raise ValueError("Expected unique integer source IDs")

    if keys.isna().any() or not keys.is_unique or rows["labels"].isna().any():
        raise ValueError("Expected unique non-null keys and non-null labels")

    by_key = dict(zip(keys, ids, strict=True))

    components = DisjointSet(ids)

    for first, second, _ in pairs:
        if first not in by_key or second not in by_key:
            raise ValueError("Pair contains an unknown key")

        components.merge(by_key[first], by_key[second])

    group_ids = {}

    for members in components.subsets():
        group_id = min(members)
        group_ids.update(dict.fromkeys(members, group_id))

    result = rows.copy()

    result["group_id"] = ids.map(group_ids)

    groups = result.groupby("group_id", sort=False)

    result["group_size"] = groups["source_id"].transform("size")

    result["is_near_duplicate"] = result["group_size"].gt(1)

    result["has_mixed_labels"] = groups["labels"].transform("nunique").gt(1)

    return result


def mark_reviewed_groups(rows, reviewed_keys):
    """Exclude entire reviewed components from the future final test split."""
    reviewed = rows["key"].isin(reviewed_keys)
    if reviewed.sum() != len(reviewed_keys):
        raise ValueError("Missing or repeated review keys")
    group_ids = rows.loc[reviewed, "group_id"]
    return rows["group_id"].isin(group_ids)
