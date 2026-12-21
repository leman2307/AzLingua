"""Partition a pinned LocalDoc snapshot without altering the original text."""

import pandas as pd

from .normalization import comparison_key


def partition_localdoc(raw: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Use zero-based positions in the original file as stable source IDs."""
    if not raw.columns.is_unique or set(raw.columns) != {"text", "labels"}:
        raise ValueError("Expected exactly text and labels")
    if raw.empty or not raw["labels"].isin(["negative", "neutral", "positive"]).all():
        raise ValueError("Empty input or invalid labels")
    if not raw["text"].map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError("Missing, blank or non-string text")

    rows = raw.reset_index(drop=True).copy()
    rows.insert(0, "source_id", range(len(rows)))
    rows["key"] = rows["text"].map(comparison_key)
    groups = rows.groupby("key", sort=False)
    conflict = groups["labels"].transform("nunique").gt(1)
    first = groups["source_id"].transform("min")
    rows["representative_id"] = first.astype("Int64").mask(conflict)
    rows["reason"] = "first_consistent"
    rows.loc[rows["source_id"].ne(first), "reason"] = "repeat"
    rows.loc[conflict, "reason"] = "label_conflict"

    return {
        name: rows.loc[rows["reason"].eq(reason)].reset_index(drop=True)
        for name, reason in {
            "retained": "first_consistent",
            "duplicates": "repeat",
            "conflicts": "label_conflict",
        }.items()
    }
