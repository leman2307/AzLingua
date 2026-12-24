"""Build a reproducible 80/10/10 split for grouped LocalDoc sentiment data."""

import numpy as np
import pandas as pd

from azlingua.utils.seed import RANDOM_SEED


def assign_splits(rows: pd.DataFrame, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Reserve reviewed and mixed-label groups for training, then split by group."""
    required = ["source_id", "key", "group_id", "labels", "exclude_from_test"]
    if rows.empty or rows[required].isna().any().any():
        raise ValueError("Empty dataset or missing split metadata")
    if not rows["source_id"].is_unique or not rows["key"].is_unique:
        raise ValueError("Expected unique source IDs and comparison keys")
    if not pd.api.types.is_bool_dtype(rows["exclude_from_test"]):
        raise ValueError("Expected a boolean exclusion flag")
    if set(rows["labels"]) != {"negative", "neutral", "positive"}:
        raise ValueError("Unexpected sentiment classes")

    data = rows.sort_values("source_id").reset_index(drop=True)
    groups = data.groupby("group_id")
    mixed = groups["labels"].transform("nunique").gt(1)
    protected = groups["exclude_from_test"].transform("any") | mixed
    # Reproduce the seeded baseline, then repair whole components without
    # promoting any previously seen training row into a holdout.
    baseline = {"baseline_group_id", "baseline_excluded"}
    if baseline.intersection(data.columns):
        if not baseline.issubset(data.columns) or data[list(baseline)].isna().any().any():
            raise ValueError("Incomplete baseline metadata")
        if data.groupby("baseline_group_id")["group_id"].nunique().gt(1).any():
            raise ValueError("A baseline group was fragmented")
        old = data.assign(group_id=data["baseline_group_id"])
        old_groups = old.groupby("group_id")
        reserved = old_groups["baseline_excluded"].transform("any") | (
            old_groups["labels"].transform("nunique").gt(1)
        )
        data["split"] = _allocate(old, reserved, seed)
        crossed = data.groupby("group_id")["split"].transform("nunique").gt(1)
        data.loc[crossed | protected, "split"] = "train"
    else:
        data["split"] = _allocate(data.copy(), protected, seed)

    if data.groupby("group_id")["split"].nunique().ne(1).any():
        raise ValueError("Group crosses split boundaries")
    if not data.loc[protected, "split"].eq("train").all():
        raise ValueError("Protected group outside training")

    counts = pd.crosstab(data["labels"], data["split"])
    target = pd.Series({"train": 0.8, "validation": 0.1, "test": 0.1})
    counts = counts.reindex(columns=target.index, fill_value=0)
    shares = counts.div(counts.sum(axis=1), axis=0)
    if shares.sub(target).abs().gt(0.005).any().any():
        raise ValueError("A class is more than 0.5 percentage points off target")
    return data


def _allocate(data, protected, seed):
    """Assign the original groups using class-wise cumulative counts."""
    eligible = data.loc[~protected]

    rng = np.random.default_rng(seed)
    data["split"] = "train"
    for label, total in data.groupby("labels", sort=True).size().items():
        pool = eligible.loc[eligible["labels"].eq(label)]
        sizes = pool.groupby("group_id", sort=True).size()
        if len(sizes) < 10:
            raise ValueError(f"Too few eligible groups for {label}")

        # Shuffle whole groups, then choose the nearest row-count boundaries.
        sizes = sizes.iloc[rng.permutation(len(sizes))]
        cumulative = sizes.cumsum().to_numpy()
        start = 0
        for name, fraction in (("test", 0.10), ("validation", 0.20)):
            stop = int(np.abs(cumulative - total * fraction).argmin()) + 1
            selected = sizes.index[start:stop]
            data.loc[data["group_id"].isin(selected), "split"] = name
            start = stop
    return data["split"]
