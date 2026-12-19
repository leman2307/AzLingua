"""Audit AzLingua raw snapshots. Write aggregate counts only, never review text."""

import argparse
import hashlib
import json
import unicodedata
from pathlib import Path

import pandas as pd

AZ_CHARS = set("əƏıİöÖüÜğĞçÇşŞ")
AZ_CASE = str.maketrans({"I": "ı", "İ": "i"})
CLASSES = ("negative", "neutral", "positive")


def key(text):
    """Comparison only. Preserve punctuation, emojis, negation and diacritics."""
    text = unicodedata.normalize("NFC", text)
    return " ".join(text.translate(AZ_CASE).lower().split())


def counts(series):
    return {name: int(series.eq(name).sum()) for name in CLASSES}


def load(root, dataset, spec):
    path = root / dataset["local_directory"] / spec["local_name"]
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != spec["sha256"] or path.stat().st_size != spec["expected_size_bytes"]:
        raise ValueError(f"File integrity failed: {path}")
    if dataset["format"] == "parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    cols = dataset["columns"]
    if set(df.columns) != set(cols.values()):
        raise ValueError(f"Schema changed: {path}")
    text = df[cols["text"]].astype("string")
    raw = df[cols.get("label") or cols["rating"]].astype("string")
    labels = raw
    if dataset["label_type"] == "rating":
        labels = raw.map(dataset["proposed_rating_mapping"])
    return df, pd.DataFrame({
        "text": text, "key": text.fillna("").map(key),
        "label": labels, "original": raw,
    })


def valid(frame):
    return frame[frame["key"].ne("") & frame["label"].isin(CLASSES)]


def groups(frame, field):
    by = frame.groupby(field, sort=False)["label"]
    sizes = by.size()
    conflict = by.nunique().gt(1)
    first = by.first()[~conflict]
    return {
        "unique_texts": len(sizes),
        "extra_occurrences": len(frame) - len(sizes),
        "conflicting_texts": int(conflict.sum()),
        "rows_in_conflicts": int(sizes[conflict].sum()),
        "unique_consistent_texts": len(first),
        "unique_consistent_classes": counts(first),
    }


def summary(df, frame):
    good = valid(frame)
    lengths = good["text"].str.len()
    return {
        "rows": len(df),
        "nulls": {c: int(df[c].isna().sum()) for c in df},
        "empty_or_whitespace_non_null": int(
            (frame.text.notna() & frame.key.eq("")).sum()
        ),
        "blank_or_missing_text": int(frame.key.eq("").sum()),
        "invalid_or_missing_labels": int((~frame.label.isin(CLASSES)).sum()),
        "duplicate_full_rows_extra": int(df.duplicated().sum()),
        "classes_all_rows": counts(frame.label),
        "original_values": frame.original.value_counts().to_dict(),
        "valid_rows": len(good),
        "length_chars": {
            "min": int(lengths.min()), "median": float(lengths.median()),
            "mean": round(float(lengths.mean()), 2),
            "p95": float(lengths.quantile(0.95)), "max": int(lengths.max()),
        },
        "rows_with_az_char": int(good.text.map(lambda s: not AZ_CHARS.isdisjoint(s)).sum()),
        "exact": groups(good, "text"),
        "normalized": groups(good, "key"),
    }


def overlap(left, right, field):
    left, right = valid(left), valid(right)
    shared = set(left[field]).intersection(right[field])
    hits = right[field].isin(shared)
    return {
        "shared_unique_texts": len(shared),
        "left_rows_matched": int(left[field].isin(shared).sum()),
        "right_rows_matched": int(hits.sum()),
        "right_pct": round(100 * int(hits.sum()) / len(right), 3) if len(right) else None,
    }


def audit(root):
    cfg = json.loads((root / "configs/datasets.json").read_text(encoding="utf-8-sig"))
    report = {
        "revisions": {}, "splits": {}, "overlap": {},
        "comparison": "NFC, Azerbaijani lowercase, collapse whitespace",
        "az_characters": "".join(sorted(AZ_CHARS)),
        "rating_mapping": cfg["datasets"]["hajili_reviews"]["proposed_rating_mapping"],
    }
    frames = {}
    for name, dataset in cfg["datasets"].items():
        report["revisions"][name] = dataset["revision"]
        total = 0
        for spec in dataset["files"]:
            tag = name + "/" + spec["split"]
            df, frame = load(root, dataset, spec)
            frames[tag] = frame
            report["splits"][tag] = summary(df, frame)
            total += len(df)
        if total != dataset["published_records"]:
            raise ValueError(f"Row count mismatch: {name}")

    local = frames["localdoc_sentiment/train"]
    train = frames["hajili_reviews/train"]
    test = frames["hajili_reviews/test"]
    for name, left, right in [
        ("hajili_train_vs_test", train, test),
        ("localdoc_vs_hajili_train", local, train),
        ("localdoc_vs_hajili_test", local, test),
        ("localdoc_vs_hajili_all", local, pd.concat([train, test], ignore_index=True)),
    ]:
        report["overlap"][name] = {
            "exact": overlap(left, right, "text"),
            "normalized": overlap(left, right, "key"),
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.root)
    output = args.output or args.root / "reports/metrics/dataset_audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
                      + "\n", encoding="utf-8")
    for name, row in result["splits"].items():
        print(name, row["rows"], row["normalized"]["unique_consistent_texts"])
    print("Train/test overlap:", result["overlap"]["hajili_train_vs_test"])
    print("Saved:", output)
