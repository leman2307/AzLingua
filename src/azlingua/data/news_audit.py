"""Audit the pinned news CSV and run a blinded, resumable two-axis review."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import pandas as pd

from azlingua.data.loader import PROJECT_ROOT
from azlingua.data.news import load_news, snapshot
from azlingua.preprocessing.normalization import comparison_key, normalize_unicode

LABELS = ("negative", "neutral", "positive")
CHOICES = {"n": "negative", "z": "neutral", "p": "positive", "u": "uncertain"}
SEED = 42
PER_CLASS = 10


def audit(raw):
    data = raw.reset_index(drop=True).copy()
    data.index.name = "source_id"
    text = data["text"].fillna("")
    data["key"] = text.map(comparison_key)
    data["label"] = data["sentiment"].fillna("").str.strip().str.lower()
    blank = data["key"].eq("")
    invalid = ~data["label"].isin(LABELS)
    valid = data.loc[~(blank | invalid)]
    conflicting = valid.groupby("key")["label"].transform("nunique").gt(1)
    eligible = valid.loc[~conflicting].drop_duplicates("key")

    def counts(frame):
        return {k: int(frame["label"].eq(k).sum()) for k in LABELS}

    report = {
        "rows": len(raw),
        "missing_or_blank_text": int(blank.sum()),
        "missing_or_blank_label": int(data["label"].eq("").sum()),
        "unknown_nonblank_label": int((invalid & data["label"].ne("")).sum()),
        "non_nfc_rows": int(text.map(normalize_unicode).ne(text).sum()),
        "valid_rows": len(valid),
        "valid_classes": counts(valid),
        "exact_text_extra_rows": int(valid["text"].duplicated().sum()),
        "normalized_extra_rows": int(valid["key"].duplicated().sum()),
        "conflicting_groups": int(valid.loc[conflicting, "key"].nunique()),
        "conflicting_rows": int(conflicting.sum()),
        "eligible_unique_rows": len(eligible),
        "eligible_classes": counts(eligible),
    }
    return report, eligible


def select_sample(eligible):
    rng = random.Random(SEED)
    ids = []
    for label in LABELS:
        pool = sorted(eligible.index[eligible["label"].eq(label)])
        if len(pool) < PER_CLASS:
            raise ValueError(f"Too few unique rows for {label}")
        ids.extend(rng.sample(pool, PER_CLASS))
    rng.shuffle(ids)
    return eligible.loc[ids]


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def valid_pair(pair):
    return isinstance(pair, str) and len(pair) == 2 and all(c in CHOICES for c in pair)


def load_answers(path, identity):
    if not path.exists():
        return []
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved.get("identity") != identity:
        raise ValueError("Snapshot, sample or review protocol changed")
    answers = saved["answers"]
    if (not isinstance(answers, list) or len(answers) > len(identity["source_ids"])
            or not all(map(valid_pair, answers))):
        raise ValueError("Invalid saved answers")
    return answers


def review(sample, path, identity):
    answers = load_answers(path, identity)
    print("First: event tone. Second: expressed opinion.")
    print("N negative | Z neutral | P positive | U uncertain | Q pause")
    while len(answers) < len(sample):
        pos = len(answers)
        print(f"\n[{pos + 1}/{len(sample)}] {sample.iloc[pos]['text']}")
        answer = input("Two codes: ").strip().lower().replace(" ", "")
        if answer == "q":
            break
        if not valid_pair(answer):
            print("Use two letters from N, Z, P, U.")
            continue
        answers.append(answer)
        write_json(path, {"identity": identity, "answers": answers})
    print(f"Saved {len(answers)}/{len(sample)} decisions")


def summarize(sample, answers):
    if len(answers) != len(sample) or not all(map(valid_pair, answers)):
        raise ValueError(f"Complete the review first ({len(answers)}/{len(sample)})")
    result = {"reviewed": len(sample), "reviewers": 1}
    for axis, name in enumerate(("event_tone", "expressed_opinion")):
        table = {label: dict.fromkeys(CHOICES.values(), 0) for label in LABELS}
        for label, pair in zip(sample["label"], answers, strict=True):
            table[label][CHOICES[pair[axis]]] += 1
        matches = sum(table[label][label] for label in LABELS)
        certain = len(sample) - sum(row["uncertain"] for row in table.values())
        result[name] = {
            "source_by_reviewer": table,
            "definite": certain,
            "uncertain": len(sample) - certain,
            "matches": matches,
            "coverage": certain / len(sample),
            "agreement_on_definite": matches / certain if certain else None,
        }
    return result


def main(action, root: Path = PROJECT_ROOT):
    spec, _ = snapshot(root)
    report, eligible = audit(load_news(root))
    sample = select_sample(eligible)
    identity = {
        "protocol": "event_then_opinion_v1",
        "dataset_sha256": spec["sha256"],
        "source_ids": sample.index.tolist(),
    }
    signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    metadata = {
        "dataset": spec["dataset_id"], "version": spec["version"],
        "dataset_sha256": spec["sha256"], "sample_sha256": signature,
        "seed": SEED, "per_class": PER_CLASS, "protocol": identity["protocol"],
    }
    local = root / "data/interim/az_news_sentiment" / f"v{spec['version']}"
    metrics = root / "reports/metrics"
    answers = local / "review.json"
    if action == "audit":
        output = {**metadata, **report}
        write_json(metrics / "news_quality_audit.json", output)
        print(json.dumps(output, indent=2))
    elif action == "review":
        review(sample, answers, identity)
    elif action == "score":
        output = {**metadata, **summarize(sample, load_answers(answers, identity))}
        write_json(metrics / "news_manual_review.json", output)
        print(json.dumps(output, indent=2))
    else:
        raise ValueError("Unknown action")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["audit", "review", "score"])
    main(parser.parse_args().action)
