"""Reproduce Phase 2 screening. Never save review text in the report."""
import argparse
import hashlib
import json
import random
from difflib import SequenceMatcher
from pathlib import Path

import audit_datasets as audit


def prepare(root):
    config = json.loads((root / "configs/datasets.json").read_text(encoding="utf-8-sig"))
    d = config["datasets"]["localdoc_sentiment"]
    if d["files"][0]["sha256"] != (
        "5768a656441bc3bc67b4dcdad45642270e3d878b79e3a70202bafd6ebe30b385"
    ):
        raise ValueError("Changed snapshot. Repeat the blinded sample review.")
    _, frame = audit.load(root, d, d["files"][0])
    valid = audit.valid(frame)
    consistent = valid.groupby("key")["label"].transform("nunique").eq(1)
    rows = valid[consistent].drop_duplicates("key")
    rng = random.Random(42)
    sample = []
    for label in audit.CLASSES:
        sample.extend(rng.sample(sorted(rows.loc[rows.label == label, "key"]), 10))
    rng.shuffle(sample)
    return rows.set_index("key"), sample


def screen(rows):
    """High-similarity candidates, not exhaustive duplicate identification."""
    candidates = set()
    for reverse in (False, True):
        keys = sorted(rows.index, key=lambda x: x[::-1] if reverse else x)
        for a, b in zip(keys, keys[1:]):
            if min(len(a), len(b)) < 30:
                continue
            if (a[-12:] == b[-12:] if reverse else a[:12] == b[:12]):
                candidates.add(tuple(sorted((a, b))))
    pairs = []
    for a, b in sorted(candidates):
        matcher = SequenceMatcher(None, a, b, autojunk=False)
        if matcher.real_quick_ratio() >= .95 and matcher.ratio() >= .95:
            pairs.append((a, b))
    return {
        "candidate_pairs_checked": len(candidates),
        "pairs_at_or_above_0.95": len(pairs),
        "distinct_keys_in_pairs": len({key for pair in pairs for key in pair}),
        "pairs_with_different_labels": sum(
            rows.at[a, "label"] != rows.at[b, "label"] for a, b in pairs
        ),
    }


ROOT = Path(__file__).resolve().parents[1]
CHOICES = {"p": "positive", "n": "negative", "z": "neutral", "u": "uncertain"}
PRESENTATION_SEED = 2201
PILOT_HASH = "3c1c3173a4ed0aad4c7d34a4248b733db9277e29084a85a4c087f68305f065a5"


def review_items(root):
    rows, sample = prepare(root)
    if hashlib.sha256("\n".join(sample).encode()).hexdigest() != PILOT_HASH:
        raise ValueError("Sample changed. Check the dataset and sampling code.")
    random.Random(PRESENTATION_SEED).shuffle(sample)
    fingerprint = hashlib.sha256(json.dumps(sample).encode()).hexdigest()
    return rows.loc[sample], fingerprint


def load_answers(path, fingerprint, size):
    if not path.exists():
        return {}
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved.get("sample") != fingerprint:
        raise ValueError("Answers belong to a different sample.")
    answers = saved["answers"]
    if not isinstance(answers, dict) or not set(answers) <= {
        str(i) for i in range(1, size + 1)
    } or any(v not in CHOICES.values() for v in answers.values()):
        raise ValueError("Invalid item number or answer.")
    return answers


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def score(root):
    items, fingerprint = review_items(root)
    size = len(items)
    answers = load_answers(root / "data/interim/manual_review/answers.json", fingerprint, size)
    if len(answers) != size:
        raise ValueError(f"Review incomplete ({len(answers)}/{size}). Resume the review.")
    table = {label: dict.fromkeys(CHOICES.values(), 0) for label in audit.CLASSES}
    for i, source in enumerate(items["label"], 1):
        table[source][answers[str(i)]] += 1
    matches = sum(table[label][label] for label in table)
    uncertain = sum(row["uncertain"] for row in table.values())
    certain = size - uncertain
    return {
        "source": "localdoc_sentiment",
        "method": "manual review against source labels",
        "sample_sha256": fingerprint,
        "sample_seed": 42,
        "presentation_seed": PRESENTATION_SEED,
        "total": size,
        "agreed": matches,
        "disagreed": certain - matches,
        "uncertain": uncertain,
        "coverage_pct": round(100 * certain / size, 2),
        "agreement_pct_among_decided": round(100 * matches / certain, 2) if certain else None,
        "source_by_reviewer": table,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--score", action="store_true", help="Score completed manual answers")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.score:
        report = score(args.root)
        name = "manual_review.json"
    else:
        rows, _ = prepare(args.root)
        report = {
            "source": "localdoc_sentiment",
            "consistent_keys": len(rows),
            "classes": audit.counts(rows["label"]),
            "screen": screen(rows),
        }
        name = "selection_screen.json"
    path = args.output or args.root / "reports/metrics" / name
    if path.resolve() == (args.root / "reports/metrics/selection_review.json").resolve():
        raise ValueError("The pilot report is archived. Choose another output path.")
    save_json(path, report)
    print(json.dumps(report, indent=2))
    print("Saved", path)


if __name__ == "__main__":
    main()
