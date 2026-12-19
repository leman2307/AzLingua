"""Reproduce Phase 2 screening. Never save review text in the report."""
import argparse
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


# Single AI reviewer, text only, recorded before revealing the source labels.
# N = negative, Z = neutral, P = positive, ? = unclear or mixed.
READINGS = "N??PZZZZ?N" "Z?PZ?N?ZN?" "ZNP?NNZ?NZ"
LABELS = {"N": "negative", "Z": "neutral", "P": "positive"}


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows, sample = prepare(args.root)
    import hashlib
    digest = hashlib.sha256("\n".join(sample).encode()).hexdigest()
    if digest != "3c1c3173a4ed0aad4c7d34a4248b733db9277e29084a85a4c087f68305f065a5":
        raise ValueError("Sample changed. Do not reuse the recorded readings.")
    review = []
    for i, (key, code) in enumerate(zip(sample, READINGS, strict=True), 1):
        source = rows.at[key, "label"]
        result = "unclear" if code == "?" else (
            "agree" if LABELS[code] == source else "disagree"
        )
        review.append({"id": i, "source": source, "reading": LABELS.get(code), "result": result})
    totals = {r: sum(x["result"] == r for x in review)
              for r in ("agree", "disagree", "unclear")}
    report = {
        "source": "localdoc_sentiment",
        "consistent_keys": len(rows),
        "classes": audit.counts(rows["label"]),
        "screen": screen(rows),
        "sample_seed": 42,
        "ai_review": totals,
        "readings": review,
    }
    path = args.output or args.root / "reports/metrics/selection_review.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report["classes"], report["screen"], totals)
    print("Saved", path)


if __name__ == "__main__":
    main()
