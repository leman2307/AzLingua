"""Aggregate signal coverage on raw LocalDoc. No label or text is exported."""

import argparse
import json
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from azlingua.data.loader import load_dataset
from azlingua.preprocessing.signals import analyze_signals, extract_emojis


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    texts = load_dataset("localdoc_sentiment", root=args.root)["text"]
    rows = Counter(dict(emoji=0, cue=0, both=0, emoji_sequence_changes=0))
    emojis, cues = Counter(), Counter()
    for text in texts:
        result = analyze_signals(text)
        rows["emoji"] += bool(result.emojis)
        rows["cue"] += bool(result.negation_cues)
        rows["both"] += bool(result.emojis and result.negation_cues)
        rows["emoji_sequence_changes"] += extract_emojis(text) != result.emojis
        emojis.update(result.emojis)
        cues.update(result.negation_cues)
    report = {
        "dataset": "localdoc_sentiment/train",
        "rows": len(texts),
        "emoji_package": version("emoji"),
        "row_counts": dict(rows),
        "emoji_occurrences": emojis.total(),
        "distinct_emoji_sequences": len(emojis),
        "cue_occurrences": cues.total(),
        "top_cues": cues.most_common(10),
        "note": "Lexicon hits are candidate cues, not verified negation or sentiment.",
    }
    path = args.output or args.root / "reports/metrics/localdoc_signals.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(report, indent=2, ensure_ascii=False)
    path.write_text(content + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if rows["emoji_sequence_changes"]:
        raise ValueError("Inspect changed emoji sequences before proceeding.")


if __name__ == "__main__":
    main()
