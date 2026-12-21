"""Show shuffled review texts without source labels. Resume after each answer."""

import argparse
import unicodedata
from pathlib import Path

from review_selection import CHOICES, ROOT, load_answers, review_items, save_json


def present(texts, fingerprint, path):
    answers = load_answers(path, fingerprint, len(texts))
    print("Judge the author's sentiment. Neutral = factual. Uncertain = mixed or unclear.")
    print("Answers are saved after each choice. Q pauses. B revisits the previous item.")
    index = next((i for i in range(len(texts)) if str(i + 1) not in answers), len(texts))
    while index < len(texts):
        text = "".join(" " if unicodedata.category(c) == "Cc" else c for c in texts[index])
        print(f"\n[{index + 1}/{len(texts)}]\n{text}\n")
        choice = input("P positive | N negative | Z neutral | U uncertain | B back | Q quit > ")
        choice = choice.strip().lower()
        if choice == "q":
            print("Paused. Run the same command to resume.")
            return
        if choice == "b":
            index = max(0, index - 1)
            continue
        if choice not in CHOICES:
            print("Please select P, N, Z, U, B or Q.")
            continue
        answers[str(index + 1)] = CHOICES[choice]
        save_json(path, {"sample": fingerprint, "answers": answers})
        index += 1
    print(f"Review complete ({len(answers)}/{len(texts)}).")
    print("Run python scripts/review_selection.py --score")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    items, fingerprint = review_items(args.root)
    path = args.root / "data/interim/manual_review/answers.json"
    present(items["text"].tolist(), fingerprint, path)


if __name__ == "__main__":
    main()
