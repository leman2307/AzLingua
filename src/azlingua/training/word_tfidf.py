"""Reusable Azerbaijani word TF-IDF and a synthetic feature check."""

import json
import re
from pathlib import Path

import emoji
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from azlingua.data.loader import PROJECT_ROOT
from azlingua.preprocessing.cleaning import clean_text
from azlingua.preprocessing.normalization import lowercase_az

WORD = re.compile(r"[^\W_]+")


def tokenize_az(text: str) -> list[str]:
    """Keep words, numbers and intact emoji sequences in their original order."""
    text = lowercase_az(clean_text(text))
    tokens = []
    start = 0
    for match in emoji.emoji_list(text):
        tokens.extend(WORD.findall(text[start:match["match_start"]]))
        tokens.append(match["emoji"])
        start = match["match_end"]
    tokens.extend(WORD.findall(text[start:]))
    return tokens


def build_word_tfidf(*, ngram_range=(1, 2), min_df=1) -> TfidfVectorizer:
    """Return an unfitted transformer suitable for a scikit-learn pipeline."""
    return TfidfVectorizer(
        analyzer="word",
        tokenizer=tokenize_az,
        token_pattern=None,
        lowercase=False,
        ngram_range=ngram_range,
        min_df=min_df,
        sublinear_tf=True,
        smooth_idf=True,
        norm="l2",
        dtype=np.float32,
    )


def run_synthetic_check() -> dict:
    """Use only the fixed Step 28 examples. No model is trained."""
    from azlingua.training.dummy_baseline import TRAIN, VALIDATION

    train = [text for text, _ in TRAIN]
    validation = [text for text, _ in VALIDATION]
    vectorizer = build_word_tfidf()
    x_train = vectorizer.fit_transform(train)
    x_val = vectorizer.transform(validation)
    names = vectorizer.get_feature_names_out().tolist()
    n_words = sum(" " not in name for name in names)

    def describe(matrix):
        if not np.isfinite(matrix.data).all():
            raise ValueError("Non-finite TF-IDF weight")
        return {
            "shape": list(matrix.shape),
            "nonzero_values": int(matrix.nnz),
            "zero_row_indices": np.flatnonzero(np.diff(matrix.indptr) == 0).tolist(),
        }

    return {
        "dataset": "synthetic_az_sentiment_v1",
        "purpose": "Feature verification only",
        "fit_split": "train",
        "unigrams": n_words,
        "bigrams": len(names) - n_words,
        "train": describe(x_train.tocsr()),
        "validation": describe(x_val.tocsr()),
    }


def main(output_root: Path = PROJECT_ROOT) -> None:
    report = run_synthetic_check()
    path = output_root / "reports/metrics/synthetic_word_tfidf.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(report, indent=2, allow_nan=False)
    path.write_text(content + "\n", encoding="utf-8")
    print(content)
    print(f"Saved {path.name}")


if __name__ == "__main__":
    main()
