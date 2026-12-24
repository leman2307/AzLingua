"""Compare word and character features on the fixed synthetic fixture."""

import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from azlingua.data.loader import PROJECT_ROOT
from azlingua.training.word_tfidf import build_word_tfidf, tokenize_az


def prepare_char_text(text: str) -> str:
    """Apply the same normalization and token boundaries as the word model."""
    return " ".join(tokenize_az(text))


def build_char_tfidf(*, ngram_range=(3, 5), min_df=1) -> TfidfVectorizer:
    """Return an unfitted, cloneable vectorizer for within-word character grams."""
    return TfidfVectorizer(
        analyzer="char_wb",
        preprocessor=prepare_char_text,
        lowercase=False,
        ngram_range=ngram_range,
        min_df=min_df,
        sublinear_tf=True,
        smooth_idf=True,
        norm="l2",
        dtype=np.float32,
    )


def describe(matrix):
    matrix = matrix.tocsr()
    if not np.isfinite(matrix.data).all():
        raise ValueError("Non-finite feature weights")
    counts = np.diff(matrix.indptr)
    return {
        "shape": list(matrix.shape),
        "nonzero_values": int(matrix.nnz),
        "nonzero_per_row": counts.tolist(),
        "zero_row_indices": np.flatnonzero(counts == 0).tolist(),
    }


def run_synthetic_check() -> dict:
    """Fit both vocabularies on training texts only. No labels are used."""
    from azlingua.training.dummy_baseline import TRAIN, VALIDATION

    train = [text for text, _ in TRAIN]
    validation = [text for text, _ in VALIDATION]
    word = build_word_tfidf()
    char = build_char_tfidf()
    word_train = word.fit_transform(train)
    char_train = char.fit_transform(train)
    word_val = word.transform(validation)
    char_val = char.transform(validation).tocsr()

    word_stats = describe(word_val)
    names = char.get_feature_names_out()
    matches = {}
    for i in word_stats["zero_row_indices"]:
        start, end = char_val.indptr[i:i + 2]
        matches[str(i)] = sorted(names[char_val.indices[start:end]].tolist())

    return {
        "dataset": "synthetic_az_sentiment_v1",
        "purpose": "Feature coverage only. No sentiment predictions.",
        "fit_split": "train",
        "word": {
            "ngram_range": list(word.ngram_range),
            "train": describe(word_train),
            "validation": word_stats,
        },
        "char_wb": {
            "ngram_range": list(char.ngram_range),
            "train": describe(char_train),
            "validation": describe(char_val),
        },
        "char_matches_for_zero_word_rows": matches,
    }


def main(output_root: Path = PROJECT_ROOT) -> None:
    report = run_synthetic_check()
    path = output_root / "reports/metrics/synthetic_char_tfidf.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    path.write_text(content + "\n", encoding="utf-8")
    for method in ("word", "char_wb"):
        result = report[method]
        print(method, "train", result["train"]["shape"],
              "validation", result["validation"]["shape"],
              "zero rows", result["validation"]["zero_row_indices"])
    print(f"Saved {path.name}")


if __name__ == "__main__":
    main()
