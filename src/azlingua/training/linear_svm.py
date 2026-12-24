"""Linear SVM pipelines and a synthetic validation smoke test."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from azlingua.data.loader import PROJECT_ROOT
from azlingua.evaluation.metrics import evaluate_sentiment
from azlingua.training.char_tfidf import build_char_tfidf
from azlingua.training.dummy_baseline import TRAIN, VALIDATION
from azlingua.training.word_tfidf import build_word_tfidf
from azlingua.utils.seed import RANDOM_SEED

VECTORIZERS = {"word": build_word_tfidf, "char": build_char_tfidf}


def build_svm_pipeline(representation: str, *, C: float = 1.0) -> Pipeline:
    """Return a fresh, unfitted pipeline for one representation."""
    if representation not in VECTORIZERS:
        raise ValueError("representation must be 'word' or 'char'")
    return Pipeline([
        ("tfidf", VECTORIZERS[representation]()),
        ("classifier", LinearSVC(C=C, dual="auto", random_state=RANDOM_SEED, max_iter=5000)),
    ])


def run_synthetic_svm() -> dict:
    train_text, train_labels = zip(*TRAIN)
    texts, labels = zip(*VALIDATION)
    results = {}
    for name in VECTORIZERS:
        model = build_svm_pipeline(name)
        model.fit(train_text, train_labels)
        predicted = pd.Series(model.predict(texts))
        decision_scores = model.decision_function(texts)
        matrix = model.named_steps["tfidf"].transform(texts)
        active = np.diff(matrix.indptr)
        results[name] = {
            "C": model.named_steps["classifier"].C,
            "random_state": model.named_steps["classifier"].random_state,
            "iterations": int(model.named_steps["classifier"].n_iter_),
            "features": matrix.shape[1],
            "zero_feature_rows": np.flatnonzero(active == 0).tolist(),
            "metrics": evaluate_sentiment(pd.Series(labels), predicted),
            "predictions": [
                {
                    "text": text,
                    "actual": labels[i],
                    "predicted": predicted.iloc[i],
                    "decision_scores": dict(zip(model.classes_, decision_scores[i].tolist())),
                }
                for i, text in enumerate(texts)
            ],
        }
    return {
        "dataset": "synthetic_az_sentiment_v1",
        "purpose": "Smoke test only. Exclude from model comparisons.",
        "model": "LinearSVC",
        "sklearn_version": sklearn_version,
        "evaluation_split": "validation",
        "train_rows": len(TRAIN),
        "validation_rows": len(VALIDATION),
        "results": results,
    }


def main(output_root: Path = PROJECT_ROOT) -> None:
    report = run_synthetic_svm()
    path = output_root / "reports/metrics/synthetic_linear_svm.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    path.write_text(content + "\n", encoding="utf-8")
    print(report["purpose"])
    for name, result in report["results"].items():
        metrics = result["metrics"]
        print(
            f"{name}: features={result['features']} "
            f"zero_rows={result['zero_feature_rows']} "
            f"accuracy={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f}"
        )
    print(f"Saved {path.name}")


if __name__ == "__main__":
    main()
