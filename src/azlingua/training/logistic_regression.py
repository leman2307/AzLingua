"""Logistic regression pipelines and a synthetic validation smoke test."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from azlingua.data.loader import PROJECT_ROOT
from azlingua.evaluation.metrics import evaluate_sentiment
from azlingua.training.char_tfidf import build_char_tfidf
from azlingua.training.dummy_baseline import TRAIN, VALIDATION
from azlingua.training.word_tfidf import build_word_tfidf

VECTORIZERS = {"word": build_word_tfidf, "char": build_char_tfidf}


def build_lr_pipeline(representation: str, *, alpha: float = 1.0) -> Pipeline:
    """Return a fresh, unfitted pipeline for one representation."""
    if representation not in VECTORIZERS:
        raise ValueError("representation must be 'word' or 'char'")
    return Pipeline([
        ("tfidf", VECTORIZERS[representation]()),
        ("classifier", LogisticRegression(alpha=alpha, solver="lbfgs", max_iter=1000)),
    ])


def run_synthetic_lr() -> dict:
    train_text, train_labels = zip(*TRAIN)
    texts, labels = zip(*VALIDATION)
    results = {}
    for name in VECTORIZERS:
        model = build_lr_pipeline(name)
        model.fit(train_text, train_labels)
        predicted = pd.Series(model.predict(texts))
        probabilities = model.predict_proba(texts)
        matrix = model.named_steps["tfidf"].transform(texts)
        active = np.diff(matrix.indptr)
        results[name] = {
            "alpha": model.named_steps["classifier"].alpha,
            "solver": model.named_steps["classifier"].solver,
            "iterations": model.named_steps["classifier"].n_iter_.tolist(),
            "features": matrix.shape[1],
            "zero_feature_rows": np.flatnonzero(active == 0).tolist(),
            "metrics": evaluate_sentiment(pd.Series(labels), predicted),
            "predictions": [
                {
                    "text": text,
                    "actual": labels[i],
                    "predicted": predicted.iloc[i],
                    "probabilities": dict(zip(model.classes_, probabilities[i].tolist())),
                }
                for i, text in enumerate(texts)
            ],
        }
    return {
        "dataset": "synthetic_az_sentiment_v1",
        "purpose": "Smoke test only. Exclude from model comparisons.",
        "model": "LogisticRegression",
        "sklearn_version": sklearn_version,
        "evaluation_split": "validation",
        "train_rows": len(TRAIN),
        "validation_rows": len(VALIDATION),
        "results": results,
    }


def main(output_root: Path = PROJECT_ROOT) -> None:
    report = run_synthetic_lr()
    path = output_root / "reports/metrics/synthetic_logistic_regression.json"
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
