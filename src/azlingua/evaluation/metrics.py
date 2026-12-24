"""Class-label evaluation shared by AzLingua sentiment models."""

from collections.abc import Iterable

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from azlingua.data.sentiment import LABELS


def evaluate_sentiment(y_true: Iterable[str], y_pred: Iterable[str]) -> dict:
    """Score aligned class labels. Matrix rows are actual, columns predicted."""
    if isinstance(y_true, pd.Series) and isinstance(y_pred, pd.Series):
        if not y_true.index.equals(y_pred.index):
            raise ValueError("Mismatched row order or source IDs")
    if isinstance(y_true, str) or isinstance(y_pred, str):
        raise ValueError("Pass sequences of labels")
    actual, predicted = list(y_true), list(y_pred)
    if not actual or len(actual) != len(predicted):
        raise ValueError("Expected nonempty label sequences of equal length")
    for values in (actual, predicted):
        if any(not isinstance(x, str) or x not in LABELS for x in values):
            raise ValueError(f"Expected labels from {LABELS}")

    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=LABELS, average=None, zero_division=0
    )
    return {
        "samples": len(actual),
        "label_order": list(LABELS),
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(LABELS)
        },
        "confusion_matrix": confusion_matrix(actual, predicted, labels=LABELS).tolist(),
    }
