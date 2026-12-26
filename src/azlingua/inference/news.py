"""Versioned local inference for trusted Azerbaijani headline classifiers."""

import argparse
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from azlingua.data.loader import PROJECT_ROOT
from azlingua.data.sentiment import LABELS
from azlingua.training.serialization import load_model
from azlingua.training.word_tfidf import tokenize_az

DEFAULT_VERSION = "1.0.0"
MAX_TEXT_LENGTH = 2000
MAX_BATCH_SIZE = 256
TASK = "az_news_event_tone"


def artifact_directory(version, root=PROJECT_ROOT):
    if not isinstance(version, str) or not re.fullmatch(
        r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)", version
    ):
        raise ValueError("Expected a numeric MAJOR.MINOR.PATCH version")
    return Path(root) / "artifacts/models" / TASK / f"v{version}"


def validate_text(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected nonempty text")
    if len(text) > MAX_TEXT_LENGTH:
        raise ValueError(f"Maximum length is {MAX_TEXT_LENGTH} characters")
    if not tokenize_az(text):
        raise ValueError("No usable tokens")
    return text


class NewsPredictor:
    def __init__(self, model, manifest):
        self.model = model
        self.name = manifest["model"]
        self.version = manifest["version"]
        self.classes = model.classes_.tolist()
        if self.classes != list(LABELS):
            raise ValueError("Unexpected sentiment class order")
        self.method = manifest["score_method"]
        expected = "predict_proba" if hasattr(model, "predict_proba") else "decision_function"
        if self.method != expected or not callable(getattr(model, expected, None)):
            raise ValueError("Incompatible scoring method")

    @classmethod
    def from_local(cls, version=DEFAULT_VERSION, root=PROJECT_ROOT):
        """Load only trusted, locally generated model and manifest files."""
        folder = artifact_directory(version, root)
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        if (manifest.get("schema_version") != 1 or manifest.get("task") != TASK
                or manifest.get("version") != version):
            raise ValueError("Incompatible release manifest")
        model = load_model(folder / "model.joblib", manifest["artifact"])
        return cls(model, manifest)

    def predict_batch(self, texts):
        if not isinstance(texts, (list, tuple)) or not 1 <= len(texts) <= MAX_BATCH_SIZE:
            raise ValueError(f"Expected 1 to {MAX_BATCH_SIZE} texts")
        inputs = [validate_text(text) for text in texts]
        matrix = self.model.named_steps["tfidf"].transform(inputs)
        classifier = self.model.named_steps["classifier"]
        labels = classifier.predict(matrix)
        scores = np.asarray(getattr(classifier, self.method)(matrix))
        if scores.shape != (len(inputs), len(self.classes)) or not np.isfinite(scores).all():
            raise ValueError("Invalid model scores")
        probabilistic = self.method == "predict_proba"
        if probabilistic and (
            np.any(scores < 0) or np.any(scores > 1) or not np.allclose(scores.sum(axis=1), 1)
        ):
            raise ValueError("Invalid probabilities")
        results = []
        for i, label in enumerate(labels):
            values = dict(zip(self.classes, scores[i].tolist(), strict=True))
            result = {
                "task": TASK,
                "model": self.name,
                "version": self.version,
                "label": str(label),
                "warning": "no_known_features" if matrix.indptr[i] == matrix.indptr[i + 1] else None,
            }
            if probabilistic:
                result["probabilities"] = values
                result["predicted_probability"] = values[str(label)]
            else:
                result["decision_scores"] = values
            results.append(result)
        return results

    def predict(self, text):
        return self.predict_batch([text])[0]


@lru_cache(maxsize=4)
def get_predictor(version=DEFAULT_VERSION):
    return NewsPredictor.from_local(version)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default=DEFAULT_VERSION)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--batch", nargs="+")
    args = parser.parse_args()
    predictor = get_predictor(args.version)
    result = (predictor.predict(args.text) if args.text is not None
              else predictor.predict_batch(args.batch))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
