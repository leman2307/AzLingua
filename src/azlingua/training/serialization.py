"""Save and reload trusted synthetic estimators, including fitted TF-IDF."""

import hashlib
import io
import json
import platform
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.dummy import DummyClassifier
from sklearn.utils.validation import check_is_fitted

from azlingua.data.loader import PROJECT_ROOT
from azlingua.training.benchmark import baseline_estimators
from azlingua.training.dummy_baseline import TRAIN, VALIDATION


def save_model(model, path: Path) -> dict:
    """Write a fitted estimator via a temporary file in the same directory."""
    check_is_fitted(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        joblib.dump(model, temporary, compress=0, protocol=5)
        with temporary.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        metadata = {
            "filename": path.name,
            "serialized_bytes": temporary.stat().st_size,
            "sha256": digest,
            "classes": model.classes_.tolist(),
            "sklearn_version": sklearn_version,
            "python_version": platform.python_version(),
            "joblib_version": joblib.__version__,
            "numpy_version": np.__version__,
        }
        temporary.replace(path)
        return metadata
    finally:
        temporary.unlink(missing_ok=True)


def load_model(path: Path, metadata: dict):
    """Use only trusted local files and trusted metadata. Joblib can execute code."""
    if path.name != metadata["filename"]:
        raise ValueError("Unexpected artifact filename")
    for key, version in {
        "sklearn_version": sklearn_version,
        "python_version": platform.python_version(),
        "joblib_version": joblib.__version__,
        "numpy_version": np.__version__,
    }.items():
        if metadata[key] != version:
            raise ValueError(f"Version mismatch for {key}")
    payload = path.read_bytes()
    if len(payload) != metadata["serialized_bytes"] or (
        hashlib.sha256(payload).hexdigest() != metadata["sha256"]
    ):
        raise ValueError("Artifact integrity check failed")
    model = joblib.load(io.BytesIO(payload))
    check_is_fitted(model)
    if model.classes_.tolist() != metadata["classes"]:
        raise ValueError("Class order changed")
    return model


def verify_outputs(original, restored, texts):
    """Check labels and the estimator's native scores for every validation row."""
    np.testing.assert_array_equal(original.classes_, restored.classes_)
    np.testing.assert_array_equal(original.predict(texts), restored.predict(texts))
    method = "predict_proba" if hasattr(original, "predict_proba") else "decision_function"
    before = getattr(original, method)(texts)
    after = getattr(restored, method)(texts)
    if not np.isfinite(before).all() or not np.isfinite(after).all():
        raise ValueError("Non-finite prediction scores")
    np.testing.assert_allclose(before, after, rtol=1e-10, atol=1e-12)
    return method


def main(output_root: Path = PROJECT_ROOT):
    folder = output_root / "artifacts/models/synthetic_v1"
    train, labels = zip(*TRAIN)
    texts = [text for text, _ in VALIDATION]
    results = {}
    for name, model in baseline_estimators():
        x_train, x_val = train, texts
        if isinstance(model, DummyClassifier):
            x_train = np.asarray(train, dtype=object).reshape(-1, 1)
            x_val = np.asarray(texts, dtype=object).reshape(-1, 1)
        model.fit(x_train, labels)
        path = folder / (name.replace("/", "_") + ".joblib")
        metadata = save_model(model, path)
        restored = load_model(path, metadata)
        method = verify_outputs(model, restored, x_val)
        results[name] = {**metadata, "score_method": method, "verified": True}
        print(f"PASS {name}: predict + {method} ({path.stat().st_size} bytes)")

    report = {
        "dataset": "synthetic_az_sentiment_v1",
        "purpose": "Local serialization smoke test only.",
        "train_rows": len(train),
        "validation_rows": len(texts),
        "results": results,
    }
    target = output_root / "reports/metrics/synthetic_serialization.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Verified {len(results)} models. Saved {target.name}")


if __name__ == "__main__":
    main()
