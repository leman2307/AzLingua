"""Reconstruct the frozen training-only estimator and publish a local release."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from azlingua.data.loader import PROJECT_ROOT
from azlingua.evaluation import news_final as final
from azlingua.evaluation.news_comparison import read_json
from azlingua.inference.news import (
    DEFAULT_VERSION, MAX_BATCH_SIZE, TASK, NewsPredictor, artifact_directory,
)
from azlingua.training.serialization import load_model, save_model, verify_outputs


def frozen_inputs(root):
    metrics = Path(root) / "reports/metrics"
    frozen = read_json(metrics / final.LOCK)
    evaluation = read_json(metrics / final.RESULT)
    marker = read_json(metrics / final.STARTED)
    signature = final.digest(frozen)
    if (evaluation.get("evaluation_split") != "test"
            or evaluation.get("selection") != frozen
            or evaluation.get("selection_sha256") != signature
            or marker.get("selection_sha256") != signature):
        raise ValueError("Inconsistent held-out evaluation and selection")
    inputs = final.development(root)
    if inputs[0] != frozen or frozen["fit_split"] != "train":
        raise ValueError("Frozen selection changed")
    if (evaluation["train_rows"] != len(inputs[2])
            or evaluation["validation_rows"] != len(inputs[3])
            or evaluation["test_rows"] != evaluation["metrics"]["samples"]):
        raise ValueError("Evaluation row counts changed")
    return inputs, final.digest(evaluation)


def publish(version=DEFAULT_VERSION, root=PROJECT_ROOT):
    target = artifact_directory(version, root)
    if target.exists():
        raise FileExistsError(f"Release already exists: {target}")
    inputs, evaluation_digest = frozen_inputs(root)
    selection, experiment, train, val, _ = inputs
    model = final.fit_selected(*inputs)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        staging = Path(tmp) / "release"
        path = staging / "model.joblib"
        artifact = save_model(model, path)
        restored = load_model(path, artifact)
        method = verify_outputs(model, restored, val["text"])
        manifest = {
            "schema_version": 1,
            "task": TASK,
            "version": version,
            "model": selection["model"],
            "score_method": method,
            "artifact": artifact,
            "selection": selection,
            "selection_sha256": final.digest(selection),
            "evaluation_report_sha256": evaluation_digest,
            "data_sha256": experiment["reproducibility"]["data_sha256"],
            "config_sha256": experiment["reproducibility"]["config_sha256"],
            "fit_split": "train",
            "train_rows": len(train),
            "validation_rows": len(val),
            "reconstructed_from_frozen_selection": True,
            "validation_round_trip_verified": True,
        }
        predictor = NewsPredictor(restored, manifest)
        texts = val["text"].tolist()
        for start in range(0, len(texts), MAX_BATCH_SIZE):
            batch = texts[start:start + MAX_BATCH_SIZE]
            outputs = predictor.predict_batch(batch)
            if [item["label"] for item in outputs] != model.predict(batch).tolist():
                raise ValueError("Inference pipeline changed validation predictions")
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        staging.rename(target)
    print(f"Published {selection['model']} v{version}")
    print(f"Artifact: {target / 'model.joblib'}")
    print(f"SHA-256: {artifact['sha256']}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default=DEFAULT_VERSION)
    args = parser.parse_args()
    publish(args.version)
