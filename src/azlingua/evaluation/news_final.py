"""Freeze a validation-selected model before one held-out news evaluation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from azlingua.data.loader import PROJECT_ROOT
from azlingua.data.news_eda import prepare, verified_rows
from azlingua.data.news_leakage import audit
from azlingua.data.sentiment import LABELS
from azlingua.evaluation import news_comparison as comparison
from azlingua.evaluation.metrics import evaluate_sentiment

LOCK = "news_final_selection.json"
RESULT = "news_heldout_evaluation.json"
STARTED = "news_heldout_started.json"
POLICY = "Highest validation macro F1 among six TF-IDF pipelines, then model ID ascending"


def digest(value):
    content = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def write_once(path, obj):
    content = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(content + "\n")


def choose_model(experiment, table):
    if table["evaluation_split"] != "validation":
        raise ValueError("Selection requires validation results")
    for key in ("dataset", "version", "dataset_sha256", "assignment_sha256", "validation_rows"):
        if table[key] != experiment[key]:
            raise ValueError(f"Comparison mismatch: {key}")
    for key in ("config_sha256", "data_sha256"):
        if table[key] != experiment["reproducibility"][key]:
            raise ValueError(f"Comparison mismatch: {key}")
    rows = table["summary"]
    expected = set(comparison.NAMES)
    if len(rows) != len(expected) or {r["model"] for r in rows} != expected:
        raise ValueError("Missing or duplicate model results")
    scores = {}
    for row in rows:
        name = row["model"]
        original = experiment["results"][name]
        metrics = original["validation"]
        if metrics != table["details"][name]["validation"]:
            raise ValueError(f"Stale validation metrics: {name}")
        if metrics["samples"] != experiment["validation_rows"]:
            raise ValueError("Validation sample count changed")
        for key in comparison.METRICS:
            value = row[key]
            if type(value) not in (int, float) or not 0 <= value <= 1 or value != metrics[key]:
                raise ValueError(f"Invalid {key} for {name}")
        if name != "dummy":
            scores[name] = row["macro_f1"]
    return min(scores, key=lambda name: (-scores[name], name))


def selection_record(experiment, table):
    winner = choose_model(experiment, table)
    row = experiment["results"][winner]
    dummy = experiment["results"]["dummy"]["validation"]["macro_f1"]
    return {
        "dataset": experiment["dataset"],
        "version": experiment["version"],
        "dataset_sha256": experiment["dataset_sha256"],
        "assignment_sha256": experiment["assignment_sha256"],
        "experiment_sha256": digest(experiment),
        "comparison_sha256": digest(table),
        "policy": POLICY,
        "model": winner,
        "params": row["cv"]["params"],
        "seed": experiment["reproducibility"]["config"]["seed"],
        "fit_split": "train",
        "validation_macro_f1": row["validation"]["macro_f1"],
        "dummy_validation_macro_f1": dummy,
        "beats_dummy_on_validation": row["validation"]["macro_f1"] > dummy,
    }


def fit_selected(selection, experiment, train, val, config):
    name = selection["model"]
    model = comparison.build_model(name, experiment["results"][name]["cv"], config)
    model.fit(train["text"], train["labels"])
    pred = pd.Series(model.predict(val["text"]), index=val.index)
    if evaluate_sentiment(val["labels"], pred) != experiment["results"][name]["validation"]:
        raise ValueError("Selected model did not reproduce validation metrics")
    return model


def development(root):
    experiment, train, val = comparison.load_inputs(root)
    config = comparison.validate_inputs(experiment, train, val)
    table = comparison.read_json(root / "reports/metrics/news_model_comparison.json")
    record = selection_record(experiment, table)
    return record, experiment, train, val, config


def select(root=PROJECT_ROOT):
    folder = root / "reports/metrics"
    path = folder / LOCK
    if any((folder / name).exists() for name in (LOCK, STARTED, RESULT)):
        raise FileExistsError("Selection or held-out evaluation already exists")
    inputs = development(root)
    fit_selected(*inputs)
    record = inputs[0]
    write_once(path, record)
    print(json.dumps(record, indent=2))
    print(f"Saved {path.name}")


def verified_test(root, experiment, train, val):
    eligible, reviewed, metadata = verified_rows(root)
    source = prepare(eligible, reviewed)
    base = root / "data/processed/az_news_sentiment" / f"v{metadata['version']}"
    parts = {name: pd.read_parquet(base / f"{name}.parquet")
             for name in ("train", "validation", "test")}
    for name, expected in (("train", train), ("validation", val)):
        actual = parts[name].set_index("source_id")[expected.columns].sort_index()
        if not actual.equals(expected):
            raise ValueError(f"{name} changed after selection")
    saved = comparison.read_json(root / "reports/metrics/news_leakage.json")
    current = {**metadata, **audit(source, parts)}
    if (current != saved or current["status"] != "PASS"
            or current["assignment_sha256"] != experiment["assignment_sha256"]):
        raise ValueError("Leakage audit or split fingerprint mismatch")
    test = parts["test"].set_index("source_id").sort_index()
    if test["train_only"].any() or set(test["labels"]) != set(LABELS):
        raise ValueError("Invalid held-out partition")
    return test


def evaluate(root=PROJECT_ROOT):
    folder = root / "reports/metrics"
    target = folder / RESULT
    if target.exists() or (folder / STARTED).exists():
        raise FileExistsError("Held-out evaluation already started or recorded")
    frozen = comparison.read_json(folder / LOCK)
    inputs = development(root)
    record, experiment, train, val, _ = inputs
    if frozen != record:
        raise ValueError("Frozen selection or development reports changed")
    model = fit_selected(*inputs)
    test = verified_test(root, experiment, train, val)
    # Reserve the evaluation before predicting to prevent concurrent runs.
    marker = folder / STARTED
    write_once(marker, {"selection_sha256": digest(frozen)})
    predictions = pd.Series(model.predict(test["text"]), index=test.index)
    scores = evaluate_sentiment(test["labels"], predictions)
    output = {
        "task": "Azerbaijani news headline event tone",
        "evaluation_split": "test",
        "selection_sha256": digest(frozen),
        "selection": frozen,
        "train_rows": len(train),
        "validation_rows": len(val),
        "test_rows": len(test),
        "test_groups": int(test["group_id"].nunique()),
        "metrics": scores,
    }
    write_once(target, output)
    print(f"Model: {frozen['model']}")
    for key in comparison.METRICS:
        print(f"{key}: {scores[key]:.6f}")
    print(f"Saved {target.name}")


def plot(root=PROJECT_ROOT):
    from matplotlib.figure import Figure

    folder = root / "reports/metrics"
    result = comparison.read_json(folder / RESULT)
    if result["selection_sha256"] != digest(comparison.read_json(folder / LOCK)):
        raise ValueError("Evaluation and selection do not match")
    scores = result["metrics"]
    matrix = np.asarray(scores["confusion_matrix"])
    fig = Figure(figsize=(7.5, 6), layout="constrained")
    ax = fig.subplots()
    ax.imshow(matrix, cmap="Blues", vmin=0)
    ax.set_xticks(range(3), scores["label_order"])
    ax.set_yticks(range(3), scores["label_order"])
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_title(f"News event tone | {result['selection']['model']}\n"
                 f"Held-out test | Macro F1 {scores['macro_f1']:.4f} | "
                 f"Accuracy {scores['accuracy']:.4f}", pad=16)
    for (i, j), count in np.ndenumerate(matrix):
        ax.text(j, i, str(count), ha="center", va="center", fontsize=14,
                color="white" if count > matrix.max() * .55 else "#163149")
    path = root / "reports/figures/news_heldout_confusion.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    print(f"Saved {path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["select", "evaluate", "plot"])
    args = parser.parse_args()
    {"select": select, "evaluate": evaluate, "plot": plot}[args.action]()
