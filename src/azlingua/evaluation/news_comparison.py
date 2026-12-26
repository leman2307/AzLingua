"""Rebuild selected estimators on training rows and analyze validation errors."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from azlingua.data.loader import PROJECT_ROOT
from azlingua.data.news import snapshot
from azlingua.data.sentiment import LABELS
from azlingua.evaluation.metrics import evaluate_sentiment
from azlingua.training.experiment_config import reproducibility, validate_config
from azlingua.training.tuning import MODELS, NGRAMS

NAMES = ("dummy",) + tuple(f"{m}/{r}" for m in MODELS for r in NGRAMS)
METRICS = ("accuracy", "macro_precision", "macro_recall", "macro_f1")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_inputs(root):
    spec, _ = snapshot(root)
    metrics = root / "reports/metrics"
    report = read_json(metrics / "news_experiment.json")
    audit = read_json(metrics / "news_leakage.json")
    if audit.get("status") != "PASS" or audit.get("total_matches") != 0:
        raise ValueError("A passing Step 35.7 audit is required")
    for key, value in (("dataset", spec["dataset_id"]), ("version", spec["version"]),
                       ("dataset_sha256", spec["sha256"])):
        if report[key] != value or audit[key] != value:
            raise ValueError(f"Dataset mismatch: {key}")
    for key in ("assignment_sha256", "sample_sha256"):
        if report[key] != audit[key]:
            raise ValueError(f"Stale experiment: {key}")
    folder = root / "data/processed/az_news_sentiment" / f"v{spec['version']}"

    def read_part(name):
        frame = pd.read_parquet(folder / f"{name}.parquet")
        if not frame["split"].eq(name).all():
            raise ValueError(f"Incorrect split tag: {name}")
        return frame.set_index("source_id")[["text", "labels", "group_id", "train_only"]].sort_index()

    return report, read_part("train"), read_part("validation")


def validate_inputs(report, train, val):
    if report["evaluation_split"] != "validation" or set(report["results"]) != set(NAMES):
        raise ValueError("Expected seven validation results")
    for name, frame in (("train", train), ("validation", val)):
        if (frame.empty or len(frame) != report[f"{name}_rows"] or not frame.index.is_unique
                or frame.isna().any().any() or set(frame["labels"]) != set(LABELS)):
            raise ValueError(f"Invalid {name} data")
    if val["train_only"].any() or len(train.index.intersection(val.index)):
        raise ValueError("Protected rows or source overlap")
    if set(train["group_id"]) & set(val["group_id"]):
        raise ValueError("Group overlap")
    saved = report["reproducibility"]
    config = validate_config(saved["config"])
    if reproducibility(config, train, val) != saved:
        raise ValueError("Experiment fingerprint or environment changed")
    return config


def build_model(name, cv, config):
    if name == "dummy":
        return DummyClassifier(strategy="most_frequent")
    family, rep = name.split("/")
    builder, _ = MODELS[family]
    candidates = cv["candidates"]
    index = max(range(len(candidates)), key=lambda i: candidates[i]["mean_macro_f1"])
    best = candidates[index]
    if (cv["selected_index"] != index or cv["params"] != best["params"]
            or cv["mean_macro_f1"] != best["mean_macro_f1"]):
        raise ValueError(f"Inconsistent CV selection: {name}")
    params = dict(cv["params"])
    grid = config["parameters"][family]
    if set(params) != set(grid) | {"tfidf__ngram_range"}:
        raise ValueError(f"Unexpected parameters: {name}")
    if (params["tfidf__ngram_range"] not in config["ngrams"][rep]
            or any(params[key] not in values for key, values in grid.items())):
        raise ValueError(f"Parameters outside configured grid: {name}")
    params["tfidf__ngram_range"] = tuple(params["tfidf__ngram_range"])
    if family == "linear_svm":
        params["classifier__random_state"] = config["seed"]
    return builder(rep).set_params(**params)


def analyze(report, train, val):
    config = validate_inputs(report, train, val)
    predictions = pd.DataFrame(index=val.index)
    summary, details = [], {}
    for name in NAMES:
        original = report["results"][name]
        cv = original["cv"]
        model = build_model(name, cv, config)
        column = ["text"] if name == "dummy" else "text"
        model.fit(train[column], train["labels"])
        pred = pd.Series(model.predict(val[column]), index=val.index)
        scores = evaluate_sentiment(val["labels"], pred)
        if scores != original["validation"]:
            raise ValueError(f"Validation metrics differ from Step 35.8: {name}")
        predictions[name] = pred
        wrong = pred.ne(val["labels"])
        errors = int(wrong.sum())
        matrix = scores["confusion_matrix"]
        pairs = [
            {"actual": a, "predicted": b, "count": int(matrix[i][j])}
            for i, a in enumerate(LABELS) for j, b in enumerate(LABELS)
            if i != j and matrix[i][j]
        ]
        pairs.sort(key=lambda pair: -pair["count"])
        details[name] = {
            "validation": scores,
            "errors_by_direction": pairs,
            "params": cv["params"] if cv else None,
        }
        summary.append({
            "model": name,
            **{key: scores[key] for key in METRICS},
            **{f"f1_{label}": scores["per_class"][label]["f1"] for label in LABELS},
            "cv_macro_f1": cv["mean_macro_f1"] if cv else None,
            "errors": errors,
            "fit_total_seconds": original["fit_total_seconds"],
        })

    summary.sort(key=lambda row: -row["macro_f1"])
    for row in summary:
        row["rank"] = 1 + sum(x["macro_f1"] > row["macro_f1"] for x in summary)
    learned = predictions.drop(columns="dummy")
    misses = learned.ne(val["labels"], axis=0).sum(axis=1)
    review = val[["text", "labels", "group_id"]].rename(columns={"labels": "actual"}).copy()
    review["wrong_pipelines"] = misses
    review["distinct_predictions"] = learned.nunique(axis=1)
    for name in NAMES:
        review[name.replace("/", "_")] = predictions[name]
    review = review.loc[misses.gt(0)].sort_values("wrong_pipelines", ascending=False, kind="stable")
    output = {
        "dataset": report["dataset"],
        "version": report["version"],
        "dataset_sha256": report["dataset_sha256"],
        "assignment_sha256": report["assignment_sha256"],
        "config_sha256": report["reproducibility"]["config_sha256"],
        "data_sha256": report["reproducibility"]["data_sha256"],
        "evaluation_split": "validation",
        "validation_rows": len(val),
        "ranking_metric": "validation macro F1",
        "summary": summary,
        "details": details,
        "error_analysis": {
            "pipelines_excluding_dummy": learned.shape[1],
            "all_correct": int(misses.eq(0).sum()),
            "at_least_one_wrong": int(misses.gt(0).sum()),
            "all_wrong": int(misses.eq(learned.shape[1]).sum()),
            "disagreement": int(learned.nunique(axis=1).gt(1).sum()),
            "error_count_distribution": {
                str(n): int(misses.eq(n).sum()) for n in range(learned.shape[1] + 1)
            },
        },
    }
    return output, review.reset_index()


def plot_results(report, path):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(14, 8), facecolor="white")
    axes = fig.subplots(2, 4).ravel()
    fig.subplots_adjust(left=.07, right=.98, bottom=.09, top=.86, wspace=.55, hspace=.58)
    fig.suptitle("AzLingua | Validation confusion matrices", x=.04, ha="left",
                 fontsize=18, fontweight="bold")
    fig.text(.04, .91, "Rows: actual labels   /   Columns: predictions   /   Cells: counts")
    limit = max(np.max(v["validation"]["confusion_matrix"]) for v in report["details"].values())
    for ax, row in zip(axes, report["summary"]):
        matrix = np.asarray(report["details"][row["model"]]["validation"]["confusion_matrix"])
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, limit))
        ax.set_xticks(range(3), LABELS, fontsize=8)
        ax.set_yticks(range(3), LABELS, fontsize=8)
        ax.set_title(row["model"] + f"\nMacro F1 {row['macro_f1']:.4f}", fontsize=10)
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, str(value), ha="center", va="center",
                    color="white" if value > limit * .55 else "#17314a")
    axes[-1].axis("off")
    stats = report["error_analysis"]
    axes[-1].text(.02, .8, "Six TF-IDF pipelines\n\n"
                  f"All correct: {stats['all_correct']}\n"
                  f"All wrong: {stats['all_wrong']}\n"
                  f"Disagreement: {stats['disagreement']}",
                  transform=axes[-1].transAxes, va="top", fontsize=11)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


def main(root: Path = PROJECT_ROOT):
    report, review = analyze(*load_inputs(root))
    metrics = root / "reports/metrics"
    local = root / "data/interim/az_news_sentiment" / f"v{report['version']}"
    metrics.mkdir(parents=True, exist_ok=True)
    local.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, allow_nan=False)
    review.to_parquet(local / "validation_errors.parquet", index=False)
    plot_results(report, root / "reports/figures/news_validation_confusion.png")
    table = pd.DataFrame(report["summary"])
    table.to_csv(metrics / "news_model_comparison.csv", index=False)
    (metrics / "news_model_comparison.json").write_text(payload + "\n", encoding="utf-8")
    print(table[["rank", "model", "accuracy", "macro_f1", "errors"]].to_string(index=False))
    print(json.dumps(report["error_analysis"], indent=2))


if __name__ == "__main__":
    main()
