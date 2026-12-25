"""Rehearse grouped tuning, refitting and validation on synthetic data only."""

import json
from pathlib import Path

import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.dummy import DummyClassifier

from azlingua.data.loader import PROJECT_ROOT
from azlingua.data.sentiment import LABELS
from azlingua.evaluation.metrics import evaluate_sentiment
from azlingua.preprocessing.normalization import comparison_key
from azlingua.training.dummy_baseline import VALIDATION
from azlingua.training.tuning import (
    MODELS, NGRAMS, build_search, grouped_folds, synthetic_pairs,
)
from azlingua.training.experiment_config import (
    DEFAULT_CONFIG, load_config, reproducibility, validate_config,
)


def synthetic_frames():
    """Match the group-aware loader schema without opening dataset files."""
    texts, labels, groups = synthetic_pairs()
    train = pd.DataFrame({"text": texts, "labels": labels, "group_id": groups})
    train.index.name = "source_id"
    validation = pd.DataFrame(VALIDATION, columns=["text", "labels"])
    validation.index = pd.RangeIndex(len(train), len(train) + len(validation), name="source_id")
    validation["group_id"] = validation.index
    return train, validation


def validate_frames(train, validation):
    for frame in (train, validation):
        if set(frame.columns) != {"text", "labels", "group_id"} or frame.isna().any().any():
            raise ValueError("Expected complete text, labels and group_id columns")
        if frame.index.name != "source_id" or not frame.index.is_unique or frame.index.hasnans:
            raise ValueError("Invalid source_id index")
        if set(frame["labels"]) != set(LABELS):
            raise ValueError("Expected all three sentiment labels")
        if not pd.api.types.is_integer_dtype(frame["group_id"]):
            raise ValueError("Expected integer group IDs")
        if not frame["text"].map(lambda t: isinstance(t, str) and bool(t.strip())).all():
            raise ValueError("Invalid text")
        keys = frame["text"].map(comparison_key)
        if frame.groupby(keys)["group_id"].nunique().gt(1).any():
            raise ValueError("Duplicate text assigned to different groups")
    if not train.index.intersection(validation.index).empty:
        raise ValueError("Overlapping source IDs")
    if train["group_id"].isin(validation["group_id"]).any():
        raise ValueError("Overlapping groups")
    if train["text"].map(comparison_key).isin(validation["text"].map(comparison_key)).any():
        raise ValueError("Overlapping normalized text")


def fit_candidates(train, config=None):
    """Fit from training data alone. Reuse the same fold indices for every grid."""
    config = load_config() if config is None else validate_config(config)
    folds = grouped_folds(
        train["labels"], train["group_id"], config["n_splits"], seed=config["seed"]
    )
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(train[["text"]], train["labels"])
    fitted = {"dummy": (dummy, None)}
    for name in MODELS:
        for rep in NGRAMS:
            grid = {
                **config["parameters"][name],
                "tfidf__ngram_range": [tuple(pair) for pair in config["ngrams"][rep]],
            }
            search = build_search(name, rep, folds).set_params(refit=True, param_grid=grid)
            if name == "linear_svm":
                search.set_params(estimator__classifier__random_state=config["seed"])
            search.fit(train["text"], train["labels"])
            cv = search.cv_results_
            selected = int(search.best_index_)
            info = {
                "candidates": len(cv["params"]),
                "first_place_count": int((cv["rank_test_score"] == 1).sum()),
                "selected_index": selected,
                "params": search.best_params_,
                "mean_macro_f1": float(search.best_score_),
                "std_macro_f1": float(cv["std_test_score"][selected]),
                "fold_macro_f1": [
                    float(cv[f"split{k}_test_score"][selected]) for k in range(len(folds))
                ],
            }
            fitted[f"{name}/{rep}"] = (search.best_estimator_, info)
    return fitted, folds


def run_synthetic_experiment(config_path=DEFAULT_CONFIG):
    config = load_config(config_path)
    train, validation = synthetic_frames()
    validate_frames(train, validation)
    fitted, folds = fit_candidates(train, config)
    results = {}
    for name, (model, selection) in fitted.items():
        x = validation[["text"]] if name == "dummy" else validation["text"]
        predictions = pd.Series(model.predict(x), index=validation.index)
        results[name] = {
            "cv": selection,
            "validation": evaluate_sentiment(validation["labels"], predictions),
        }
    return {
        "dataset": "synthetic_az_training_pairs_with_validation_v1",
        "purpose": "Synthetic rehearsal only. No production model selection.",
        "sklearn_version": sklearn_version,
        "seed": config["seed"],
        "reproducibility": reproducibility(config, train, validation),
        "train_rows": len(train),
        "train_groups": int(train["group_id"].nunique()),
        "validation_rows": len(validation),
        "selection_metric": "mean training-fold macro F1",
        "tie_break": "first candidate in grid order among equal top scores",
        "folds": [
            {"fit_rows": len(fit), "held_rows": len(held),
             "held_groups": sorted(train.iloc[held]["group_id"].unique().tolist())}
            for fit, held in folds
        ],
        "results": results,
    }


def main(root: Path = PROJECT_ROOT, *, config_path=DEFAULT_CONFIG):
    report = run_synthetic_experiment(config_path)
    path = root / "reports/metrics/synthetic_experiment.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, allow_nan=False)
    path.write_text(payload + "\n", encoding="utf-8")
    print(report["purpose"])
    print("Config SHA-256:", report["reproducibility"]["config_sha256"])
    print("Data SHA-256:", report["reproducibility"]["data_sha256"])
    print(f"{'Model':28} {'CV F1':>8} {'Val F1':>8} {'Val Acc':>8} {'Top ties':>9}")
    for name, row in report["results"].items():
        cv, val = row["cv"], row["validation"]
        score = f"{cv['mean_macro_f1']:.4f}" if cv else "-"
        ties = cv["first_place_count"] if cv else "-"
        print(f"{name:28} {score:>8} {val['macro_f1']:8.4f} {val['accuracy']:8.4f} {ties:>9}")
    print(f"Saved {path.name}")


if __name__ == "__main__":
    main()
