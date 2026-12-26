"""Tune news event-tone pipelines on grouped training folds and score validation."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from azlingua.data.loader import PROJECT_ROOT
from azlingua.data.news_eda import prepare, verified_rows
from azlingua.data.news_leakage import PARTS, audit
from azlingua.data.sentiment import LABELS
from azlingua.evaluation.metrics import evaluate_sentiment
from azlingua.training.experiment_config import reproducibility, validate_config
from azlingua.training.tuning import MODELS, NGRAMS, build_search, grouped_folds
from azlingua.utils.seed import RANDOM_SEED


def default_config():
    return {
        "seed": RANDOM_SEED,
        "n_splits": 3,
        "ngrams": {name: [list(pair) for pair in ranges] for name, ranges in NGRAMS.items()},
        "parameters": {name: {key: list(values) for key, values in grid.items()}
                       for name, (_, grid) in MODELS.items()},
    }


def load_development(root):
    """Use the test partition only inside the integrity gate, never for scoring."""
    path = root / "reports/metrics/news_leakage.json"
    saved = json.loads(path.read_text(encoding="utf-8-sig"))
    if saved.get("status") != "PASS" or saved.get("total_matches") != 0:
        raise ValueError("Step 35.7 must pass before training")
    eligible, reviewed, metadata = verified_rows(root)
    source = prepare(eligible, reviewed)
    folder = root / "data/processed/az_news_sentiment" / f"v{metadata['version']}"
    parts = {name: pd.read_parquet(folder / f"{name}.parquet") for name in PARTS}
    current = {**metadata, **audit(source, parts)}
    if current != saved or current["status"] != "PASS":
        raise ValueError("Stale or failed leakage audit. Repeat Step 35.7")

    def view(name):
        columns = ["text", "labels", "group_id", "train_only"]
        return parts[name].set_index("source_id")[columns].sort_index()

    return view("train"), view("validation"), metadata, saved["assignment_sha256"]


def training_folds(train, config):
    """Keep protected groups on the fit side of every internal fold."""
    protected = train.groupby("group_id")["train_only"].transform("any")
    mixed = train.groupby("group_id")["labels"].transform("nunique").gt(1)
    if (mixed & ~protected).any():
        raise ValueError("Unprotected mixed-label group")
    fixed = np.flatnonzero(protected.to_numpy())
    pool = np.flatnonzero(~protected.to_numpy())
    eligible = train.iloc[pool]
    splits = grouped_folds(eligible["labels"], eligible["group_id"],
                           config["n_splits"], seed=config["seed"])
    folds = []
    for a, b in splits:
        fit = np.sort(np.concatenate((fixed, pool[a])))
        held = pool[b]
        if set(train.iloc[fit]["group_id"]) & set(train.iloc[held]["group_id"]):
            raise ValueError("Group leakage inside cross-validation")
        folds.append((fit, held))
    if not np.array_equal(np.sort(np.concatenate([b for _, b in folds])), pool):
        raise ValueError("Incorrect cross-validation coverage")
    return folds


def fit_models(train, config):
    folds = training_folds(train, config)
    models = {}
    dummy = DummyClassifier(strategy="most_frequent")
    start = perf_counter()
    dummy.fit(train[["text"]], train["labels"])
    models["dummy"] = (dummy, None, perf_counter() - start)
    for name in MODELS:
        for rep in NGRAMS:
            key = f"{name}/{rep}"
            print(f"Training {key} ...", flush=True)
            grid = {
                **config["parameters"][name],
                "tfidf__ngram_range": [tuple(pair) for pair in config["ngrams"][rep]],
            }
            search = build_search(name, rep, folds).set_params(param_grid=grid, refit=True)
            if name == "linear_svm":
                search.set_params(estimator__classifier__random_state=config["seed"])
            start = perf_counter()
            search.fit(train["text"], train["labels"])
            elapsed = perf_counter() - start
            cv = search.cv_results_
            candidates = []
            for i, params in enumerate(cv["params"]):
                candidates.append({
                    "params": params,
                    "mean_macro_f1": float(cv["mean_test_score"][i]),
                    "std_macro_f1": float(cv["std_test_score"][i]),
                    "rank": int(cv["rank_test_score"][i]),
                    "fold_macro_f1": [
                        float(cv[f"split{k}_test_score"][i]) for k in range(len(folds))
                    ],
                })
            selection = {
                "selected_index": int(search.best_index_),
                "params": search.best_params_,
                "mean_macro_f1": float(search.best_score_),
                "first_place_count": sum(c["rank"] == 1 for c in candidates),
                "refit_seconds": float(search.refit_time_),
                "candidates": candidates,
            }
            models[key] = (search.best_estimator_, selection, elapsed)
    return models, folds


def run_experiment(train, validation, config):
    validate_config(config)
    for frame in (train, validation):
        if frame.empty or frame.isna().any().any() or set(frame["labels"]) != set(LABELS):
            raise ValueError("Incomplete development partition")
        if frame.index.name != "source_id" or not frame.index.is_unique:
            raise ValueError("Invalid source IDs")
        if not pd.api.types.is_bool_dtype(frame["train_only"]):
            raise ValueError("Invalid protection flags")
    if validation["train_only"].any():
        raise ValueError("Protected validation rows")
    if len(train.index.intersection(validation.index)):
        raise ValueError("Source ID overlap")
    if set(train["group_id"]) & set(validation["group_id"]):
        raise ValueError("Group overlap")

    models, folds = fit_models(train, config)
    results = {}
    for name, (model, selection, elapsed) in models.items():
        x = validation[["text"]] if name == "dummy" else validation["text"]
        predictions = pd.Series(model.predict(x), index=validation.index)
        results[name] = {
            "cv": selection,
            "fit_total_seconds": elapsed,
            "validation": evaluate_sentiment(validation["labels"], predictions),
        }
    return {
        "task": "Azerbaijani news headline event tone",
        "evaluation_split": "validation",
        "selection_metric": "training CV macro F1",
        "tie_break": "first top-ranked grid candidate",
        "train_rows": len(train),
        "validation_rows": len(validation),
        "train_only_rows": int(train["train_only"].sum()),
        "reproducibility": reproducibility(config, train, validation),
        "folds": [
            {
                "fit_rows": len(fit),
                "held_rows": len(held),
                "held_groups": int(train.iloc[held]["group_id"].nunique()),
                "held_ids_sha256": hashlib.sha256(
                    json.dumps(sorted(map(int, train.index[held]))).encode()
                ).hexdigest(),
            }
            for fit, held in folds
        ],
        "results": results,
    }


def main(root: Path = PROJECT_ROOT):
    train, validation, metadata, assignment = load_development(root)
    report = {
        **metadata,
        "assignment_sha256": assignment,
        **run_experiment(train, validation, default_config()),
    }
    path = root / "reports/metrics/news_experiment.json"
    payload = json.dumps(report, indent=2, allow_nan=False)
    temp = path.with_suffix(".tmp")
    temp.write_text(payload + "\n", encoding="utf-8")
    temp.replace(path)
    print(f"{'Model':28} {'CV F1':>9} {'Val F1':>9} {'Val Acc':>9} {'Fit (s)':>10}")
    for name, result in report["results"].items():
        cv = result["cv"]
        score = f"{cv['mean_macro_f1']:.4f}" if cv else "-"
        val = result["validation"]
        print(f"{name:28} {score:>9} {val['macro_f1']:9.4f} "
              f"{val['accuracy']:9.4f} {result['fit_total_seconds']:10.3f}")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
