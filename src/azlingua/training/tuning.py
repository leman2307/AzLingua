"""Exercise grouped hyperparameter search on synthetic training pairs only."""

import json
from pathlib import Path

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from azlingua.data.loader import PROJECT_ROOT
from azlingua.data.sentiment import LABELS
from azlingua.training.dummy_baseline import TRAIN
from azlingua.training.linear_svm import build_svm_pipeline
from azlingua.training.logistic_regression import build_lr_pipeline
from azlingua.training.naive_bayes import build_nb_pipeline
from azlingua.utils.seed import RANDOM_SEED

# Key by original text so a change in row order cannot silently mix labels.
VARIANTS = {
    "Çatdırılma çox gecikdi.": "Çatdırılma lap çox gecikdi!",
    "Məhsul xarab gəldi.": "Məhsul mənə xarab gəldi.",
    "Xidmət məni məyus etdi.": "Bu xidmət məni məyus etdi.",
    "Mağaza saat doqquzda açılır.": "Mağaza saat 9-da açılır.",
    "Sifariş dünən qeydə alındı.": "Dünən sifariş qeydə alındı.",
    "Qutuda iki kitab var.": "Qutuda 2 kitab var.",
    "Bu kitabı çox bəyəndim.": "Bu kitabı çox bəyəndim!",
    "Xidmət əla idi!": "Xidmət həqiqətən əla idi.",
    "Çox razı qaldım.": "Mən çox razı qaldım!",
    "Sifarişim gözlədiyimdən tez gəldi.": "Sifarişim gözlədiyimdən daha tez gəldi.",
    "Tətbiqdən istifadə etmək rahatdır.": "Tətbiqdən istifadə çox rahatdır.",
    "Keyfiyyəti möhtəşəmdir.": "Keyfiyyəti həqiqətən möhtəşəmdir!",
}

MODELS = {
    "naive_bayes": (build_nb_pipeline, {"classifier__alpha": [0.1, 1.0]}),
    "logistic_regression": (build_lr_pipeline, {"classifier__alpha": [0.1, 1.0]}),
    "linear_svm": (build_svm_pipeline, {"classifier__C": [0.5, 1.0]}),
}
NGRAMS = {"word": [(1, 1), (1, 2)], "char": [(3, 4), (3, 5)]}
SCORER = make_scorer(f1_score, labels=LABELS, average="macro", zero_division=0)


def synthetic_pairs():
    rows = [
        (sentence, label, group)
        for group, (original, label) in enumerate(TRAIN)
        for sentence in (original, VARIANTS[original])
    ]
    return tuple(np.asarray(column) for column in zip(*rows))


def grouped_folds(labels, groups, n_splits=3, *, seed=RANDOM_SEED):
    """Validate the exact indices that all searches will reuse."""
    y, g = np.asarray(labels), np.asarray(groups)
    if y.ndim != 1 or y.shape != g.shape or set(y) != set(LABELS):
        raise ValueError("Expected aligned groups and all three sentiment classes")
    if any(len(set(g[y == label])) < n_splits for label in LABELS):
        raise ValueError("Too few independent groups per class")
    cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    folds = list(cv.split(np.zeros(len(y)), y, g))
    for train, held in folds:
        if set(g[train]) & set(g[held]):
            raise ValueError("Group overlap")
        if any(set(y[idx]) != set(LABELS) for idx in (train, held)):
            raise ValueError("Missing class in a fold")
    return folds


def build_search(name, representation, folds):
    builder, params = MODELS[name]
    return GridSearchCV(
        estimator=builder(representation),
        param_grid={**params, "tfidf__ngram_range": NGRAMS[representation]},
        scoring=SCORER,
        cv=folds,
        refit=False,
        error_score="raise",
        n_jobs=1,
    )


def run_synthetic_search():
    texts, y, groups = synthetic_pairs()
    folds = grouped_folds(y, groups)
    results = {}
    for name in MODELS:
        results[name] = {}
        for representation in NGRAMS:
            search = build_search(name, representation, folds)
            search.fit(texts, y)
            cv = search.cv_results_
            candidates = []
            for i, params in enumerate(cv["params"]):
                candidates.append({
                    "params": params,
                    "fold_macro_f1": [
                        float(cv[f"split{k}_test_score"][i]) for k in range(len(folds))
                    ],
                    "mean_macro_f1": float(cv["mean_test_score"][i]),
                    "std_macro_f1": float(cv["std_test_score"][i]),
                    "rank": int(cv["rank_test_score"][i]),
                })
            results[name][representation] = candidates
    return {
        "dataset": "synthetic_az_training_pairs_v1",
        "purpose": "Exercise grouped search only. Do not select production settings.",
        "sklearn_version": sklearn_version,
        "seed": RANDOM_SEED,
        "rows": len(y),
        "groups": len(set(groups)),
        "refit": False,
        "folds": [
            {
                "train_rows": len(train),
                "held_out_rows": len(held),
                "held_out_groups": np.unique(groups[held]).tolist(),
                "held_out_counts": {label: int(sum(y[held] == label)) for label in LABELS},
            }
            for train, held in folds
        ],
        "results": results,
    }


def main(output_root: Path = PROJECT_ROOT):
    report = run_synthetic_search()
    path = output_root / "reports/metrics/synthetic_tuning.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(report["purpose"])
    print(f"Rows: {report['rows']} | Groups: {report['groups']} | Folds: {len(report['folds'])}")
    total = 0
    for name, runs in report["results"].items():
        for representation, candidates in runs.items():
            total += len(candidates)
            ties = sum(row["rank"] == 1 for row in candidates)
            print(f"{name}/{representation}: {len(candidates)} candidates, {ties} ranked first")
    print(f"CV fits: {total * len(report['folds'])} | Saved {path.name}")


if __name__ == "__main__":
    main()
