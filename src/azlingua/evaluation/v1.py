"""Finish AzLingua v1.0.0 using existing development reports and a frozen model."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from azlingua.data.loader import PROJECT_ROOT
from azlingua.data.sentiment import LABELS
from azlingua.evaluation import news_final as final
from azlingua.evaluation.metrics import evaluate_sentiment
from azlingua.evaluation.news_comparison import read_json
from azlingua.inference.news import DEFAULT_VERSION, NewsPredictor, artifact_directory
from azlingua.training.news_release import frozen_inputs, publish

START = "<!-- AZLINGUA-V1-START -->"
END = "<!-- AZLINGUA-V1-END -->"


def ensure_evaluation(root, allow_first=False):
    folder = root / "reports/metrics"
    lock, marker, result = (folder / p for p in (final.LOCK, final.STARTED, final.RESULT))
    if result.exists():
        if not (lock.is_file() and marker.is_file()):
            raise ValueError("Incomplete selection history. Restore the original files.")
        return
    if marker.exists():
        raise RuntimeError("Evaluation started without a result. Preserve the marker and stop.")
    if not allow_first:
        raise RuntimeError("No held-out report. Use --first-evaluation only for the first run.")
    if not lock.exists():
        final.select(root)
    final.evaluate(root)


def validate_scores(report):
    scores = report["metrics"]
    matrix = np.asarray(scores["confusion_matrix"])
    if (report["evaluation_split"] != "test" or scores["label_order"] != list(LABELS)
            or matrix.shape != (3, 3) or matrix.dtype.kind not in "iu"
            or (matrix < 0).any() or int(matrix.sum()) != report["test_rows"]
            or scores["samples"] != report["test_rows"] or report["test_rows"] < 1):
        raise ValueError("Invalid held-out report")
    truth, pred = [], []
    for (i, j), count in np.ndenumerate(matrix):
        truth.extend([LABELS[i]] * int(count))
        pred.extend([LABELS[j]] * int(count))
    expected = evaluate_sentiment(truth, pred)
    for key in ("accuracy", "macro_f1", "macro_precision", "macro_recall"):
        if not math.isclose(expected[key], scores[key], abs_tol=1e-12):
            raise ValueError(f"Inconsistent held-out metric: {key}")
    if expected["per_class"] != scores["per_class"]:
        raise ValueError("Invalid per-class results")


def verify_release(root):
    inputs, evaluation_digest = frozen_inputs(root)
    selection, experiment, train, val, _ = inputs
    path = artifact_directory(DEFAULT_VERSION, root)
    manifest = read_json(path / "manifest.json")
    expected = {
        "model": selection["model"],
        "version": DEFAULT_VERSION,
        "selection": selection,
        "selection_sha256": final.digest(selection),
        "evaluation_report_sha256": evaluation_digest,
        "data_sha256": experiment["reproducibility"]["data_sha256"],
        "config_sha256": experiment["reproducibility"]["config_sha256"],
        "fit_split": "train",
        "train_rows": len(train),
        "validation_rows": len(val),
        "validation_round_trip_verified": True,
    }
    if any(manifest.get(k) != v for k, v in expected.items()):
        raise ValueError("Existing artifact does not match the frozen experiment")
    predictor = NewsPredictor.from_local(DEFAULT_VERSION, root)
    predicted = predictor.model.predict(val["text"])
    if evaluate_sentiment(val["labels"], predicted) != experiment["results"][selection["model"]]["validation"]:
        raise ValueError("Validation predictions changed")
    texts = val["text"].iloc[:3].tolist()
    batch = predictor.predict_batch(texts)
    if ([r["label"] for r in batch] != list(predicted[:len(texts)])
            or predictor.predict(texts[0])["label"] != batch[0]["label"]):
        raise ValueError("Single/batch inference failed")
    return manifest


def update_readme(text, section):
    block = START + "\n" + section.strip() + "\n" + END
    if START in text or END in text:
        if text.count(START) != 1 or text.count(END) != 1 or text.index(END) < text.index(START):
            raise ValueError("Invalid README section markers")
        return text.split(START)[0] + block + text.split(END)[1]
    text = text.replace("- [ ] V1.0 — Traditional NLP", "- [x] V1.0 — Traditional NLP")
    text = text.replace("### Traditional Machine Learning (verified on synthetic data)",
                        "### Traditional Machine Learning")
    title = "## Project Status"
    old = "**V1.0 — Traditional NLP is in development.**"
    text = text.replace(old, "**V1.0 — Traditional NLP**")
    if title in text:
        return text.replace(title, title + "\n\n" + block, 1)
    return text.rstrip() + "\n\n" + block + "\n"


def write_docs(root, report, manifest):
    scores = report["metrics"]
    selection = report["selection"]
    name = selection["model"]
    val = selection["validation_macro_f1"]
    dummy = selection["dummy_validation_macro_f1"]
    n = report["test_rows"]
    f1 = scores["macro_f1"]
    acc = scores["accuracy"]
    summary = (
        f"**AzLingua v1.0.0** classifies the event tone of Azerbaijani news headlines "
        f"as negative, neutral or positive. The selected pipeline was `{name}`. "
        f"It scored **{f1:.4f} macro F1** and **{acc:.2%} accuracy** on {n:,} held-out headlines."
    )
    if val <= dummy:
        summary += " The selected pipeline did not outperform the dummy validation baseline."
    card = f"""# AzLingua v1.0.0 | Azerbaijani news event tone

{summary}

## Data and scope

The [Kaggle dataset](https://www.kaggle.com/datasets/raullte/azerbaijani-news-sentiment-dataset)
by Raul Bahramzade contains 2,958 headlines in version 1. Kaggle lists MIT in
the dataset metadata. See the [pinned source](../configs/az_news_sentiment.json).
Raw headlines, review responses and model binaries remain local.

In the [manual review](../reports/metrics/news_manual_review.json), one
reviewer assessed 30 headlines. Among definite judgments, source labels
matched event tone on 23 of 25 and expressed opinion on 8 of 27. This small
sample informed the task definition. General customer reviews, author intent,
sarcasm and factual accuracy are outside the evaluated scope.

## Training and evaluation

| Partition | Headlines |
| --- | ---: |
| Train | {report['train_rows']:,} |
| Validation | {report['validation_rows']:,} |
| Held-out test | {n:,} |

The split keeps related headlines together. Reviewed and mixed-label groups
stay in training. The [leakage audit](../reports/metrics/news_leakage.json)
checks normalized strings, tokens and sequence similarity. Semantic overlap
and changes in news topics over time remain possible.

Grouped cross-validation selected parameters within training data. The highest
validation macro F1 among six TF-IDF pipelines determined the selected model.
Ties used ascending model ID. Validation macro F1 was {val:.4f} for the selected
model and {dummy:.4f} for the majority baseline. See the
[validation comparison](../reports/metrics/news_model_comparison.csv).

The held-out report covers the frozen training-only estimator. The local
release reconstructs it from the same training partition and parameters.
Release verification uses validation data and the stored evaluation report.

| Held-out metric | Score |
| --- | ---: |
| Accuracy | {acc:.4f} |
| Macro precision | {scores['macro_precision']:.4f} |
| Macro recall | {scores['macro_recall']:.4f} |
| Macro F1 | {f1:.4f} |

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
"""
    for label in LABELS:
        m = scores["per_class"][label]
        card += f"| {label} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['support']} |\n"
    card += f"""
![Held-out confusion matrix](../reports/figures/news_heldout_confusion.png)

## Artifact and inference

The estimator uses `{manifest['score_method']}`. Decision scores are signed
margins. Probability calibration has not been assessed. Treat a
`no_known_features` warning as a reason to review the prediction.
Load only trusted local artifacts. A joblib file can execute code.

The reference artifact occupied {manifest['artifact']['serialized_bytes']:,} bytes.
Rebuilt artifact hashes may differ. Check the local manifest against its own file.

```json
{json.dumps(selection['params'], indent=2)}
```

See the [reproduction guide](news_reproduction.md) and
[held-out report](../reports/metrics/news_heldout_evaluation.json).
"""
    docs = root / "docs"
    docs.mkdir(exist_ok=True)
    readme = root / "README.md"
    block = summary + """

[Model card](docs/news_model_card.md) · [Reproduce locally](docs/news_reproduction.md) · [Held-out results](reports/metrics/news_heldout_evaluation.json)
"""
    updated = update_readme(readme.read_text(encoding="utf-8-sig"), block)
    notes = f"""# AzLingua v1.0.0 — Traditional NLP

{summary}

- Group-aware training and validation for Azerbaijani news headlines
- Six word and character TF-IDF pipelines plus a majority baseline
- Versioned local artifacts, single-text inference and batch prediction
- Aggregate evaluation reports and reproducible experiment configuration

See `docs/news_model_card.md` and `docs/news_reproduction.md`.
This source release excludes private annotations, raw data and model binaries.
"""
    (docs / "news_model_card.md").write_text(card, encoding="utf-8")
    (docs / "release_v1.md").write_text(notes, encoding="utf-8")
    readme.write_text(updated, encoding="utf-8")


def finish(root=PROJECT_ROOT, *, allow_first=False):
    root = Path(root)
    ensure_evaluation(root, allow_first)
    result = read_json(root / "reports/metrics" / final.RESULT)
    validate_scores(result)
    if not artifact_directory(DEFAULT_VERSION, root).exists():
        publish(DEFAULT_VERSION, root)
    manifest = verify_release(root)
    final.plot(root)
    write_docs(root, result, manifest)
    print("AzLingua v1.0.0 | local release ready")
    print("Selected model:", manifest["model"])
    print("Model card: docs/news_model_card.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-evaluation", action="store_true",
                        help="Permit the first evaluation if no marker or report exists")
    finish(allow_first=parser.parse_args().first_evaluation)
