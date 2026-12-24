"""Run the majority-class baseline on a fixed synthetic Azerbaijani fixture."""

import json
from pathlib import Path

import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.dummy import DummyClassifier

from azlingua.data.loader import PROJECT_ROOT
from azlingua.data.sentiment import LABELS
from azlingua.evaluation.metrics import evaluate_sentiment

TRAIN = (
    ("Çatdırılma çox gecikdi.", "negative"),
    ("Məhsul xarab gəldi.", "negative"),
    ("Xidmət məni məyus etdi.", "negative"),
    ("Mağaza saat doqquzda açılır.", "neutral"),
    ("Sifariş dünən qeydə alındı.", "neutral"),
    ("Qutuda iki kitab var.", "neutral"),
    ("Bu kitabı çox bəyəndim.", "positive"),
    ("Xidmət əla idi!", "positive"),
    ("Çox razı qaldım.", "positive"),
    ("Sifarişim gözlədiyimdən tez gəldi.", "positive"),
    ("Tətbiqdən istifadə etmək rahatdır.", "positive"),
    ("Keyfiyyəti möhtəşəmdir.", "positive"),
)

VALIDATION = (
    ("Kuryer ünvana gəlmədi.", "negative"),
    ("Bu gün bazar ertəsidir.", "neutral"),
    ("Satıcı çox kömək etdi.", "positive"),
    ("Qiymətdən narazıyam.", "negative"),
    ("Filmin müddəti iki saatdır.", "neutral"),
    ("Yeni dizaynı çox sevdim.", "positive"),
)


def run_synthetic_baseline() -> dict:
    """Fit only on the synthetic training rows. No external dataset is loaded."""
    train = pd.DataFrame(TRAIN, columns=["text", "labels"])
    validation = pd.DataFrame(VALIDATION, columns=["text", "labels"])
    model = DummyClassifier(strategy="most_frequent")
    model.fit(train[["text"]], train["labels"])
    predicted = pd.Series(
        model.predict(validation[["text"]]), index=validation.index
    )

    def counts(labels):
        return {label: int(labels.eq(label).sum()) for label in LABELS}

    return {
        "dataset": "synthetic_az_sentiment_v1",
        "purpose": "Pipeline smoke test only. Exclude from model comparisons.",
        "evaluation_split": "validation",
        "model": "DummyClassifier",
        "strategy": model.strategy,
        "sklearn_version": sklearn_version,
        "train_counts": counts(train["labels"]),
        "validation_counts": counts(validation["labels"]),
        "prediction_counts": counts(predicted),
        "metrics": evaluate_sentiment(validation["labels"], predicted),
    }


def main(output_root: Path = PROJECT_ROOT) -> None:
    result = run_synthetic_baseline()
    path = output_root / "reports/metrics/synthetic_dummy_baseline.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(result, indent=2, allow_nan=False)
    path.write_text(content + "\n", encoding="utf-8")
    print(content)
    print(f"Saved {path.name}")


if __name__ == "__main__":
    main()
