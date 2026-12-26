# AzLingua v1.0.0 | Azerbaijani news event tone

**AzLingua v1.0.0** classifies the event tone of Azerbaijani news headlines as negative, neutral or positive. The selected pipeline was `linear_svm/char`. It scored **0.8211 macro F1** and **82.17% accuracy** on 443 held-out headlines.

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
| Train | 2,068 |
| Validation | 444 |
| Held-out test | 443 |

The split keeps related headlines together. Reviewed and mixed-label groups
stay in training. The [leakage audit](../reports/metrics/news_leakage.json)
checks normalized strings, tokens and sequence similarity. Semantic overlap
and changes in news topics over time remain possible.

Grouped cross-validation selected parameters within training data. The highest
validation macro F1 among six TF-IDF pipelines determined the selected model.
Ties used ascending model ID. Validation macro F1 was 0.8009 for the selected
model and 0.1717 for the majority baseline. See the
[validation comparison](../reports/metrics/news_model_comparison.csv).

The held-out report covers the frozen training-only estimator. The local
release reconstructs it from the same training partition and parameters.
Release verification uses validation data and the stored evaluation report.

| Held-out metric | Score |
| --- | ---: |
| Accuracy | 0.8217 |
| Macro precision | 0.8222 |
| Macro recall | 0.8209 |
| Macro F1 | 0.8211 |

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| negative | 0.8344 | 0.8733 | 0.8534 | 150 |
| neutral | 0.8321 | 0.7842 | 0.8074 | 139 |
| positive | 0.8000 | 0.8052 | 0.8026 | 154 |

![Held-out confusion matrix](../reports/figures/news_heldout_confusion.png)

## Artifact and inference

The estimator uses `decision_function`. Decision scores are signed
margins. Probability calibration has not been assessed. Treat a
`no_known_features` warning as a reason to review the prediction.
Load only trusted local artifacts. A joblib file can execute code.

The reference artifact occupied 883,161 bytes.
Rebuilt artifact hashes may differ. Check the local manifest against its own file.

```json
{
  "classifier__C": 0.5,
  "tfidf__ngram_range": [
    3,
    5
  ]
}
```

See the [reproduction guide](news_reproduction.md) and
[held-out report](../reports/metrics/news_heldout_evaluation.json).
