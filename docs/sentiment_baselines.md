# Sentiment baselines and TF-IDF

Steps 27–30 use a fixed [synthetic fixture](../src/azlingua/training/dummy_baseline.py)
to check the evaluation code and compare feature coverage. The fixture has 12
training and six validation sentences. Keep these results separate from future
model comparisons on the [LocalDoc partitions](dataset_selection.md).

## Reproduce the checks

Follow the [installation instructions](../README.md#getting-started), then run
these commands from the repository root with the virtual environment active.

```powershell
python -m azlingua.training.dummy_baseline
python -m azlingua.training.word_tfidf
python -m azlingua.training.char_tfidf
python -m unittest discover -s tests/unit
```

The commands regenerate three reports in `reports/metrics/`. They require no
LocalDoc files. The unit suite passed all 114 tests, including 32 added in
these steps. The separate integration suite requires local dataset artifacts.

## Step 27 — Development data and scoring

The [development loader](../src/azlingua/data/sentiment.py) checks dataset
revision, audit status, split counts, protected rows and train/validation
overlap. It compares the assignment fingerprints in the audit and split
reports. The full split integrity tests independently recompute the fingerprint.
The loader reads only the training and validation partitions. Each returned
DataFrame exposes `text` and `labels` indexed by `source_id`.

The [scorer](../src/azlingua/evaluation/metrics.py) treats rows of the confusion
matrix as actual classes and columns as predictions. The order is negative,
neutral, positive. Macro F1 averages the three class F1 scores equally.
Undefined scores count as zero. When both inputs are pandas Series, their
indices must match in order. Use validation for selection and reserve the test
set for final evaluation.

## Step 28 — Majority-class check

The training fixture has three negative, three neutral and six positive
examples. The validation fixture has two examples per class.
`DummyClassifier(strategy="most_frequent")` predicts positive six times,
so two predictions are correct. The [baseline report](../reports/metrics/synthetic_dummy_baseline.json)
records 33.33% accuracy, 11.11% macro precision, 33.33% macro recall and
16.67% macro F1. These values verify the scorer on a known example.

## Steps 29–30 — Feature coverage

The [word vectorizer](../src/azlingua/training/word_tfidf.py) normalizes Unicode,
applies Azerbaijani casing, removes URLs and retains negation words, numbers
and recognized emoji sequences. It produced 38 unigrams and 30 bigrams.
The [character vectorizer](../src/azlingua/training/char_tfidf.py) uses the
same tokens and extracts character sequences of lengths 3–5 within padded
word boundaries using `char_wb`. Each vectorizer learns its vocabulary and
IDF weights on training text only. Both output L2-normalized sparse float32
matrices and use sublinear term frequency.

| Representation | Features | Train nonzeros | Validation nonzeros | Validation rows with no features |
| --- | ---: | ---: | ---: | ---: |
| [Word](../reports/metrics/synthetic_word_tfidf.json) | 68 | 72 | 5 | 2 of 6 |
| [Character](../reports/metrics/synthetic_char_tfidf.json) | 520 | 605 | 75 | 0 of 6 |

Two validation sentences shared no complete words with the training vocabulary.

| Synthetic sentence | Active word features | Active character features |
| --- | ---: | ---: |
| Kuryer ünvana gəlmədi. | 0 | 5 |
| Qiymətdən narazıyam. | 0 | 8 |

The substring `razı` occurs in both `razı` and `narazıyam`, even though
they can express opposite sentiments. A nonzero vector shows that some features
matched. It cannot establish which representation classifies sentiment better.
