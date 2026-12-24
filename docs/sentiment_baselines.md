# Sentiment baselines, TF-IDF and grouped search

Steps 27–33 use a fixed [synthetic fixture](../src/azlingua/training/dummy_baseline.py)
to verify scoring, feature coverage and classifier outputs. The fixture has 12
training and six validation sentences. Keep these results separate from future
model comparisons on the [LocalDoc partitions](dataset_selection.md).

## Reproduce the checks

Follow the [installation instructions](../README.md#getting-started), then run
these commands from the repository root with the virtual environment active.

```powershell
python -m azlingua.training.dummy_baseline
python -m azlingua.training.word_tfidf
python -m azlingua.training.char_tfidf
python -m azlingua.training.naive_bayes
python -m azlingua.training.logistic_regression
python -m azlingua.training.linear_svm
python -m azlingua.training.tuning
python -m unittest discover -s tests/unit
```

The commands regenerate seven reports in `reports/metrics/`. They require no
LocalDoc files. The unit suite passed all 149 tests, including 13 added in
Steps 34 and 34.1. The separate integration suite requires local dataset artifacts.

## Step 27 — Development data and scoring

The [development loader](../src/azlingua/data/sentiment.py) checks dataset
revision, audit status, split counts, protected rows and train/validation
overlap. It compares the assignment fingerprints in the audit and split
reports. The full split integrity tests independently recompute the fingerprint.
The loader reads only the training and validation partitions. Each returned
DataFrame defaults to `text` and `labels` indexed by `source_id`.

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

## Steps 31–33 — Sentiment classifiers

Each module fits two independent scikit-learn pipelines on the same 12
training sentences. Each pipeline learns its vocabulary, IDF weights and
classifier parameters from training data only. The six validation sentences
pass through the fitted pipeline without changing it.

| Step | Implementation | Settings | Report |
| --- | --- | --- | --- |
| 31 | [MultinomialNB](../src/azlingua/training/naive_bayes.py) | `alpha=1.0` | [Naive Bayes](../reports/metrics/synthetic_naive_bayes.json) |
| 32 | [LogisticRegression](../src/azlingua/training/logistic_regression.py) | `alpha=1.0`, `lbfgs`, `max_iter=1000` | [Logistic regression](../reports/metrics/synthetic_logistic_regression.json) |
| 33 | [LinearSVC](../src/azlingua/training/linear_svm.py) | `C=1.0`, `dual="auto"`, seed 42, `max_iter=5000` | [Linear SVM](../reports/metrics/synthetic_linear_svm.json) |

### Reading the reports

Open `results.word` or `results.char` to inspect the metrics and predictions.
Each prediction pairs the original sentence with its actual and predicted
labels. Naive Bayes and logistic regression return class probabilities.
Their calibration has not been evaluated. Linear SVM returns signed
`decision_scores`. The highest score determines the predicted class.
These scores have no percentage interpretation.

For example, `Qiymətdən narazıyam.` has no active word features. In this
case Naive Bayes falls back to the training class proportions (25% negative,
25% neutral, 50% positive). Logistic regression and Linear SVM use their
intercepts. All three word pipelines predict positive for this negative
sentence. Character TF-IDF activates eight features, yet all three
character pipelines also miss the negative label.

### Expected smoke test results

Both Naive Bayes and logistic regression predicted positive on all six
sentences with either representation (2/6 correct, macro F1 0.1667).
Word SVM classified 2/6 correctly (macro F1 0.3333). Character SVM
classified 3/6 correctly (macro F1 0.4127). It predicted positive for five
sentences and neutral for one, missing both negative examples.

One changed prediction can shift accuracy by 16.7 percentage points here.
Use these values to reproduce the fixture only. Model selection and
performance claims require a separate evaluation on real data.

## Step 34 — Grouped hyperparameter search

The [search module](../src/azlingua/training/tuning.py) pairs each of the
12 training sentences with a hand-written variant. For example, the same
group contains `Qutuda iki kitab var.` and `Qutuda 2 kitab var.` The six
original validation sentences stay outside the search.

`StratifiedGroupKFold` uses seed 42 to build three folds. Each fit uses
16 training rows and scores eight held-out rows (two negative, two neutral
and four positive). All six pipelines reuse the same fold indices.
The code checks group separation and class coverage before fitting.
Each pipeline learns its vocabulary and IDF weights inside each training fold.

| Classifier | Grid parameter | Values |
| --- | --- | --- |
| MultinomialNB | `classifier__alpha` | 0.1, 1.0 |
| LogisticRegression | `classifier__alpha` | 0.1, 1.0 |
| LinearSVC | `classifier__C` | 0.5, 1.0 |

Each classifier setting runs with word ranges (1, 1) and (1, 2) or
character ranges (3, 4) and (3, 5). This gives four candidates per pipeline,
24 candidates in total and 72 fits across three folds.

The [search report](../reports/metrics/synthetic_tuning.json) records each
candidate's fold-level macro F1, mean, standard deviation and rank within
its pipeline. For both SVM representations, all four candidates tied for
first place. With only 12 groups, these rankings serve as a reproducibility
check. `GridSearchCV` uses `refit=False` and saves no trained estimator.

## Step 34.1 — Group-aware development loader

The [loader](../src/azlingua/data/sentiment.py) returns two DataFrames
sorted by `source_id`. Both modes run the same validation and overlap checks.

| Call | Columns in each frame |
| --- | --- |
| `load_development_data()` | `text`, `labels` |
| `load_development_data(include_groups=True)` | `text`, `labels`, `group_id` |

For grouped cross-validation, derive folds from the training frame's
`labels` and `group_id` columns. Use `.iloc` for the returned positional
indices because source IDs can be nonconsecutive. Pass only `text` to
TF-IDF. Keep the separate validation frame outside the search.

The [loader tests](../tests/unit/test_development.py) exercise this interface
with synthetic frames and verify that only train and validation files are
requested. The [search tests](../tests/unit/test_tuning.py) check fold
isolation, training-only feature fitting and agreement with the shared scorer.
