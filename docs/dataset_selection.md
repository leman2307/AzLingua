# Sentiment data selection

## Decision

Use [LocalDoc](https://huggingface.co/datasets/LocalDoc/sentiments_dataset_azerbaijani)
for preprocessing research. Keep [hajili](https://huggingface.co/datasets/hajili/azerbaijani_review_sentiment_classification)
separate as a possible external evaluation source. This decision covers the
sentiment task only. No training, public model release or dataset redistribution
is approved by this review.

## Evidence

The [audit](dataset_audit.md) identified 41,723 distinct normalized LocalDoc
texts with one consistent class after excluding conflicting groups. The counts
are 13,949 negative, 13,838 neutral and 13,936 positive. These counts precede
similarity review. No raw rows were deleted. The review dataset has star-based
proxy labels and 52.962% normalized test-row overlap with its training split.

## Manual sentiment review

One reviewer assessed all 30 LocalDoc texts. The reviewer assigned a definite
class to 17 of 30 texts (56.67% coverage). Of those 17 decisions, 11 matched
the source label (64.71% agreement) and 6 differed. The other 13 texts were
marked uncertain and excluded from the agreement denominator.

| Source label | Chose negative | Chose neutral | Chose positive | Uncertain | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Negative | 5 | 2 | 0 | 3 | 10 |
| Neutral | 1 | 2 | 1 | 6 | 10 |
| Positive | 0 | 2 | 4 | 4 | 10 |
| **Total** | **6** | **6** | **5** | **13** | **30** |

Uncertainty was most frequent among texts labeled neutral (6 of 10).
Four of the six disagreements involved a positive or negative source label
that the reviewer judged neutral. A useful follow-up is to distinguish
the author's expressed opinion from the tone of a reported event.

The [aggregate report](../reports/metrics/manual_review.json) summarizes
one small, class-balanced sample. It cannot establish corpus-wide label
accuracy, model performance or agreement between independent human reviewers.
The review did not change any source labels.

### Sampling and annotation

The sampler selected 10 distinct, label-consistent keys per class from sorted
keys using seed 42. A second shuffle with seed 2201 changed the presentation
order. The terminal displayed each original text without its source label,
earlier readings or item-level scores. The earlier pilot covered the same
items, so prior exposure could have influenced judgments. Keep reviewed items
and their near-duplicate groups out of the final test set.

### Running a review

From the repository root, use the development environment to run

```powershell
python scripts/generate_review_sample.py
```

Judge the author's expressed sentiment. Choose P for positive, N for negative,
Z for neutral or U for uncertain. Use neutral for factual statements without
an expressed opinion. Use uncertain for mixed sentiment, unclear sarcasm or
missing context. Press Q to pause and run the same command to resume.

The tool saves item numbers, choices and a sample fingerprint locally in
`data/interim/manual_review/answers.json`. Git ignores this file. Once all 30
items have been assessed, run

```powershell
python scripts/review_selection.py --score
```

Scoring requires the matching local answers. A fresh clone can reproduce the
sample, but a new reviewer may reach different decisions. If every answer is
uncertain, agreement is undefined. Use `--output` with a separate path for
another review to preserve the published aggregate.

### Earlier pilot

The [archived pilot](../reports/metrics/selection_review.json) records one
AI-assisted review (18 agreements, 3 disagreements, 9 unclear). Manual scoring
does not use those answers. The original report stays unchanged.

Run `python scripts/review_selection.py` without flags to reproduce the
near-duplicate screen in `reports/metrics/selection_screen.json`.

## Near-duplicate screening

Compare adjacent sorted keys in forward and reversed order when both texts
have at least 30 characters and share a 12-character prefix or suffix in the
respective order. Score candidate pairs with SequenceMatcher, autojunk disabled.
Of 9,542 candidates, 62 pairs reached 0.95 similarity, covering 84 keys.
Three pairs had different labels. This heuristic misses some variants and can
flag legitimate differences such as negation. No pair was deleted.

## Phase 3 handoff

1. Keep the pinned raw files immutable. Retain text and a separate comparison key.
2. Quarantine the 29 conflicting key groups (66 rows). Keep one representative
   per remaining exact normalized key with its source ID.
3. Review near matches before splitting. Group connected variants together.
   Keep the reviewed sample groups out of the final test set. Check group
   disjointness across train, validation and test before feature extraction.
4. Preserve Azerbaijani letters, emoji and negation. Fit learned transformations
   on training data only. Use model-specific text processing.
5. For any external evaluation, exclude shared keys across sources, review the
   rating mapping and assess duplicates. Never tune on external evaluation data.

## Open questions

The [pinned dataset card](https://huggingface.co/datasets/LocalDoc/sentiments_dataset_azerbaijani/blob/959dc4eb949873728cb4ce43c1b4a14d4dc32239/README.md)
lists CC BY-NC-SA 4.0 in metadata. Its description names CC BY-NC 4.0 and
also describes an adaptation restriction inconsistent with both standard
licenses. Confirm the intended terms with the publisher before training and
separately assess release rights. The original collection process and overall
annotation quality remain unverified. The audit flag records completion of
the automated checks only.
