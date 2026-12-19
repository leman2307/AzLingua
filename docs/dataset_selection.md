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

Run 'python scripts/review_selection.py' from the root to regenerate the
[screening results](../reports/metrics/selection_review.json) with Python 3.13.
The script checks the LocalDoc snapshot and sample order. It replays recorded
judgments and does not independently annotate the data.

### Label review

A single AI reviewer read a shuffled sample of ten distinct consistent texts
per source class, drawn from sorted comparison keys with seed 42. Source labels
were hidden during reading. The reviewer considered expressed sentiment, treated
factual accounts as neutral, and marked mixed or context-dependent cases unclear.
Among 30 texts, 18 readings agreed, 3 differed and 9 were unclear. Disagreements
included an advertisement, a report of a collision and a reversal of an
initially positive outcome. This is a small diagnostic sample, not an estimate
of dataset accuracy or human inter-annotator agreement. Keep original labels.
Reserve reviewed examples and their groups for development only.

### Near-duplicate screening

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
separately assess release rights. The original collection process and human
annotation quality remain unverified. The audit flag records completion of
the automated checks only.
