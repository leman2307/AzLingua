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

## Near-duplicate grouping

The [grouping report](../reports/metrics/localdoc_near_duplicates.json)
covers all 41,723 retained records. The screen compares adjacent keys in
forward and reverse-character sort order. Both keys must have at least
30 characters and share a 12-character prefix or suffix in the corresponding
order. Of 9,542 candidate pairs, 62 scored at least 0.95 with
`SequenceMatcher(autojunk=False)`. Three pairs had different source labels.

Each match connects two records. If A matches B and B matches C, all three
share a group even if A and C do not match directly. The smallest source ID
in each connected component serves as its stable `group_id`.

| Records per group | Groups |
| ---: | ---: |
| 1 | 41,639 |
| 2 | 26 |
| 3 | 2 |
| 5 | 2 |
| 8 | 2 |

Of 41,671 groups, 32 contain multiple records (84 texts in total).
Three groups contain different labels. A small edit can reverse sentiment,
so the pipeline keeps all texts and labels and flags these groups with
`has_mixed_labels`. The screen can miss short texts and non-adjacent variants.

The pipeline sets `exclude_from_test` for every member of a group containing
a manually reviewed text. On this snapshot the 30 reviewed texts account for
all 30 flagged rows.

## Group-aware train, validation and test splits

The [split report](../reports/metrics/localdoc_splits.json) records the
80/10/10 split of the retained LocalDoc training snapshot. These partitions
are specific to AzLingua.

| Split | Texts | Groups | Negative | Neutral | Positive |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 33,378 | 33,334 | 11,159 | 11,070 | 11,149 |
| Validation | 4,172 | 4,169 | 1,395 | 1,384 | 1,393 |
| Test | 4,173 | 4,168 | 1,395 | 1,384 | 1,394 |
| Total | 41,723 | 41,671 | 13,949 | 13,838 | 13,936 |

![Split sizes and sentiment proportions for each partition](../reports/figures/localdoc_split_distribution.png)

Training includes all 30 manually reviewed texts and the six texts from
the three mixed-label groups reviewed before splitting. These 36 records
retain their source labels and are excluded from validation and testing.

For each sentiment class, the splitter shuffles the remaining groups with
a seeded NumPy generator (seed 42). It selects whole groups nearest to 10%
of the class total for testing, then extends the selection to 20% for the
combined test and validation sets. All remaining groups go to training.
Each class must be within 0.5 percentage points of its target in each split.

The integration tests verified that no detected group spans multiple splits.
The separate leakage audit is still pending. Use validation for model selection
and reserve the test set for final evaluation.

### Reproduce and verify

From the repository root with the pinned raw snapshot and development
environment available, run

```powershell
python scripts/deduplicate_localdoc.py
python scripts/group_near_duplicates.py
python scripts/export_localdoc_splits.py
python scripts/plot_split_distribution.py
python -m unittest discover -s tests/unit -v
python -m unittest discover -s tests/integration -v
```

The grouping script checks the retained rows, sample fingerprint and archived
screening counts. It verifies both Parquet files after writing and keeps
`grouped.parquet` and `near_duplicate_pairs.parquet` under
`data/interim/localdoc/` locally. Only aggregate statistics go into the report.

The exporter verifies the grouping against the pinned snapshot and checks
each Parquet file after writing. The local files are `train.parquet`,
`validation.parquet` and `test.parquet` under `data/processed/localdoc/`.
The report includes a SHA-256 fingerprint of the source ID, group ID and
split assignments sorted by source ID. The integration tests recompute it
from the exported partitions. The figure uses only aggregate counts.

## Phase 3 handoff

1. Keep the pinned raw files immutable and reuse the same split assignments.
2. Complete the leakage audit before feature extraction. Check for missed
   near matches across partitions and document any residual overlap.
3. Preserve Azerbaijani letters, emoji and negation. Fit learned transformations
   on training data only. Use model-specific text processing.
4. For any external evaluation, exclude shared keys across sources, review the
   rating mapping and assess duplicates. Never tune on external evaluation data.

## Open questions

The [pinned dataset card](https://huggingface.co/datasets/LocalDoc/sentiments_dataset_azerbaijani/blob/959dc4eb949873728cb4ce43c1b4a14d4dc32239/README.md)
lists CC BY-NC-SA 4.0 in metadata. Its description names CC BY-NC 4.0 and
also describes an adaptation restriction inconsistent with both standard
licenses. Confirm the intended terms with the publisher before training and
separately assess release rights. The original collection process and overall
annotation quality remain unverified. The audit flag records completion of
the automated checks only.
