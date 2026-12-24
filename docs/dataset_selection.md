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

## Split leakage audit

The initial split had no shared normalized keys or group IDs, but a broader
search found **11 near-duplicate pairs across partitions**. Six linked
training to validation and five linked training to test. The pairs involved
21 distinct texts in 10 connected components.

### Why the initial screen missed them

The baseline compared adjacent keys in forward and reversed sort order.
Both texts had to contain at least 30 characters and share a 12-character
prefix or suffix. Ten of the 11 missed pairs contained a shorter text.
The remaining pair shared a boundary but escaped the adjacency check.

The [global screen](../src/azlingua/preprocessing/global_matches.py) searches
all partitions together. It indexes six-character blocks, checks length
compatibility and falls back to direct comparison for very short keys.
Both screens score lexicographically ordered normalized keys with
`SequenceMatcher(autojunk=False)` and an inclusive threshold of 0.95.
A match constrains split placement. The source labels remain unchanged
because even a small edit can reverse sentiment.

| Measure | Baseline | After repair |
| --- | ---: | ---: |
| Retained texts | 41,723 | 41,723 |
| Pairs detected by the grouping screen | 62 | 111 |
| Connected components including singletons | 41,671 | 41,651 |
| Components with multiple texts | 32 | 48 |
| Components with mixed labels | 3 | 5 |
| Cross-split pairs found by the broader audit | 11 | 0 |

### How the split was repaired

The [grouping pipeline](../scripts/group_near_duplicates.py) preserves
`baseline_group_id` and `baseline_excluded` so the original assignments
can be reconstructed. The baseline shuffled eligible groups within each
class using seed 42 and selected whole groups nearest the cumulative 10%
and 20% row targets for test and validation.

The [splitter](../src/azlingua/data/splitting.py) then keeps each connected
component together, using its smallest source ID as the group ID. Components
that crossed split boundaries go to training. Six validation and five test
records moved to training. All other assignments stayed fixed. The original
[preview](../reports/metrics/localdoc_remediation_preview.json) and the
[applied repair](../reports/metrics/localdoc_remediation.json) record this
change. The preview script is only for the pre-repair snapshot.

## Group-aware train, validation and test splits

The [current split report](../reports/metrics/localdoc_splits.json) covers
AzLingua partitions of the LocalDoc training snapshot. Each class remains
within 0.5 percentage points of the 80/10/10 targets.

| Split | Texts | Groups | Negative | Neutral | Positive |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 33,389 | 33,325 | 11,159 | 11,071 | 11,159 |
| Validation | 4,166 | 4,163 | 1,395 | 1,383 | 1,388 |
| Test | 4,168 | 4,163 | 1,395 | 1,384 | 1,389 |
| Total | 41,723 | 41,651 | 13,949 | 13,838 | 13,936 |

![Split sizes and sentiment proportions](../reports/figures/localdoc_split_distribution.png)

The 40 protected training rows include 30 manually reviewed texts and 10
texts from five [mixed-label groups](../reports/metrics/localdoc_near_duplicates.json).
The [exact overlap audit](../reports/metrics/localdoc_split_overlap.json)
found no shared source IDs, group IDs, raw texts, normalized keys or keys
after URL removal across any two partitions. The [independent similarity
audit](../reports/metrics/localdoc_cross_split_near_duplicates.json) found
zero cross-split pairs at the 0.95 threshold. Paraphrases and other forms of
semantic overlap may still exist.

### Reproduce and verify

From the repository root with the pinned raw snapshot and development
environment available, run

```powershell
python scripts/deduplicate_localdoc.py
python scripts/group_near_duplicates.py
python scripts/export_localdoc_splits.py
python scripts/plot_split_distribution.py
python scripts/audit_split_overlap.py
python scripts/audit_cross_split_near_duplicates.py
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

The local run passed all 94 tests (82 unit and 12 integration), including
18 leakage regressions. The [unit tests](../tests/unit/test_leakage_prevention.py)
compare the filters with exhaustive scoring on synthetic inputs and inject
known collisions. The [integration tests](../tests/integration/test_leakage_regression.py)
reconstruct the original 11 crossings, verify both assignment fingerprints,
check all 111 matches and rerun both audits. Full integration coverage
requires the local dataset. A skipped dataset check does not verify the split.

## Phase 3 handoff

1. Keep the pinned raw files immutable and reuse the same split assignments.
2. Repeat both audits after any preprocessing or split change. Use validation
   for model selection and reserve the test set for final evaluation.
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
