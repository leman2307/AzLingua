# Sentiment dataset quality audit

Run `python scripts/audit_datasets.py` from the repository root after downloading
the pinned files. The aggregate results in [dataset_audit.json](../reports/metrics/dataset_audit.json)
include the source revisions. The audit checks each file against its configured
size and SHA-256 before loading it. It does not change the raw data.

## Split profiles

| Measure | LocalDoc train | hajili train | hajili test |
|---|---:|---:|---:|
| Rows | 42,000 | 127,537 | 31,885 |
| Blank or missing text | 0 | 3 | 0 |
| Invalid or missing class | 0 | 0 | 0 |
| Extra identical rows across all columns | 215 | 59,379 | 13,297 |
| Distinct exact texts | 41,756 | 64,686 | 17,632 |
| Distinct normalized texts | 41,752 | 62,858 | 17,119 |
| Normalized texts with conflicting classes | 29 | 526 | 161 |
| Rows in conflicting groups | 66 | 53,934 | 11,604 |
| Distinct normalized texts with a single class | 41,723 | 62,332 | 16,958 |
| Median length in characters | 73 | 10 | 10 |
| 95th percentile length | 292 | 125 | 122 |
| Rows containing at least one tracked Azerbaijani character | 36,000 | 70,786 | 17,720 |

A full-row duplicate repeats all columns, including upvotes where present.
Text matching ignores metadata. Valid text statistics exclude blanks and invalid
classes. CSV empty fields are retained as empty strings. Comparison keys use NFC,
Azerbaijani-aware lowercase and collapsed whitespace. Punctuation, emojis and
diacritics are preserved. Character coverage alone cannot identify a language.

## Class counts before filtering

| Source | Negative | Neutral | Positive |
|---|---:|---:|---:|
| LocalDoc | 14,000 | 14,000 | 14,000 |
| hajili train | 16,396 | 2,763 | 108,378 |
| hajili test | 4,079 | 670 | 27,136 |

LocalDoc supplies classes. For hajili, stars 1-2, 3 and 4-5 are provisional
negative, neutral and positive proxies respectively. A three-star rating may
express mixed sentiment. Class consistency cannot establish annotation accuracy.

## Leakage risk

Of 31,885 hajili test rows, 16,429 (51.526%) match a training text exactly.
After normalization, 16,887 (52.962%) match, spanning 2,196 distinct keys.
The denominator counts rows, so frequent reviews contribute multiple times.
The two sources share 100 normalized keys covering 139 hajili rows.

Avoid evaluating on the unmodified hajili test split after training on hajili.
For a new experiment, assign whole text groups to one split and verify disjoint
keys. For external evaluation against a LocalDoc model, exclude shared keys
and account for repeated reviews and differences in label definitions.

## Candidate decision

LocalDoc remains the leading candidate pending license clarification and a
manual check of label quality. Counting one row per consistent normalized key
would yield 13,949 negative, 13,838 neutral and 13,936 positive texts.
These are hypothetical filtering counts. No rows have been removed.
Fuzzy near-duplicates and semantic label accuracy remain unmeasured.
No model was trained or scored.
