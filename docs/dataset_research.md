# Dataset Research

## Overview

AzLingua requires Azerbaijani-language datasets for sentiment
classification and topic classification.

The initial sentiment classification task targets three classes:

- Negative
- Neutral
- Positive

## Selection Criteria

Candidate datasets are evaluated according to:

- Language authenticity
- Dataset size
- Annotation quality
- Label consistency
- Class distribution
- Missing values
- Duplicate records
- Licensing
- Accessibility
- Reproducibility
- Potential data leakage

## Candidate 1 — LocalDoc Sentiments Dataset

### Source

https://huggingface.co/datasets/LocalDoc/sentiments_dataset_azerbaijani

### Published Metadata

| Property | Value |
|---|---|
| Publisher | LocalDoc |
| Language | Azerbaijani |
| Records | 42,000 |
| Text column | text |
| Label column | labels |
| Classes | 3 |
| Available split | train |
| License metadata | CC BY-NC-SA 4.0 |

### Labels

- positive
- negative
- neutral

### Strengths

- Direct three-class sentiment labels.
- Multiple text sources.
- Azerbaijani social media and review content.
- Informal language examples.

### Limitations and Open Questions

- Annotation methodology requires investigation.
- Class distribution has not been independently measured.
- Duplicate and conflicting labels require verification.
- License metadata and dataset description are inconsistent.

### Research Status

Primary candidate for sentiment classification.
Final selection is pending licensing and quality verification.

## Candidate 2 — Azerbaijani Review Sentiment Classification

### Source

https://huggingface.co/datasets/hajili/azerbaijani_review_sentiment_classification

### Published Metadata

| Property | Value |
|---|---|
| Publisher | hajili |
| Language | Azerbaijani |
| Records | 159,422 |
| Text column | content |
| Rating column | score |
| Additional column | upvotes |
| Available splits | train, test |
| License metadata | MIT |

### Proposed Label Mapping

| Rating | Sentiment |
|---|---|
| 1-2 | Negative |
| 3 | Neutral |
| 4-5 | Positive |

### Strengths

- Large collection of Azerbaijani reviews.
- Relevant to customer feedback analysis.
- Existing training and test splits.

### Limitations and Open Questions

- Sentiment labels must be derived from ratings.
- Three-star reviews may express mixed sentiment.
- Class imbalance requires investigation.
- Duplicate and contradictory reviews require verification.
- Dataset provenance requires further investigation.

### Research Status

Secondary candidate for sentiment classification and
potential cross-domain evaluation.

## Preliminary Experimental Strategy

1. Verify dataset licensing and accessibility.
2. Inspect dataset schemas.
3. Measure missing values and duplicate records.
4. Evaluate label consistency and class distribution.
5. Investigate overlap between candidate datasets.
6. Select the primary training dataset.
7. Evaluate the feasibility of external validation.

## Data Leakage Prevention

- Check for exact and near-duplicate texts.
- Prevent overlapping text groups across dataset splits.
- Fit vocabulary and feature extraction on training data only.
- Reserve test data for final evaluation.
- Keep external evaluation data separate from model selection.

## Current Status

Dataset discovery completed.

All dataset sizes and schema descriptions are based on
published source metadata.

Independent data quality measurements are pending.

No model training has been performed.