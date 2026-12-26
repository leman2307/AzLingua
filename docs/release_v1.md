# AzLingua v1.0.0 — Traditional NLP

**AzLingua v1.0.0** classifies the event tone of Azerbaijani news headlines as negative, neutral or positive. The selected pipeline was `linear_svm/char`. It scored **0.8211 macro F1** and **82.17% accuracy** on 443 held-out headlines.

- Group-aware training and validation for Azerbaijani news headlines
- Six word and character TF-IDF pipelines plus a majority baseline
- Versioned local artifacts, single-text inference and batch prediction
- Aggregate evaluation reports and reproducible experiment configuration

See `docs/news_model_card.md` and `docs/news_reproduction.md`.
This source release excludes private annotations, raw data and model binaries.
