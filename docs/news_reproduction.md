# Reproduce AzLingua v1.0.0

Use the [Windows setup](../README.md#getting-started) and the pinned project
environment. Run commands from the repository root with the virtual environment
active. The [Kaggle manifest](../configs/az_news_sentiment.json) identifies the
exact source. Model binaries and raw headlines stay local.

## Rebuild a local inference artifact from a fresh release checkout

Keep the committed reports and selection files intact. The review sample
is reconstructed from the published seed and the pinned input. The EDA step
reads the aggregate audit and review reports. It needs no private responses.

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m azlingua.data.news
python -m azlingua.data.news_eda
python -m azlingua.data.news_split
python -m azlingua.training.news_release --version 1.0.0
python -m azlingua.inference.news --text "Bakıda yeni məktəb açıldı"
python -m azlingua.inference.news --batch "Yol bağlandı" "Yeni park açıldı"
```

Only run the publish command when the local version directory is absent.
If fingerprints differ, compare the pinned dependencies, data and split
assignment before proceeding. The saved validation metrics must reproduce.
Never replace a release's reference records to bypass a mismatch.

## Evaluation history

The original run used `azlingua.data.news_leakage`, then
`azlingua.training.news_experiment` and `azlingua.evaluation.news_comparison`.
Selection was frozen before the single held-out evaluation. Keep those
records intact. Repeat experiments belong in separate working directories
with their own reports. Do not tune against released test scores.

## Local verification

```powershell
python -m unittest discover -s tests/unit
python -m azlingua.evaluation.v1
```

The second command checks the reference reports and local model, then
refreshes the model card and confusion matrix. It requires the completed
evaluation history. It does not score the test partition again.
