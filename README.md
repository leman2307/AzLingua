# AzLingua

## Azerbaijani Language Intelligence System

AzLingua is an end-to-end Natural Language Processing (NLP)
project for the Azerbaijani language.

The project aims to develop, evaluate, and deploy machine learning
and deep learning models for Azerbaijani text analysis.

## Project Status

<!-- AZLINGUA-V1-START -->
**AzLingua v1.0.0** classifies the event tone of Azerbaijani news headlines as negative, neutral or positive. The selected pipeline was `linear_svm/char`. It scored **0.8211 macro F1** and **82.17% accuracy** on 443 held-out headlines.

[Model card](docs/news_model_card.md) · [Reproduce locally](docs/news_reproduction.md) · [Held-out results](reports/metrics/news_heldout_evaluation.json)
<!-- AZLINGUA-V1-END -->

**V1.0 — Traditional NLP** The sentiment pipeline includes
[group-aware data preparation](docs/dataset_selection.md), a development
loader and shared evaluation metrics. Multinomial Naive Bayes, Logistic
Regression and Linear SVM each run with word and character TF-IDF.

[Run the synthetic sentiment checks](docs/sentiment_baselines.md) using
the included Azerbaijani examples. The grouped hyperparameter search
keeps each training sentence and its variant in the same fold across
all six pipelines. No dataset download is required. LocalDoc training
awaits clarification of the dataset terms.

## Getting Started

### Prerequisites

- Python 3.13
- Git
- pip

The development environment has been tested on Windows 11
with Python 3.13.3.

### 1. Clone the repository

```powershell
git clone https://github.com/leman2307/AzLingua.git
Set-Location AzLingua
```

### 2. Create a virtual environment

```powershell
py -3.13 -m venv .venv
```

### 3. Activate the environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install development dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements/dev.txt
```

### 5. Install AzLingua

```powershell
python -m pip install -e .
```

### 6. Verify the installation

```powershell
python scripts/verify_environment.py
```

The verification script checks:

- Python environment
- Dependency compatibility
- Editable package installation
- Azerbaijani Unicode support
- Random seed reproducibility
- TF-IDF vectorization

### Jupyter Notebook

Open the following notebook in VS Code and select the
project's `.venv` Python kernel.

```text
notebooks/00_environment_check.ipynb
```

## Project Structure

```text
azlingua/
├── api/                  # REST API
├── artifacts/            # Trained models and checkpoints
├── configs/              # Experiment configurations
├── dashboard/            # Interactive dashboard
├── data/                 # Local datasets
├── docs/                 # Technical documentation
├── notebooks/            # Research and experiments
├── reports/              # Evaluation results and figures
├── requirements/         # Dependency specifications
├── scripts/              # Development utilities
├── src/azlingua/         # Main Python package
├── tests/                # Automated tests
├── pyproject.toml        # Package configuration
└── README.md
```

## Reproducibility

The project uses pinned dependency versions and a centralized
random seed configuration.

The default random seed is `42`.

```python
from azlingua.utils.seed import RANDOM_SEED, set_seed

set_seed()
```

Randomized Scikit-learn estimators and data splitting operations
should explicitly receive `random_state=RANDOM_SEED`.

## Objectives

- Develop Azerbaijani-specific text preprocessing pipelines.
- Perform three-class sentiment classification.
- Implement topic classification.
- Compare traditional machine learning and deep learning models.
- Fine-tune multilingual Transformer models.
- Provide a REST API for text analysis.
- Build an interactive analytics dashboard.
- Support reproducible experiments and model evaluation.

## Models

### Traditional Machine Learning

- Dummy Classifier
- Multinomial Naive Bayes
- Logistic Regression
- Linear Support Vector Machine

### Deep Learning (planned)

- Bidirectional Long Short-Term Memory (BiLSTM)

### Transformers (planned)

- XLM-RoBERTa

## Planned Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Deep Learning | PyTorch |
| Transformers | Hugging Face Transformers |
| Visualization | Matplotlib, Seaborn, Plotly |
| Backend | FastAPI |
| Dashboard | Streamlit |
| Testing | unittest (current), Pytest (planned) |
| Deployment | Docker |

## Development Roadmap

- [x] V1.0 — Traditional NLP
- [ ] V2.0 — Deep Learning
- [ ] V3.0 — Transformers
- [ ] V4.0 — NLP Intelligence System
- [ ] V5.0 — Production Release

## Evaluation Strategy

Models will be evaluated using held-out data and consistent
evaluation procedures.

The primary model selection metric will be Macro F1-score.

Additional evaluation metrics will include:

- Accuracy
- Precision
- Recall
- Per-class F1-score
- Confusion matrix
- Inference latency
- Model size

## Synthetic checks

On six synthetic validation sentences, word TF-IDF produced four nonzero
vectors and character TF-IDF produced six. This checks feature coverage.
Sentiment performance on held-out LocalDoc data has yet to be measured.

See the [baseline and TF-IDF guide](docs/sentiment_baselines.md) for the
commands, per-class predictions, score interpretation and unit tests.

The [synthetic comparison table](reports/metrics/synthetic_model_comparison.csv)
combines validation scores, training time, prediction latency and serialized
size for seven baselines. The [benchmark guide](docs/sentiment_baselines.md#step-343--training-time)
explains how to reproduce the measurements. These 18 examples exercise the
pipeline and are too few to select a production model.

The [grouped experiment](docs/sentiment_baselines.md#step-35--grouped-experiment)
adds one variant per training sentence, tunes six pipelines and checks
their predictions on the original six validation sentences. See the
[configuration](configs/synthetic_experiment.json) and
[experiment report](reports/metrics/synthetic_experiment.json) to reproduce the run.
