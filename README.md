# AzLingua

## Azerbaijani Language Intelligence System

AzLingua is an end-to-end Natural Language Processing (NLP)
project for the Azerbaijani language.

The project aims to develop, evaluate, and deploy machine learning
and deep learning models for Azerbaijani text analysis.

## Project Status

Under active development.

Current milestone: V1.0 — Traditional NLP

## Objectives

- Develop Azerbaijani-specific text preprocessing pipelines.
- Perform three-class sentiment classification.
- Implement topic classification.
- Compare traditional machine learning and deep learning models.
- Fine-tune multilingual Transformer models.
- Provide a REST API for text analysis.
- Build an interactive analytics dashboard.
- Support reproducible experiments and model evaluation.

## Planned Models

### Traditional Machine Learning

- Dummy Classifier
- Multinomial Naive Bayes
- Logistic Regression
- Linear Support Vector Machine

### Deep Learning

- Bidirectional Long Short-Term Memory (BiLSTM)

### Transformers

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
| Testing | Pytest |
| Deployment | Docker |

## Development Roadmap

- [ ] V1.0 — Traditional NLP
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

## Results

Experimental results will be published after model training
and evaluation are completed.