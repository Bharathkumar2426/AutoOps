# AutoOps AI: Intelligent Software Engineering & Operations Platform

AutoOps AI is an end-to-end, modular machine learning and deep learning operations platform designed for automated log analysis, intelligent log event classification, anomaly detection, and production-ready model integration.

---

## 🚀 Key Modules & Capabilities

- **Phase 1: Python Log Analyzer** (`log_analyzer.py`):
  - Pure standard-library regex parser extracting timestamps, levels (`INFO`, `WARNING`, `ERROR`), and messages.
  - Aggregation metrics, timeout detection, repeated error grouping, and human-readable reporting.

- **Phase 2: Comprehensive Test Suite** (`tests/`):
  - Pytest verification for parsing edge cases, malformed logs, missing files, empty inputs, and ML/DL pipelines.

- **Phase 3: Machine Learning Log Classifier** (`ml/`):
  - Multinomial Naive Bayes classification with TF-IDF vectorization.
  - Categorizes logs into `Normal`, `Warning`, and `Error`.

- **Phase 4.1 - 4.3: Deep Learning Fundamentals & PyTorch** (`phase4_deep_learning/`, `deep_learning/`):
  - First-principles implementations of artificial neurons, activation functions, forward/backward propagation, loss functions.
  - Standardized PyTorch training loops with early stopping, learning rate schedulers, and metrics logging.

- **Phase 4.4: Deep Learning Log Classifier** (`deep_learning/log_classification/`):
  - Multi-Layer Perceptron (MLP) architecture in PyTorch for log classification.

- **Phase 4.5: Sequence Learning & LSTM** (`deep_learning/sequence_learning/`):
  - Recurrent neural network with LSTM cells for sequence modeling and temporal pattern classification in log streams.

- **Phase 4.6: Anomaly Detection with Autoencoders** (`deep_learning/anomaly_detection/`):
  - Dense embedding autoencoder with reconstruction error and latent centroid deviation scoring for unsupervised log anomaly detection.

- **Phase 4.7: Model Evaluation & Optimization** (`evaluation_optimization/`):
  - Controlled benchmarking comparing Naive Bayes, MLP, and LSTM on identical held-out test splits.
  - Diagnostic ROC curves, Precision-Recall curves, confusion matrices, and threshold tuning demonstrations.

- **Phase 4.8: Model Saving & Integration** (`model_integration/`):
  - Standardized inference interfaces (`NaiveBayesLogInferencer`, `MLPLogInferencer`, `LSTMLogInferencer`, `AutoencoderAnomalyInferencer`).
  - Unified `ModelRegistry`, non-destructive `ArtifactManager`, dataclass schemas (`ClassificationResult`, `AnomalyDetectionResult`), and self-describing manifests.

---

## 📁 Repository Structure

```text
AutoOps/
├── .gitignore                          # Clean git ignore configuration
├── requirements.txt                    # Project dependencies
├── README.md                           # Documentation overview
├── log_analyzer.py                     # Phase 1 log analyzer
│
├── logs/
│   └── app.log                         # Sample application log file
├── reports/
│   ├── log_summary_report.txt          # Generated log summary report
│   └── model_evaluation.png            # Phase 3 ML evaluation plot
│
├── ml/
│   ├── log_dataset.csv                 # Core log classification dataset
│   ├── log_classifier.py               # Naive Bayes training & evaluation
│   ├── predict_log.py                  # Naive Bayes single/batch predictor
│   └── models/                         # Saved ML models & TF-IDF vectorizers
│
├── deep_learning/
│   ├── anomaly_detection/              # Phase 4.6 Autoencoder anomaly detector
│   ├── log_classification/             # Phase 4.4 MLP classifier
│   ├── sequence_learning/              # Phase 4.5 LSTM sequence classifier
│   ├── pytorch/                        # Phase 4.2 PyTorch building blocks
│   └── training/                       # Phase 4.3 Modular training pipelines
│
├── evaluation_optimization/            # Phase 4.7 Evaluation & diagnostics
│   ├── compare_models.py               # Naive Bayes vs MLP vs LSTM comparison
│   ├── metrics_calculator.py           # Precision, Recall, F1, ROC-AUC calculations
│   ├── diagnose_models.py              # Confusion matrices & error breakdowns
│   ├── tune_thresholds.py              # Threshold calibration demonstrations
│   └── outputs/                        # Comparison reports & diagnostic plots
│
├── model_integration/                  # Phase 4.8 Production inference & registry
│   ├── schemas.py                      # Dataclasses for inference outputs
│   ├── base_inferencer.py              # Base interface for all inferencers
│   ├── classifiers.py                  # Standardized NB, MLP, and LSTM inferencers
│   ├── anomaly_inferencer.py           # Standardized Autoencoder inferencer
│   ├── model_registry.py               # Unified multi-model registry
│   ├── artifact_manager.py             # Packaging & validation manager
│   ├── manifests/                      # Self-describing model manifests
│   └── exported_artifacts/             # Standalone packaged model weights
│
├── phase4_deep_learning/               # Phase 4.1 First-principles deep learning
│   └── 4.1_fundamentals/
│
└── tests/                              # Comprehensive test suite
    ├── test_log_analyzer.py            # Phase 1 & 2 tests
    ├── test_ml_integration.py          # Phase 3 & 4.4 tests
    ├── test_sequence_learning.py       # Phase 4.5 tests
    ├── test_anomaly_detection.py       # Phase 4.6 tests
    ├── test_model_evaluation.py        # Phase 4.7 tests
    └── test_model_integration.py       # Phase 4.8 tests
```

---

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.12 (or 3.10+)
- Git

### Setup
1. Clone the repository:
   ```bash
   git clone <your-repository-url>
   cd AutoOps
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux / macOS:
   source .venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## ⚡ Quick Start

### 1. Run the Python Log Analyzer
```bash
python log_analyzer.py --log-file logs/app.log --output reports/log_summary_report.txt
```

### 2. Run Unified Model Inference via ModelRegistry
```python
from model_integration.model_registry import ModelRegistry

registry = ModelRegistry.create_default()

# Multi-class Log Classification with Naive Bayes, MLP, or LSTM
sample_log = "Connection to database failed after timeout: unable to reach host"
result = registry.predict("naive_bayes", sample_log)
print(f"Predicted class: {result.predicted_class} (confidence: {result.confidence:.3f})")

# Unsupervised Anomaly Detection with Autoencoder
anomaly_res = registry.detect_anomaly("autoencoder", sample_log)
print(f"Is anomaly: {anomaly_res.is_anomaly} (anomaly score: {anomaly_res.anomaly_score:.4f})")
```

### 3. Run Model Evaluation & Comparison
```bash
python evaluation_optimization/compare_models.py
python evaluation_optimization/diagnose_models.py
```

---

## 🧪 Testing

### Backend (Phases 1–11.4)
```bash
py -3.12 -m pytest tests/ -q
```
Includes unit, integration, security hardening (`tests/test_security_reliability_hardening.py`), RAG evaluation (`tests/test_ai_evaluation_framework.py`), agent evaluation (`tests/test_agent_evaluation.py`), and 16-step end-to-end engineering workflow (`tests/test_e2e_engineering_workflow.py`) tests.

### Frontend (`frontend/`)
```bash
cd frontend
npm install
npm run lint
npm run typecheck
npm run test
npm run build
```

### Phase 11–13 Evaluation, Deployment & Integration Documentation
- [GITHUB_INTEGRATION.md](GITHUB_INTEGRATION.md)
- [DEPLOYMENT_PREPARATION.md](DEPLOYMENT_PREPARATION.md)
- [PHASE_11_4_E2E_REPORT.md](PHASE_11_4_E2E_REPORT.md)
- [PHASE_11_RELEASE_READINESS.md](PHASE_11_RELEASE_READINESS.md)
- [reports/phase_11_3_security_reliability_report.md](reports/phase_11_3_security_reliability_report.md)

---

## 📄 License
MIT License. Free for educational and commercial use.
