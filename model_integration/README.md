# AutoOps AI – Model Integration & Persistence Package

## 1. Overview & Architecture

The `model_integration` package prepares all trained machine learning and deep learning models developed throughout AutoOps AI for future integration into the Intelligent Software Engineering Assistant.

### Key Capabilities
1. **Central Model Registry (`ModelRegistry`):** Unified access point and factory for instantiating and caching loaded models.
2. **Standardized Inference Contracts:**
   - **`ClassificationResult`:** Strongly-typed dataclass output for 3-class log classification models (`NaiveBayes`, `MLP`, `LSTM`).
   - **`AnomalyDetectionResult`:** Strongly-typed dataclass output for unsupervised anomaly detection (`Autoencoder`).
3. **Safe Artifact Deserialization:** Strictly enforces PyTorch `weights_only=True` to prevent arbitrary code execution vulnerabilities. Treats local Joblib artifacts as trusted files only.
4. **Non-Destructive Packaging & Export (`ArtifactManager`):** Safely exports checkpoints, preprocessors, vocabularies, and manifests to an isolated `exported_artifacts/` directory without modifying or deleting original training assets.
5. **Configurable Artifact Roots:** Resolves all paths relative to the AutoOps project root with support for configurable artifact root directories for automated testing.

---

## 2. Directory Structure

```text
model_integration/
├── README.md                  # Comprehensive technical guide and integration documentation
├── __init__.py                # Package exports exposing inferencers, registry, and schemas
├── schemas.py                 # Strongly-typed dataclasses for inputs, outputs, and manifests
├── base_inferencer.py         # Abstract base classes defining standard inferencer lifecycle
├── classifiers.py             # Concrete inferencers for Naive Bayes, PyTorch MLP, and LSTM
├── anomaly_inferencer.py      # Concrete inferencer for the Autoencoder Anomaly Detector
├── artifact_manager.py        # Manifest generation, safe loading, and non-destructive export
├── model_registry.py          # Central registry factory, model caching, and health-checks
├── manifests/                 # Declarative self-describing model manifests (JSON)
│   ├── naive_bayes_manifest.json
│   ├── mlp_manifest.json
│   ├── lstm_manifest.json
│   └── autoencoder_manifest.json
└── exported_artifacts/        # Non-destructively exported copy of all models and assets
    ├── naive_bayes/
    ├── mlp/
    ├── lstm/
    └── autoencoder/
```

---

## 3. How Each Model is Loaded

### A. Naive Bayes Classifier (`NaiveBayesLogInferencer`)
- **Artifacts Loaded:**
  - `ml/models/log_classifier.joblib`: Serialized Scikit-Learn `MultinomialNB` estimator.
  - `ml/models/tfidf_vectorizer.joblib`: Serialized `TfidfVectorizer` (59 vocabulary terms).
- **Loading Flow:** Loaded via `joblib.load()`. Reconstructs class list (`["ERROR", "INFO", "WARNING"]`) and evaluates `predict_proba()`.
- **Confidence Calibration:** `is_calibrated=True` because Multinomial Naive Bayes outputs valid Bayesian posterior class probability distributions.

### B. PyTorch MLP Classifier (`MLPLogInferencer`)
- **Artifacts Loaded:**
  - `deep_learning/log_classification/outputs/log_classifier_pytorch.pt`: PyTorch weights `state_dict`.
  - `deep_learning/log_classification/outputs/text_preprocessor.joblib`: Fitted `LogTextPreprocessor`.
- **Loading Flow:**
  1. Loads preprocessor to dynamically resolve input feature dimensionality (`input_dim = len(vectorizer.vocabulary_) = 59`).
  2. Instantiates `LogClassifierMLP(input_dim=59, num_classes=3)`.
  3. Loads checkpoint strictly via `torch.load(..., weights_only=True)`.
  4. Sets `model.eval()`.
- **Confidence Calibration:** `is_calibrated=False`. Neural network softmax outputs are uncalibrated model scores, not calibrated probabilities.

### C. PyTorch LSTM Classifier (`LSTMLogInferencer`)
- **Artifacts Loaded:**
  - `deep_learning/sequence_learning/outputs/lstm_log_classifier.pt`: PyTorch weights `state_dict`.
  - `deep_learning/sequence_learning/outputs/log_vocab.json`: Token vocabulary (164 tokens).
- **Loading Flow:**
  1. Reconstructs `Vocabulary` with `pad_idx=0` and `unk_idx=1`.
  2. Instantiates `LogClassifierLSTM(vocab_size=164, embedding_dim=32, hidden_dim=24, num_classes=3, padding_idx=0)`.
  3. Loads checkpoint strictly via `torch.load(..., weights_only=True)`.
  4. Sets `model.eval()`.
- **Preprocessing:** Tokenizes via `LogTokenizer`, numericalizes via `Vocabulary`, and pads or truncates to `max_len=12`.

### D. Autoencoder Anomaly Detector (`AutoencoderAnomalyInferencer`)
- **Artifacts Loaded:**
  - `deep_learning/anomaly_detection/outputs/log_autoencoder.pt`: Checkpoint payload dict.
  - `deep_learning/sequence_learning/outputs/log_vocab.json`: Token vocabulary.
  - `deep_learning/anomaly_detection/outputs/anomaly_threshold.json`: Threshold configuration.
- **Loading Flow:**
  1. Reconstructs continuous `DeterministicProjector` with fixed seed 42 (Johnson-Lindenstrauss projection into $\mathbb{R}^{32}$).
  2. Loads reference threshold $\tau_{\text{recon}} = 0.050527$.
  3. Instantiates `LogAutoencoder(input_dim=32, hidden_dim=20, latent_dim=8)`.
  4. Loads checkpoint strictly via `load_compatible_checkpoint()` with tensor dimension verification.

---

## 4. Standardized Inference Contracts

### Classification Response Schema (`ClassificationResult`)
```json
{
  "model_name": "LogClassifierMLP",
  "task_type": "multiclass_classification",
  "input_message": "Database connection failed: pool exhausted",
  "predicted_label": "ERROR",
  "confidence_score": 0.8924,
  "is_calibrated": false,
  "class_probabilities": {
    "INFO": 0.0215,
    "WARNING": 0.0861,
    "ERROR": 0.8924
  },
  "inference_latency_ms": 0.542,
  "status": "SUCCESS",
  "error": null,
  "metadata": {
    "device": "CPU",
    "feature_dim": 59
  }
}
```

### Anomaly Detection Response Schema (`AnomalyDetectionResult`)
```json
{
  "model_name": "LogAutoencoder",
  "task_type": "unsupervised_anomaly_detection",
  "input_message": "Database connection failed: pool exhausted",
  "is_anomaly": false,
  "severity_status": "NORMAL TELEMETRY",
  "reconstruction_mse": 0.040146,
  "threshold": 0.050527,
  "threshold_delta": -0.010381,
  "combined_score": 0.052588,
  "latent_deviation": 0.024884,
  "is_threshold_calibrated": false,
  "inference_latency_ms": 1.054,
  "status": "SUCCESS",
  "error": null,
  "metadata": {
    "token_count": 5,
    "unknown_tokens": []
  }
}
```

---

## 5. Usage Examples

```python
from model_integration import ModelRegistry

# 1. Initialize registry and run health check
registry = ModelRegistry()
health = registry.health_check()
print(f"All models healthy: {health.all_ready}")

# 2. Log Classification via Naive Bayes
nb = registry.get_classifier("naive_bayes")
res_nb = nb.predict("Worker thread pool initialized with 8 active workers")
print(f"Naive Bayes -> {res_nb.predicted_label} (Confidence: {res_nb.confidence_score:.2f})")

# 3. Log Classification via PyTorch MLP
mlp = registry.get_classifier("mlp")
res_mlp = mlp.predict("Failed to send email alert: SMTP server unreachable")
print(f"MLP -> {res_mlp.predicted_label} (Score: {res_mlp.confidence_score:.2f})")

# 4. Log Classification via PyTorch LSTM
lstm = registry.get_classifier("lstm")
res_lstm = lstm.predict("High memory usage: 88% consumed")
print(f"LSTM -> {res_lstm.predicted_label} (Score: {res_lstm.confidence_score:.2f})")

# 5. Unsupervised Anomaly Detection via Autoencoder
ad = registry.get_anomaly_detector()
res_ad = ad.detect("AutoOps service initialized. Version: 1.0.0")
print(f"Autoencoder -> Is Anomaly: {res_ad.is_anomaly} (MSE: {res_ad.reconstruction_mse:.6f}, Threshold: {res_ad.threshold:.6f})")
```

---

## 6. Testing & Verification

Run the dedicated integration test suite:
```powershell
py -3.12 -m pytest tests/test_model_integration.py
```

Run the complete AutoOps AI regression test suite (54 total tests):
```powershell
py -3.12 -m pytest
```

---

## 7. Engineering Limitations & Integration-Readiness Status

1. **Local Integration Ready Only:** Models are verified for in-memory, thread-safe local Python inference. This phase does not include REST API servers, ASGI listeners, Docker packaging, or cloud deployment.
2. **Statistical Threshold Advisory:** The Autoencoder reference threshold ($\tau = 0.050527$) is a statistical baseline derived from 9 normal training logs. Validation separation was 0/2; decisions should be treated as experimental and advisory.
3. **Dataset Scope:** All models were trained on subsets of `ml/log_dataset.csv` (39 authentic records). High confidence in local inference does not equate to industrial production robustness on arbitrary enterprise logs.
