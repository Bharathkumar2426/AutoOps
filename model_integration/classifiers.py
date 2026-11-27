"""classifiers.py - Unified Inference Implementations for AutoOps Log Classifiers.

AutoOps AI – Phase 4.8: Model Saving and Integration Preparation

This module implements concrete, standardized inferencers for:
1. NaiveBayesLogInferencer: Scikit-learn MultinomialNB (Phase 3).
2. MLPLogInferencer: PyTorch LogClassifierMLP (Phase 4.4).
3. LSTMLogInferencer: PyTorch LogClassifierLSTM (Phase 4.5).

Key Architectural Standards:
- All three models return standardized ClassificationResult dataclasses.
- Distinguishes uncalibrated neural network softmax scores from calibrated probabilities.
- Handles empty, whitespace, and out-of-vocabulary inputs gracefully with structured errors.
- Enforces safe PyTorch loading with weights_only=True.
- Resolves paths relative to project root with support for configurable artifact paths.
"""

from pathlib import Path
import time
from typing import Dict, Any, Optional
import numpy as np
import torch
import joblib

import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "deep_learning" / "log_classification"))
sys.path.insert(0, str(PROJECT_ROOT / "deep_learning" / "sequence_learning"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from schemas import ClassificationResult
from base_inferencer import BaseLogClassifier
from preprocessing import LogTextPreprocessor
from model import LogClassifierMLP
from tokenizer import LogTokenizer
from vocabulary import Vocabulary, PAD_IDX, UNK_IDX
from sequence_pipeline import pad_or_truncate_sequence
from lstm_model import LogClassifierLSTM

CLASSES = ["INFO", "WARNING", "ERROR"]


class NaiveBayesLogInferencer(BaseLogClassifier):
    """
    Standardized inference engine for the Phase 3 Naive Bayes classifier.
    """
    def __init__(
        self,
        model_path: Optional[Path] = None,
        vectorizer_path: Optional[Path] = None,
        artifact_root: Optional[Path] = None
    ):
        super().__init__(artifact_root=artifact_root)
        root = self.artifact_root or PROJECT_ROOT
        self.model_path = Path(model_path) if model_path else (root / "ml" / "models" / "log_classifier.joblib")
        self.vectorizer_path = Path(vectorizer_path) if vectorizer_path else (root / "ml" / "models" / "tfidf_vectorizer.joblib")
        self.classifier = None
        self.vectorizer = None
        self.classes_ = CLASSES

    def validate(self) -> bool:
        return self.model_path.exists() and self.vectorizer_path.exists()

    def load(self) -> None:
        if not self.validate():
            raise FileNotFoundError(
                f"Naive Bayes artifacts missing!\n"
                f"Model: {self.model_path} (exists={self.model_path.exists()})\n"
                f"Vectorizer: {self.vectorizer_path} (exists={self.vectorizer_path.exists()})"
            )
        self.vectorizer = joblib.load(self.vectorizer_path)
        self.classifier = joblib.load(self.model_path)
        self.classes_ = list(self.classifier.classes_) if hasattr(self.classifier, "classes_") else CLASSES
        self.is_loaded = True

    def get_metadata(self) -> Dict[str, Any]:
        return {
            "model_name": "NaiveBayesLogClassifier",
            "framework": "scikit-learn",
            "vocabulary_size": len(self.vectorizer.vocabulary_) if self.vectorizer else 0,
            "classes": self.classes_,
            "model_path": str(self.model_path),
            "vectorizer_path": str(self.vectorizer_path)
        }

    def predict(self, message: str) -> ClassificationResult:
        if not self.is_loaded:
            self.load()

        t0 = time.perf_counter()

        # Input validation
        if not message or not isinstance(message, str) or not message.strip():
            return ClassificationResult(
                model_name="NaiveBayesLogClassifier",
                input_message=message,
                status="REJECTED",
                error="Empty or whitespace-only log message provided. Cannot classify."
            )

        cleaned = message.strip()
        vec = self.vectorizer.transform([cleaned])
        pred_label = self.classifier.predict(vec)[0]

        probs_dict = {}
        confidence = 0.0
        if hasattr(self.classifier, "predict_proba"):
            probs = self.classifier.predict_proba(vec)[0]
            for cls_name, p in zip(self.classifier.classes_, probs):
                probs_dict[str(cls_name)] = round(float(p), 4)
            confidence = float(np.max(probs))

        latency = (time.perf_counter() - t0) * 1000.0
        oov = bool(vec.nnz == 0)

        return ClassificationResult(
            model_name="NaiveBayesLogClassifier",
            input_message=cleaned,
            predicted_label=str(pred_label),
            confidence_score=confidence,
            is_calibrated=True,  # MultinomialNB provides Bayesian posterior distribution
            class_probabilities=probs_dict,
            inference_latency_ms=latency,
            status="SUCCESS",
            metadata={"out_of_vocabulary": oov, "non_zero_tokens": int(vec.nnz)}
        )


class MLPLogInferencer(BaseLogClassifier):
    """
    Standardized inference engine for the Phase 4.4 PyTorch MLP classifier.
    """
    def __init__(
        self,
        checkpoint_path: Optional[Path] = None,
        preprocessor_path: Optional[Path] = None,
        artifact_root: Optional[Path] = None
    ):
        super().__init__(artifact_root=artifact_root)
        root = self.artifact_root or PROJECT_ROOT
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else (
            root / "deep_learning" / "log_classification" / "outputs" / "log_classifier_pytorch.pt"
        )
        self.preprocessor_path = Path(preprocessor_path) if preprocessor_path else (
            root / "deep_learning" / "log_classification" / "outputs" / "text_preprocessor.joblib"
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.preprocessor = None
        self.model = None

    def validate(self) -> bool:
        return self.checkpoint_path.exists() and self.preprocessor_path.exists()

    def load(self) -> None:
        if not self.validate():
            raise FileNotFoundError(
                f"MLP Classifier artifacts missing!\n"
                f"Checkpoint: {self.checkpoint_path} (exists={self.checkpoint_path.exists()})\n"
                f"Preprocessor: {self.preprocessor_path} (exists={self.preprocessor_path.exists()})"
            )

        self.preprocessor = LogTextPreprocessor.load(self.preprocessor_path)
        vocab_dim = len(self.preprocessor.vectorizer.vocabulary_)

        self.model = LogClassifierMLP(input_dim=vocab_dim, num_classes=3).to(self.device)
        state_dict = torch.load(self.checkpoint_path, weights_only=True, map_location=self.device)
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()
        self.is_loaded = True

    def get_metadata(self) -> Dict[str, Any]:
        return {
            "model_name": "LogClassifierMLP",
            "framework": "pytorch",
            "input_dim": len(self.preprocessor.vectorizer.vocabulary_) if self.preprocessor else 59,
            "num_classes": 3,
            "classes": CLASSES,
            "device": self.device.type.upper(),
            "checkpoint_path": str(self.checkpoint_path)
        }

    def predict(self, message: str) -> ClassificationResult:
        if not self.is_loaded:
            self.load()

        t0 = time.perf_counter()

        if not message or not isinstance(message, str) or not message.strip():
            return ClassificationResult(
                model_name="LogClassifierMLP",
                input_message=message,
                status="REJECTED",
                error="Empty or whitespace-only log message provided. Cannot classify."
            )

        cleaned = message.strip()
        tensor_x = self.preprocessor.transform_text_to_tensor(cleaned).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor_x)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        pred_idx = int(np.argmax(probs))
        pred_label = CLASSES[pred_idx]
        confidence = float(probs[pred_idx])
        latency = (time.perf_counter() - t0) * 1000.0

        probs_dict = {CLASSES[i]: round(float(probs[i]), 4) for i in range(len(CLASSES))}

        return ClassificationResult(
            model_name="LogClassifierMLP",
            input_message=cleaned,
            predicted_label=pred_label,
            confidence_score=confidence,
            is_calibrated=False,  # Raw neural network softmax scores are uncalibrated
            class_probabilities=probs_dict,
            inference_latency_ms=latency,
            status="SUCCESS",
            metadata={"device": self.device.type.upper(), "feature_dim": tensor_x.shape[1]}
        )


class LSTMLogInferencer(BaseLogClassifier):
    """
    Standardized inference engine for the Phase 4.5 PyTorch LSTM classifier.
    """
    def __init__(
        self,
        checkpoint_path: Optional[Path] = None,
        vocab_path: Optional[Path] = None,
        artifact_root: Optional[Path] = None,
        max_len: int = 12
    ):
        super().__init__(artifact_root=artifact_root)
        root = self.artifact_root or PROJECT_ROOT
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else (
            root / "deep_learning" / "sequence_learning" / "outputs" / "lstm_log_classifier.pt"
        )
        self.vocab_path = Path(vocab_path) if vocab_path else (
            root / "deep_learning" / "sequence_learning" / "outputs" / "log_vocab.json"
        )
        self.max_len = max_len
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = LogTokenizer()
        self.vocab = None
        self.model = None

    def validate(self) -> bool:
        return self.checkpoint_path.exists() and self.vocab_path.exists()

    def load(self) -> None:
        if not self.validate():
            raise FileNotFoundError(
                f"LSTM Classifier artifacts missing!\n"
                f"Checkpoint: {self.checkpoint_path} (exists={self.checkpoint_path.exists()})\n"
                f"Vocabulary: {self.vocab_path} (exists={self.vocab_path.exists()})"
            )

        self.vocab = Vocabulary.load(self.vocab_path)
        vocab_size = len(self.vocab)

        self.model = LogClassifierLSTM(
            vocab_size=vocab_size,
            embedding_dim=32,
            hidden_dim=24,
            num_classes=3,
            dropout_p=0.30,
            padding_idx=0
        ).to(self.device)

        state_dict = torch.load(self.checkpoint_path, weights_only=True, map_location=self.device)
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()
        self.is_loaded = True

    def get_metadata(self) -> Dict[str, Any]:
        return {
            "model_name": "LogClassifierLSTM",
            "framework": "pytorch",
            "vocab_size": len(self.vocab) if self.vocab else 0,
            "max_sequence_len": self.max_len,
            "embedding_dim": 32,
            "hidden_dim": 24,
            "num_classes": 3,
            "classes": CLASSES,
            "device": self.device.type.upper()
        }

    def predict(self, message: str) -> ClassificationResult:
        if not self.is_loaded:
            self.load()

        t0 = time.perf_counter()

        if not message or not isinstance(message, str) or not message.strip():
            return ClassificationResult(
                model_name="LogClassifierLSTM",
                input_message=message,
                status="REJECTED",
                error="Empty or whitespace-only log message provided. Cannot classify."
            )

        cleaned = message.strip()
        tokens = self.tokenizer.tokenize(cleaned)
        indices = self.vocab.numericalize(tokens)
        padded = pad_or_truncate_sequence(indices, max_len=self.max_len, pad_idx=0)
        tensor_x = torch.tensor([padded], dtype=torch.long, device=self.device)

        with torch.no_grad():
            logits = self.model(tensor_x)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        pred_idx = int(np.argmax(probs))
        pred_label = CLASSES[pred_idx]
        confidence = float(probs[pred_idx])
        latency = (time.perf_counter() - t0) * 1000.0

        probs_dict = {CLASSES[i]: round(float(probs[i]), 4) for i in range(len(CLASSES))}
        unknown_tokens = [t for t in tokens if self.vocab.get_idx(t) == 1]

        return ClassificationResult(
            model_name="LogClassifierLSTM",
            input_message=cleaned,
            predicted_label=pred_label,
            confidence_score=confidence,
            is_calibrated=False,  # Uncalibrated softmax score
            class_probabilities=probs_dict,
            inference_latency_ms=latency,
            status="SUCCESS",
            metadata={
                "tokens": tokens,
                "unknown_tokens": unknown_tokens,
                "token_count": len(tokens)
            }
        )
