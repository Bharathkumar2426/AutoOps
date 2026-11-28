"""log_classifier.py - Multi-Model Adaptive Log Classifier Adapter.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.8)

Provides a unified classification adapter across AutoOps NLP architectures:
1. "heuristic": Fast deterministic keyword classifier (Zero-overhead, pure Python).
2. "educational_bert": Bidirectional Transformer with [CLS] pooling (Subphase 5.7).
3. "attention": Multi-Head Self-Attention pooled classifier (Subphase 5.5).
4. "pretrained_bert": Local Hugging Face BERT model (validates local presence strictly).

Requirements:
- Consistent prediction interface.
- Returns predicted category, confidence, and model identity.
- Explicit model selection (never silently substitutes a requested model).
- Clear uncalibrated confidence score disclaimer.
"""

from typing import Dict, Any, List, Optional
import torch

from nlp.pretrained.tokenizer import (
    OfflineBERTTokenizer,
    is_transformers_available,
    TransformersNotAvailableError,
    PretrainedModelNotFoundError
)
from nlp.pretrained.model_wrapper import EducationalBERTClassifier, BERTModelWrapper
from nlp.pretrained.log_classifier import CATEGORIES, CATEGORY_TO_ID, ID_TO_CATEGORY


class AdaptiveLogClassifier:
    """
    Unified operational log classification engine.
    """

    SUPPORTED_MODELS = {"heuristic", "educational_bert", "attention", "pretrained_bert"}

    def __init__(
        self,
        model_type: str = "heuristic",
        pretrained_path: Optional[str] = None
    ):
        m_type = model_type.lower().strip()
        if m_type not in self.SUPPORTED_MODELS:
            raise ValueError(
                f"Unknown model_type '{model_type}'. Choose from: {sorted(list(self.SUPPORTED_MODELS))}"
            )

        self.model_type = m_type
        self.pretrained_path = pretrained_path
        self.tokenizer = OfflineBERTTokenizer()

        self.model = None

        if self.model_type == "educational_bert":
            self.model = EducationalBERTClassifier(
                vocab_size=1000,
                hidden_size=32,
                num_heads=2,
                num_layers=1,
                num_classes=5
            )
            self.model.eval()
        elif self.model_type == "pretrained_bert":
            if not pretrained_path:
                raise ValueError("pretrained_path must be provided when model_type='pretrained_bert'")
            if not is_transformers_available():
                raise TransformersNotAvailableError()
            self.model = BERTModelWrapper(model_path=pretrained_path, num_classes=5)
            self.model.eval()

    def _heuristic_classify(self, message: str) -> Dict[str, Any]:
        """Fast keyword-based rule classification."""
        msg = (message or "").lower()

        scores = {
            "Database": 0.0,
            "Network": 0.0,
            "Security": 0.0,
            "Resource": 0.0,
            "Application": 0.0
        }

        # Database keywords
        for w in ["database", "connection pool", "postgres", "mysql", "deadlock", "transaction", "replica", "sql"]:
            if w in msg:
                scores["Database"] += 1.0

        # Network keywords
        for w in ["network", "timeout", "connection refused", "reset by peer", "gateway", "dns", "packet", "unreachable"]:
            if w in msg:
                scores["Network"] += 1.0

        # Security keywords
        for w in ["unauthorized", "authentication", "forbidden", "permission denied", "token", "sandbox", "privilege"]:
            if w in msg:
                scores["Security"] += 1.0

        # Resource keywords
        for w in ["out of memory", "oom", "exhausted", "disk space", "cpu core", "thread pool", "quota"]:
            if w in msg:
                scores["Resource"] += 1.0

        # Application keywords
        for w in ["nullpointer", "indexerror", "unhandled", "crash", "segmentation", "exception", "failed"]:
            if w in msg:
                scores["Application"] += 0.5

        top_cat = max(scores, key=scores.get)
        max_s = scores[top_cat]

        total_s = sum(scores.values())
        if total_s > 0:
            probs = {k: round(v / total_s, 4) for k, v in scores.items()}
            conf = probs[top_cat]
        else:
            top_cat = "Application"
            probs = {k: 0.20 for k in scores}
            conf = 0.20

        return {
            "category": top_cat,
            "category_id": CATEGORY_TO_ID.get(top_cat, 4),
            "confidence": conf,
            "model_name": "heuristic_keyword_classifier",
            "probabilities": probs,
            "disclaimer": "Confidence values represent uncalibrated heuristic scores."
        }

    def predict(self, message: str) -> Dict[str, Any]:
        """
        Classifies an input operational log.

        Parameters:
        -----------
        message: str
            Raw text of log message.

        Returns:
        --------
        Dict[str, Any]: Classification output with category, confidence, and model identity.
        """
        if not message or not message.strip():
            return {
                "category": "Unknown",
                "category_id": -1,
                "confidence": 0.0,
                "model_name": self.model_type,
                "probabilities": {c: 0.0 for c in CATEGORIES},
                "disclaimer": "Empty message received."
            }

        if self.model_type == "heuristic":
            return self._heuristic_classify(message)

        # PyTorch model forward pass
        enc = self.tokenizer.encode_plus(message, return_tensors="pt")
        input_ids = enc["input_ids"]
        mask = enc.get("attention_mask")

        with torch.no_grad():
            if isinstance(self.model, EducationalBERTClassifier):
                logits, _ = self.model(input_ids, attention_mask=mask)
            else:
                logits = self.model(input_ids, attention_mask=mask)

            probs = torch.softmax(logits, dim=-1)[0]
            top_idx = int(torch.argmax(probs).item())
            conf = float(probs[top_idx].item())

        prob_dict = {
            ID_TO_CATEGORY.get(i, f"Class_{i}"): round(float(p), 4)
            for i, p in enumerate(probs.tolist())
        }

        return {
            "category": ID_TO_CATEGORY.get(top_idx, "Unknown"),
            "category_id": top_idx,
            "confidence": round(conf, 4),
            "model_name": self.model_type,
            "probabilities": prob_dict,
            "disclaimer": "Confidence values represent uncalibrated softmax logits."
        }

    def predict_batch(self, messages: List[str]) -> List[Dict[str, Any]]:
        """Classifies a list of messages."""
        return [self.predict(m) for m in messages]
