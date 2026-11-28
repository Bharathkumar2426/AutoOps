"""log_classifier.py - High-Level Log Classification Engine.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.7)

Provides a unified interface for operational log classification:
- Combines tokenizer and model wrapper.
- Supports both pretrained BERT weights (when available locally) and EducationalBERTClassifier.
- Returns structured predictions with category labels, class probabilities, and confidence scores.
"""

from typing import List, Dict, Any, Union, Optional
import torch
import torch.nn.functional as F

try:
    from .tokenizer import PretrainedTokenizerWrapper, OfflineBERTTokenizer
    from .model_wrapper import BERTModelWrapper, EducationalBERTClassifier
except (ImportError, ValueError):
    from nlp.pretrained.tokenizer import PretrainedTokenizerWrapper, OfflineBERTTokenizer
    from nlp.pretrained.model_wrapper import BERTModelWrapper, EducationalBERTClassifier


CATEGORIES = ["Database", "Network", "Security", "Resource", "Application"]
CATEGORY_TO_ID = {cat: i for i, cat in enumerate(CATEGORIES)}
ID_TO_CATEGORY = {i: cat for i, cat in enumerate(CATEGORIES)}


class LogClassifier:
    """
    Inference and classification engine for operational system logs.
    """

    def __init__(
        self,
        model: Union[BERTModelWrapper, EducationalBERTClassifier],
        tokenizer: Optional[Union[PretrainedTokenizerWrapper, OfflineBERTTokenizer]] = None,
        categories: Optional[List[str]] = None
    ):
        self.model = model
        self.categories = categories if categories is not None else CATEGORIES
        self.id_to_category = {i: cat for i, cat in enumerate(self.categories)}

        if tokenizer is not None:
            self.tokenizer = tokenizer
        else:
            self.tokenizer = OfflineBERTTokenizer()

        self.model.eval()

    def classify(self, text: str) -> Dict[str, Any]:
        """
        Classifies a single operational log message.

        Parameters:
        -----------
        text: str
            Raw log message string.

        Returns:
        --------
        Dict[str, Any]:
            - text: Input message.
            - tokens: Tokenized sequence.
            - category: Predicted category name.
            - category_id: Predicted category index.
            - confidence: Confidence probability of top prediction.
            - probabilities: Class-to-probability mapping.
        """
        enc = self.tokenizer.encode_plus(text, return_tensors="pt")
        input_ids = enc["input_ids"]
        attention_mask = enc.get("attention_mask")
        token_type_ids = enc.get("token_type_ids")

        with torch.no_grad():
            if isinstance(self.model, EducationalBERTClassifier):
                logits, _ = self.model(input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
            else:
                logits = self.model(input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)

            probs = F.softmax(logits, dim=-1)[0]
            top_id = int(torch.argmax(probs).item())
            confidence = float(probs[top_id].item())

        prob_dict = {
            self.id_to_category.get(i, f"Class_{i}"): round(float(p), 4)
            for i, p in enumerate(probs.tolist())
        }

        tokens = self.tokenizer.tokenize(text) if hasattr(self.tokenizer, "tokenize") else []

        return {
            "text": text,
            "tokens": tokens,
            "category": self.id_to_category.get(top_id, f"Class_{top_id}"),
            "category_id": top_id,
            "confidence": round(confidence, 4),
            "probabilities": prob_dict,
        }

    def batch_classify(self, texts: List[str]) -> List[Dict[str, Any]]:
        """Classifies a list of log messages."""
        return [self.classify(t) for t in texts]
