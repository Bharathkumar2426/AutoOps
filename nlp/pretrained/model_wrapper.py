"""model_wrapper.py - BERT and Educational Pretrained Model Wrappers.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.7)

Provides:
1. BERTModelWrapper:
   - Encapsulates Hugging Face AutoModelForSequenceClassification when available locally.
   - Strictly enforces local_files_only=True to prevent automatic network downloads.
   - Raises TransformersNotAvailableError if 'transformers' library is not installed.
   - Raises PretrainedModelNotFoundError if local model path does not exist.
2. EducationalBERTClassifier:
   - A pure PyTorch educational bidirectional Transformer classification model.
   - Implements full BERT embedding stack (Token + Position + Segment) and [CLS] pooling.
   - Operates 100% offline with zero external model dependencies.
   - Explicitly marked as an educational model (is_pretrained=False).
"""

from typing import Optional, Dict, Any, Tuple
from pathlib import Path
import torch
import torch.nn as nn

try:
    from .tokenizer import is_transformers_available, TransformersNotAvailableError, PretrainedModelNotFoundError
    from .bert_fundamentals import BERTEmbeddings
except (ImportError, ValueError):
    from nlp.pretrained.tokenizer import is_transformers_available, TransformersNotAvailableError, PretrainedModelNotFoundError
    from nlp.pretrained.bert_fundamentals import BERTEmbeddings
from nlp.transformers.encoder import TransformerEncoder


class BERTModelWrapper(nn.Module):
    """
    Wrapper for loading and executing pretrained Hugging Face BERT/DistilBERT models.
    Guarantees offline execution and explicit local path validation.
    """

    def __init__(
        self,
        model_path: str,
        num_classes: int = 5,
        dropout_p: float = 0.1
    ):
        super().__init__()
        if not is_transformers_available():
            raise TransformersNotAvailableError()

        path = Path(model_path)
        if not path.exists():
            raise PretrainedModelNotFoundError(model_path, str(path.resolve()))

        self.model_path = str(path)
        self.num_classes = num_classes

        from transformers import AutoModelForSequenceClassification  # type: ignore

        try:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_path,
                num_labels=num_classes,
                local_files_only=True
            )
        except Exception as err:
            raise PretrainedModelNotFoundError(model_path, str(err))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass yielding classification logits.

        Parameters:
        -----------
        input_ids: torch.Tensor
            (batch_size, seq_len)
        attention_mask: Optional[torch.Tensor]
            (batch_size, seq_len)
        token_type_ids: Optional[torch.Tensor]
            (batch_size, seq_len)

        Returns:
        --------
        torch.Tensor: Logits of shape (batch_size, num_classes).
        """
        kwargs: Dict[str, Any] = {"input_ids": input_ids}
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        if token_type_ids is not None and "distilbert" not in self.model_path.lower():
            kwargs["token_type_ids"] = token_type_ids

        outputs = self.model(**kwargs)
        return outputs.logits


class EducationalBERTClassifier(nn.Module):
    """
    Educational Bidirectional Transformer Classifier implementing BERT's core design:
    1. BERTEmbeddings (Token + Learned Position + Segment).
    2. Stacked TransformerEncoderLayers (Bidirectional Self-Attention).
    3. [CLS] Pooler Head with tanh non-linearity.
    4. Linear classification projection to num_classes.

    IMPORTANT:
    This model initializes with random weights and is intended strictly for educational
    demonstration and offline integration testing. It is NOT a substitute for pretrained weights.
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        d_ff: int = 128,
        num_classes: int = 5,
        max_position_embeddings: int = 256,
        type_vocab_size: int = 2,
        dropout_p: float = 0.1,
        pad_idx: int = 0
    ):
        super().__init__()
        self.is_pretrained = False  # Explicit truth marker
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.pad_idx = pad_idx

        # 1. Three-way additive BERT embeddings
        self.embeddings = BERTEmbeddings(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            max_position_embeddings=max_position_embeddings,
            type_vocab_size=type_vocab_size,
            dropout_p=dropout_p,
            pad_idx=pad_idx
        )

        # 2. Bidirectional Transformer Encoder stack
        self.encoder = TransformerEncoder(
            num_layers=num_layers,
            d_model=hidden_size,
            num_heads=num_heads,
            d_ff=d_ff,
            dropout_p=dropout_p
        )

        # 3. [CLS] Pooler (maps the first token's contextual state through tanh)
        self.pooler_dense = nn.Linear(hidden_size, hidden_size)
        self.pooler_activation = nn.Tanh()

        # 4. Final classification head
        self.dropout = nn.Dropout(p=dropout_p) if dropout_p > 0.0 else None
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Parameters:
        -----------
        input_ids: torch.Tensor
            Token IDs of shape (batch_size, seq_len).
        attention_mask: Optional[torch.Tensor]
            Binary mask of shape (batch_size, seq_len) where 1 indicates real token.
        token_type_ids: Optional[torch.Tensor]
            Segment indices of shape (batch_size, seq_len).

        Returns:
        --------
        Tuple[torch.Tensor, torch.Tensor]:
            - Logits: (batch_size, num_classes)
            - Pooled [CLS] representations: (batch_size, hidden_size)
        """
        if input_ids.ndim != 2:
            raise ValueError(f"Expected 2D input_ids, got shape {input_ids.shape}")

        # 1. Embeddings: (batch_size, seq_len, hidden_size)
        embeds = self.embeddings(input_ids, token_type_ids=token_type_ids)

        # 2. Bidirectional Encoder
        encoded, _ = self.encoder(embeds, mask=attention_mask)

        # 3. Extract [CLS] token representation at index 0
        cls_token = encoded[:, 0, :]  # (batch_size, hidden_size)
        pooled_output = self.pooler_activation(self.pooler_dense(cls_token))

        # 4. Classification projection
        out = pooled_output
        if self.dropout is not None:
            out = self.dropout(out)
        logits = self.classifier(out)

        return logits, pooled_output
