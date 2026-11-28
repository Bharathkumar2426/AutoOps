"""nlp/transformers - First-Principles Transformer Architecture in PyTorch.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.6)

This package implements an Encoder-Decoder Transformer from scratch:
- PositionalEncoding & sinusoidal_positional_encoding
- PositionwiseFeedForward (ReLU / GELU)
- TransformerEncoderLayer & TransformerEncoder
- TransformerDecoderLayer & TransformerDecoder
- generate_causal_mask, create_padding_mask, create_target_mask
- TransformerModel (full Seq2Seq model)
- run_transformer_experiment (educational training runner)
"""

from .positional_encoding import PositionalEncoding, sinusoidal_positional_encoding
from .feed_forward import PositionwiseFeedForward
from .encoder import TransformerEncoderLayer, TransformerEncoder
from .decoder import TransformerDecoderLayer, TransformerDecoder, generate_causal_mask
from .transformer_model import (
    TransformerModel,
    create_padding_mask,
    create_target_mask,
)
from .transformer_experiment import run_transformer_experiment

__all__ = [
    "PositionalEncoding",
    "sinusoidal_positional_encoding",
    "PositionwiseFeedForward",
    "TransformerEncoderLayer",
    "TransformerEncoder",
    "TransformerDecoderLayer",
    "TransformerDecoder",
    "generate_causal_mask",
    "create_padding_mask",
    "create_target_mask",
    "TransformerModel",
    "run_transformer_experiment",
]
