"""nlp/attention - Attention Mechanisms in PyTorch.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.5)

This package implements attention mechanisms:
- Scaled Dot-Product Attention (Vaswani et al.)
- Additive Attention (Bahdanau et al.)
- Multiplicative Attention (Luong et al. - dot, general, concat)
- Single-Head Self-Attention
- Multi-Head Attention (MHA)
- Attention distribution visualization (heatmaps)
- Interpretable Attention-pooled Log Classifier
"""

from .scaled_dot_product import scaled_dot_product_attention, ScaledDotProductAttention
from .additive_attention import AdditiveAttention
from .multiplicative_attention import MultiplicativeAttention
from .self_attention import SelfAttention
from .multi_head_attention import MultiHeadAttention
from .attention_visualization import plot_attention_heatmap
from .attention_classifier import AttentionLogClassifier, run_attention_experiment

__all__ = [
    "scaled_dot_product_attention",
    "ScaledDotProductAttention",
    "AdditiveAttention",
    "MultiplicativeAttention",
    "SelfAttention",
    "MultiHeadAttention",
    "plot_attention_heatmap",
    "AttentionLogClassifier",
    "run_attention_experiment",
]
