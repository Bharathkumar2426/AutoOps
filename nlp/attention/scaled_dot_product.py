"""scaled_dot_product.py - Scaled Dot-Product Attention in PyTorch.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.5)

Implements the fundamental Scaled Dot-Product Attention mechanism:
    Attention(Q, K, V) = softmax( (Q * K^T) / sqrt(d_k) + M ) * V

Key Concepts:
1. Scaling Factor (1 / sqrt(d_k)):
   For large values of d_k, dot products grow large in magnitude, pushing the softmax
   function into regions with extremely small gradients. Dividing by sqrt(d_k) stabilizes
   variances to 1.0 under standard normal assumptions.
2. Additive Masking (M):
   Replaces padded tokens or future causal tokens with a large negative number (-1e9)
   so that their softmax probability evaluates strictly to 0.0, preventing padded positions
   from influencing the attended context representation.
3. Numerical Stability:
   Guards against potential NaN occurrences when entire rows are masked.
"""

from typing import Tuple, Optional
import math
import torch
import torch.nn as nn


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    dropout: Optional[nn.Dropout] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes Scaled Dot-Product Attention.

    Parameters:
    -----------
    query: torch.Tensor
        Query tensor of shape (..., seq_len_q, d_k).
    key: torch.Tensor
        Key tensor of shape (..., seq_len_k, d_k).
    value: torch.Tensor
        Value tensor of shape (..., seq_len_k, d_v).
    mask: Optional[torch.Tensor]
        Mask tensor broadcastable to (..., seq_len_q, seq_len_k).
        Positions with 0 (or False) will be masked out (set to -1e9).
    dropout: Optional[nn.Dropout]
        Optional dropout layer applied to attention probabilities.

    Returns:
    --------
    Tuple[torch.Tensor, torch.Tensor]:
        - Output context tensor of shape (..., seq_len_q, d_v).
        - Attention weight distribution tensor of shape (..., seq_len_q, seq_len_k).
    """
    if query.size(-1) != key.size(-1):
        raise ValueError(
            f"Query feature dimension ({query.size(-1)}) must match Key feature dimension ({key.size(-1)})"
        )
    if key.size(-2) != value.size(-2):
        raise ValueError(
            f"Key sequence length ({key.size(-2)}) must match Value sequence length ({value.size(-2)})"
        )

    d_k = query.size(-1)
    scale = 1.0 / math.sqrt(d_k)

    # 1. Compute raw dot-product scores: (..., seq_len_q, seq_len_k)
    scores = torch.matmul(query, key.transpose(-2, -1)) * scale

    # 2. Apply attention / padding mask
    if mask is not None:
        # If mask is boolean, False indicates masked positions
        # If mask is binary int/float, 0 indicates masked positions
        if mask.dtype == torch.bool:
            scores = scores.masked_fill(~mask, -1e9)
        else:
            scores = scores.masked_fill(mask == 0, -1e9)

    # 3. Compute attention weights via softmax along key dimension
    attention_weights = torch.softmax(scores, dim=-1)

    # 4. Numerical stability guard: if an entire row was masked, softmax produces NaNs
    if torch.isnan(attention_weights).any():
        attention_weights = torch.nan_to_num(attention_weights, nan=0.0)

    # 5. Optional dropout on attention probabilities
    if dropout is not None:
        attention_weights = dropout(attention_weights)

    # 6. Context vector = weighted sum of values: (..., seq_len_q, d_v)
    output = torch.matmul(attention_weights, value)

    return output, attention_weights


class ScaledDotProductAttention(nn.Module):
    """
    PyTorch module wrapping scaled dot-product attention with optional dropout.
    """

    def __init__(self, dropout_p: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout_p) if dropout_p > 0.0 else None

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return scaled_dot_product_attention(
            query=query,
            key=key,
            value=value,
            mask=mask,
            dropout=self.dropout
        )
