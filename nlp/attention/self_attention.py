"""self_attention.py - Single-Head Self-Attention in PyTorch.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.5)

Implements Single-Head Self-Attention:
    Q = X * W_Q,  K = X * W_K,  V = X * W_V
    Context = Attention(Q, K, V) * W_O

Allows tokens within the same sequence to attend directly to one another,
capturing long-range contextual relationships regardless of token distance.
"""

from typing import Tuple, Optional
import torch
import torch.nn as nn
try:
    from .scaled_dot_product import scaled_dot_product_attention
except (ImportError, ValueError):
    from nlp.attention.scaled_dot_product import scaled_dot_product_attention


class SelfAttention(nn.Module):
    """
    Single-head self-attention module.
    """

    def __init__(
        self,
        d_model: int,
        d_k: Optional[int] = None,
        dropout_p: float = 0.0
    ):
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")

        self.d_model = d_model
        self.d_k = d_k if d_k is not None else d_model

        # Linear projections for Query, Key, Value
        self.W_q = nn.Linear(d_model, self.d_k, bias=False)
        self.W_k = nn.Linear(d_model, self.d_k, bias=False)
        self.W_v = nn.Linear(d_model, self.d_k, bias=False)

        # Output projection
        self.W_o = nn.Linear(self.d_k, d_model, bias=False)
        self.dropout = nn.Dropout(p=dropout_p) if dropout_p > 0.0 else None

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters:
        -----------
        x: torch.Tensor
            Input token representations of shape (batch_size, seq_len, d_model).
        mask: Optional[torch.Tensor]
            Mask tensor broadcastable to (batch_size, seq_len, seq_len).

        Returns:
        --------
        Tuple[torch.Tensor, torch.Tensor]:
            - Context output of shape (batch_size, seq_len, d_model).
            - Attention weights of shape (batch_size, seq_len, seq_len).
        """
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input tensor (batch_size, seq_len, d_model), got shape {x.shape}")
        if x.size(-1) != self.d_model:
            raise ValueError(f"Input feature dimension ({x.size(-1)}) must match d_model ({self.d_model})")

        # 1. Project into Q, K, V
        Q = self.W_q(x)  # (batch_size, seq_len, d_k)
        K = self.W_k(x)  # (batch_size, seq_len, d_k)
        V = self.W_v(x)  # (batch_size, seq_len, d_k)

        # 2. Scaled Dot-Product Attention
        context, weights = scaled_dot_product_attention(
            query=Q,
            key=K,
            value=V,
            mask=mask,
            dropout=self.dropout
        )

        # 3. Output projection
        output = self.W_o(context)  # (batch_size, seq_len, d_model)

        return output, weights
