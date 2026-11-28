"""additive_attention.py - Additive (Bahdanau) Attention in PyTorch.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.5)

Implements Bahdanau Additive Attention:
    score(s_i, h_j) = v_a^T * tanh(W_q * s_i + W_k * h_j + b_a)

Key Characteristics:
1. Allows query dimension (D_q) and key dimension (D_k) to differ by projecting
   both into a common hidden alignment dimension (D_a).
2. Uses a non-linear activation (tanh) followed by a learned parameter vector v_a.
3. Computes attention weights over keys/values for single-step or multi-step queries.
"""

from typing import Tuple, Optional
import torch
import torch.nn as nn


class AdditiveAttention(nn.Module):
    """
    Additive (Bahdanau) Attention module.
    """

    def __init__(
        self,
        query_dim: int,
        key_dim: int,
        hidden_dim: int,
        dropout_p: float = 0.0
    ):
        super().__init__()
        if query_dim <= 0 or key_dim <= 0 or hidden_dim <= 0:
            raise ValueError("query_dim, key_dim, and hidden_dim must be positive integers.")

        self.query_dim = query_dim
        self.key_dim = key_dim
        self.hidden_dim = hidden_dim

        # Linear projections into shared alignment space
        self.W_q = nn.Linear(query_dim, hidden_dim, bias=False)
        self.W_k = nn.Linear(key_dim, hidden_dim, bias=False)
        # Score vector mapping hidden_dim -> 1
        self.v_a = nn.Linear(hidden_dim, 1, bias=True)

        self.dropout = nn.Dropout(p=dropout_p) if dropout_p > 0.0 else None

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters:
        -----------
        query: torch.Tensor
            Query tensor of shape (batch_size, D_q) or (batch_size, seq_len_q, D_q).
        key: torch.Tensor
            Key tensor of shape (batch_size, seq_len_k, D_k).
        value: Optional[torch.Tensor]
            Value tensor of shape (batch_size, seq_len_k, D_v). Defaults to key if None.
        mask: Optional[torch.Tensor]
            Binary/Boolean mask of shape (batch_size, seq_len_k) or (batch_size, seq_len_q, seq_len_k).

        Returns:
        --------
        Tuple[torch.Tensor, torch.Tensor]:
            - Context output tensor: (batch_size, D_v) or (batch_size, seq_len_q, D_v).
            - Attention weights: (batch_size, seq_len_k) or (batch_size, seq_len_q, seq_len_k).
        """
        if value is None:
            value = key

        query_is_2d = (query.ndim == 2)
        if query_is_2d:
            # Expand to (batch_size, 1, D_q)
            query = query.unsqueeze(1)

        # 1. Project query: (batch_size, seq_len_q, hidden_dim) -> unsqueeze for broadcasting: (batch_size, seq_len_q, 1, hidden_dim)
        proj_q = self.W_q(query).unsqueeze(2)
        # 2. Project keys: (batch_size, seq_len_k, hidden_dim) -> unsqueeze: (batch_size, 1, seq_len_k, hidden_dim)
        proj_k = self.W_k(key).unsqueeze(1)

        # 3. Additive score: tanh(W_q * q + W_k * k) -> (batch_size, seq_len_q, seq_len_k, hidden_dim)
        features = torch.tanh(proj_q + proj_k)
        # 4. Energy score: (batch_size, seq_len_q, seq_len_k)
        scores = self.v_a(features).squeeze(-1)

        # 5. Masking
        if mask is not None:
            if mask.ndim == 2:
                # Shape: (batch_size, 1, seq_len_k)
                mask_expanded = mask.unsqueeze(1)
            else:
                mask_expanded = mask

            if mask_expanded.dtype == torch.bool:
                scores = scores.masked_fill(~mask_expanded, -1e9)
            else:
                scores = scores.masked_fill(mask_expanded == 0, -1e9)

        # 6. Softmax over key sequence dimension
        attention_weights = torch.softmax(scores, dim=-1)
        if torch.isnan(attention_weights).any():
            attention_weights = torch.nan_to_num(attention_weights, nan=0.0)

        if self.dropout is not None:
            attention_weights = self.dropout(attention_weights)

        # 7. Context = weighted sum of values: (batch_size, seq_len_q, D_v)
        context = torch.matmul(attention_weights, value)

        if query_is_2d:
            context = context.squeeze(1)
            attention_weights = attention_weights.squeeze(1)

        return context, attention_weights
