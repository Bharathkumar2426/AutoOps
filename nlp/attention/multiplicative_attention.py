"""multiplicative_attention.py - Multiplicative (Luong) Attention in PyTorch.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.5)

Implements Luong Multiplicative Attention with three configurable scoring functions:
1. "dot":     score(s, h) = s^T * h               [requires query_dim == key_dim]
2. "general": score(s, h) = s^T * W_a * h         [bilinear weight matrix]
3. "concat":  score(s, h) = v_a^T * tanh(W_a * [s; h])
"""

from typing import Tuple, Optional
import torch
import torch.nn as nn


class MultiplicativeAttention(nn.Module):
    """
    Multiplicative (Luong) Attention supporting 'dot', 'general', and 'concat' alignment functions.
    """

    SUPPORTED_METHODS = {"dot", "general", "concat"}

    def __init__(
        self,
        query_dim: int,
        key_dim: int,
        method: str = "general",
        dropout_p: float = 0.0
    ):
        super().__init__()
        m = method.lower().strip()
        if m not in self.SUPPORTED_METHODS:
            raise ValueError(f"Unknown method '{method}'. Supported methods: {list(self.SUPPORTED_METHODS)}")

        self.method = m
        self.query_dim = query_dim
        self.key_dim = key_dim

        if self.method == "dot":
            if query_dim != key_dim:
                raise ValueError(
                    f"Method 'dot' requires query_dim ({query_dim}) == key_dim ({key_dim}). "
                    "Use 'general' or 'concat' for differing dimensions."
                )
        elif self.method == "general":
            # Bilinear matrix: query @ W_a @ key^T
            # Maps key_dim -> query_dim, so: query @ (W_a(key))^T
            self.W_a = nn.Linear(key_dim, query_dim, bias=False)
        elif self.method == "concat":
            self.W_a = nn.Linear(query_dim + key_dim, query_dim, bias=False)
            self.v_a = nn.Linear(query_dim, 1, bias=False)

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
            Padding mask of shape (batch_size, seq_len_k) or (batch_size, seq_len_q, seq_len_k).

        Returns:
        --------
        Tuple[torch.Tensor, torch.Tensor]: (context, attention_weights)
        """
        if value is None:
            value = key

        query_is_2d = (query.ndim == 2)
        if query_is_2d:
            query = query.unsqueeze(1)  # (batch_size, 1, D_q)

        batch_size, q_len, _ = query.shape
        _, k_len, _ = key.shape

        # Compute raw alignment scores
        if self.method == "dot":
            # (batch_size, q_len, D) @ (batch_size, D, k_len) -> (batch_size, q_len, k_len)
            scores = torch.matmul(query, key.transpose(1, 2))
        elif self.method == "general":
            # key projected: (batch_size, k_len, D_q)
            proj_key = self.W_a(key)
            scores = torch.matmul(query, proj_key.transpose(1, 2))
        elif self.method == "concat":
            # Expand and concatenate query and key
            q_expanded = query.unsqueeze(2).expand(batch_size, q_len, k_len, self.query_dim)
            k_expanded = key.unsqueeze(1).expand(batch_size, q_len, k_len, self.key_dim)
            combined = torch.cat([q_expanded, k_expanded], dim=-1)
            scores = self.v_a(torch.tanh(self.W_a(combined))).squeeze(-1)

        # Apply masking
        if mask is not None:
            if mask.ndim == 2:
                mask_expanded = mask.unsqueeze(1)
            else:
                mask_expanded = mask

            if mask_expanded.dtype == torch.bool:
                scores = scores.masked_fill(~mask_expanded, -1e9)
            else:
                scores = scores.masked_fill(mask_expanded == 0, -1e9)

        # Softmax over key sequence dimension
        attention_weights = torch.softmax(scores, dim=-1)
        if torch.isnan(attention_weights).any():
            attention_weights = torch.nan_to_num(attention_weights, nan=0.0)

        if self.dropout is not None:
            attention_weights = self.dropout(attention_weights)

        # Compute context
        context = torch.matmul(attention_weights, value)

        if query_is_2d:
            context = context.squeeze(1)
            attention_weights = attention_weights.squeeze(1)

        return context, attention_weights
