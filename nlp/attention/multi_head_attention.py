"""multi_head_attention.py - Multi-Head Attention in PyTorch.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.5)

Implements Multi-Head Attention (MHA):
    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) * W_O
    where head_i = Attention(Q * W_i^Q, K * W_i^K, V * W_i^V)

Key Advantages:
1. Subspace Diversity:
   Instead of performing a single attention function with d_model-dimensional queries,
   keys, and values, MHA linearly projects Q, K, V into h different subspaces of
   dimension d_k = d_model / h.
2. Multi-Perspective Modeling:
   Allows the model to jointly attend to information from different representation
   subspaces at different positions (e.g. one head attends to error status, another to IP/port,
   another to timestamps).
"""

from typing import Tuple, Optional
import torch
import torch.nn as nn
try:
    from .scaled_dot_product import scaled_dot_product_attention
except (ImportError, ValueError):
    from nlp.attention.scaled_dot_product import scaled_dot_product_attention


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention (MHA) module.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout_p: float = 0.0
    ):
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {num_heads}")
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads}). "
                f"Remainder is {d_model % num_heads}."
            )

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Linear projections for Query, Key, and Value
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)

        # Final linear projection
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(p=dropout_p) if dropout_p > 0.0 else None

    def forward(
        self,
        query: torch.Tensor,
        key: Optional[torch.Tensor] = None,
        value: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters:
        -----------
        query: torch.Tensor
            Tensor of shape (batch_size, seq_len_q, d_model).
        key: Optional[torch.Tensor]
            Tensor of shape (batch_size, seq_len_k, d_model). If None, defaults to query (self-attention).
        value: Optional[torch.Tensor]
            Tensor of shape (batch_size, seq_len_k, d_model). If None, defaults to key.
        mask: Optional[torch.Tensor]
            Padding or causal mask broadcastable to (batch_size, num_heads, seq_len_q, seq_len_k).
            Accepts:
            - (batch_size, seq_len_k): 1 for valid, 0 for pad
            - (batch_size, seq_len_q, seq_len_k): 2D mask per sequence
            - (batch_size, 1, seq_len_q, seq_len_k): pre-broadcast 4D mask

        Returns:
        --------
        Tuple[torch.Tensor, torch.Tensor]:
            - Context output of shape (batch_size, seq_len_q, d_model).
            - Attention weights of shape (batch_size, num_heads, seq_len_q, seq_len_k).
        """
        if key is None:
            key = query
        if value is None:
            value = key
        if query.ndim != 3 or key.ndim != 3 or value.ndim != 3:
            raise ValueError("query, key, and value must be 3D tensors (batch_size, seq_len, d_model)")
        if query.size(-1) != self.d_model or key.size(-1) != self.d_model or value.size(-1) != self.d_model:
            raise ValueError(f"Feature dimensions must equal d_model ({self.d_model})")

        batch_size = query.size(0)
        q_len = query.size(1)
        k_len = key.size(1)
        v_len = value.size(1)

        # 1. Project Q, K, V: (batch_size, seq_len, d_model)
        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)

        # 2. Reshape into multi-head format: (batch_size, num_heads, seq_len, d_k)
        Q = Q.view(batch_size, q_len, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, k_len, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, v_len, self.num_heads, self.d_k).transpose(1, 2)

        # 3. Format mask for 4D broadcasting: (batch_size, 1, q_len, k_len)
        formatted_mask = mask
        if mask is not None:
            if mask.ndim == 2:
                if (mask.size(0) == q_len and mask.size(1) == k_len and mask.size(0) != batch_size) or \
                   (q_len > 1 and mask.size(0) == q_len and mask.size(1) == k_len and (mask[0, -1] == 0 or not mask[0, -1])):
                    # 2D attention/causal matrix without batch dim: (1, 1, q_len, k_len)
                    formatted_mask = mask.unsqueeze(0).unsqueeze(0)
                elif mask.size(0) == batch_size and mask.size(1) == k_len:
                    # Key padding mask: (batch_size, 1, 1, k_len)
                    formatted_mask = mask.unsqueeze(1).unsqueeze(2)
                else:
                    # Default broadcastable 2D attention matrix
                    formatted_mask = mask.unsqueeze(0).unsqueeze(0)
            elif mask.ndim == 3:
                # Shape: (batch_size, 1, q_len, k_len)
                formatted_mask = mask.unsqueeze(1)

        # 4. Scaled Dot-Product Attention across all heads in parallel
        # context: (batch_size, num_heads, q_len, d_k)
        # weights: (batch_size, num_heads, q_len, k_len)
        context, weights = scaled_dot_product_attention(
            query=Q,
            key=K,
            value=V,
            mask=formatted_mask,
            dropout=self.dropout
        )

        # 5. Concatenate heads back to d_model:
        # (batch_size, num_heads, q_len, d_k) -> transpose -> (batch_size, q_len, num_heads, d_k)
        # -> contiguous view -> (batch_size, q_len, d_model)
        context = context.transpose(1, 2).contiguous().view(batch_size, q_len, self.d_model)

        # 6. Final linear projection W_O
        output = self.W_o(context)  # (batch_size, q_len, d_model)

        return output, weights
