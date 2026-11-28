"""encoder.py - Transformer Encoder Layer and Stack in PyTorch.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.6)

Implements the standard Transformer Encoder architecture:
1. Multi-Head Self-Attention.
2. Residual connection and Layer Normalization.
3. Position-wise Feed-Forward Network.
4. Second Residual connection and Layer Normalization.
5. Multi-layer Transformer Encoder stacking.

Reuses the verified MultiHeadAttention implementation from Subphase 5.5 (nlp.attention.multi_head_attention).
"""

from typing import Tuple, List, Optional
import torch
import torch.nn as nn

try:
    from nlp.attention.multi_head_attention import MultiHeadAttention
except (ImportError, ValueError):
    from ..attention.multi_head_attention import MultiHeadAttention

from .feed_forward import PositionwiseFeedForward


class TransformerEncoderLayer(nn.Module):
    """
    A single Transformer Encoder layer.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout_p: float = 0.1,
        activation: str = "relu"
    ):
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {num_heads}")
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads})."
            )

        self.d_model = d_model
        self.num_heads = num_heads

        # 1. Multi-Head Self-Attention
        self.self_attn = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout_p=dropout_p
        )
        self.dropout1 = nn.Dropout(p=dropout_p) if dropout_p > 0.0 else None
        self.norm1 = nn.LayerNorm(d_model)

        # 2. Position-wise Feed-Forward Network
        self.feed_forward = PositionwiseFeedForward(
            d_model=d_model,
            d_ff=d_ff,
            activation=activation,
            dropout_p=dropout_p
        )
        self.dropout2 = nn.Dropout(p=dropout_p) if dropout_p > 0.0 else None
        self.norm2 = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of a single encoder layer.

        Parameters:
        -----------
        x: torch.Tensor
            Input embeddings of shape (batch_size, seq_len, d_model).
        mask: Optional[torch.Tensor]
            Source padding mask broadcastable to (batch_size, 1, 1, seq_len) or (batch_size, seq_len).

        Returns:
        --------
        Tuple[torch.Tensor, torch.Tensor]:
            - Encoded representations: (batch_size, seq_len, d_model).
            - Self-attention weights: (batch_size, num_heads, seq_len, seq_len).
        """
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input (batch_size, seq_len, d_model), got {x.ndim}D tensor")
        if x.size(-1) != self.d_model:
            raise ValueError(
                f"Input dimension ({x.size(-1)}) must match d_model ({self.d_model})"
            )

        # 1. Multi-Head Self-Attention + Residual + LayerNorm
        attn_out, attn_weights = self.self_attn(query=x, key=x, value=x, mask=mask)
        if self.dropout1 is not None:
            attn_out = self.dropout1(attn_out)
        x = self.norm1(x + attn_out)

        # 2. Position-wise Feed-Forward + Residual + LayerNorm
        ffn_out = self.feed_forward(x)
        if self.dropout2 is not None:
            ffn_out = self.dropout2(ffn_out)
        x = self.norm2(x + ffn_out)

        return x, attn_weights


class TransformerEncoder(nn.Module):
    """
    Stack of N identical Transformer Encoder layers.
    """

    def __init__(
        self,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout_p: float = 0.1,
        activation: str = "relu"
    ):
        super().__init__()
        if num_layers <= 0:
            raise ValueError(f"num_layers must be a positive integer, got {num_layers}")

        self.num_layers = num_layers
        self.d_model = d_model

        self.layers = nn.ModuleList([
            TransformerEncoderLayer(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                dropout_p=dropout_p,
                activation=activation
            )
            for _ in range(num_layers)
        ])

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Passes input through all stacked encoder layers sequentially.

        Parameters:
        -----------
        x: torch.Tensor
            Tensor of shape (batch_size, seq_len, d_model).
        mask: Optional[torch.Tensor]
            Source padding mask.

        Returns:
        --------
        Tuple[torch.Tensor, List[torch.Tensor]]:
            - Encoded output tensor: (batch_size, seq_len, d_model).
            - List of attention weight tensors from each layer.
        """
        all_weights: List[torch.Tensor] = []
        out = x

        for layer in self.layers:
            out, weights = layer(out, mask=mask)
            all_weights.append(weights)

        return out, all_weights
