"""decoder.py - Transformer Decoder Layer and Stack in PyTorch.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.6)

Implements the standard Transformer Decoder architecture:
1. Masked Multi-Head Self-Attention (with causal and target-padding masking).
2. Multi-Head Cross-Attention (queries from decoder, keys/values from encoder memory).
3. Position-wise Feed-Forward Network.
4. Residual connections, Layer Normalization, and Dropout after each sub-layer.
5. Multi-layer Transformer Decoder stacking.
"""

from typing import Tuple, List, Optional
import torch
import torch.nn as nn

try:
    from nlp.attention.multi_head_attention import MultiHeadAttention
except (ImportError, ValueError):
    from ..attention.multi_head_attention import MultiHeadAttention

from .feed_forward import PositionwiseFeedForward


def generate_causal_mask(seq_len: int, device: Optional[torch.device] = None) -> torch.Tensor:
    """
    Generates a lower-triangular causal attention mask.
    Positions where j <= i are 1 (or True), preventing tokens from attending to future tokens.

    Parameters:
    -----------
    seq_len: int
        Length of the target sequence.
    device: Optional[torch.device]
        Target torch device.

    Returns:
    --------
    torch.Tensor: Boolean tensor of shape (seq_len, seq_len).
    """
    if seq_len <= 0:
        raise ValueError(f"seq_len must be a positive integer, got {seq_len}")

    # tril creates a matrix with 1s on and below the diagonal, 0s above
    mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))
    return mask


class TransformerDecoderLayer(nn.Module):
    """
    A single Transformer Decoder layer.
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

        # 1. Masked Multi-Head Self-Attention
        self.self_attn = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout_p=dropout_p
        )
        self.dropout1 = nn.Dropout(p=dropout_p) if dropout_p > 0.0 else None
        self.norm1 = nn.LayerNorm(d_model)

        # 2. Multi-Head Cross-Attention (Encoder-Decoder)
        self.cross_attn = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout_p=dropout_p
        )
        self.dropout2 = nn.Dropout(p=dropout_p) if dropout_p > 0.0 else None
        self.norm2 = nn.LayerNorm(d_model)

        # 3. Position-wise Feed-Forward Network
        self.feed_forward = PositionwiseFeedForward(
            d_model=d_model,
            d_ff=d_ff,
            activation=activation,
            dropout_p=dropout_p
        )
        self.dropout3 = nn.Dropout(p=dropout_p) if dropout_p > 0.0 else None
        self.norm3 = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass of a single decoder layer.

        Parameters:
        -----------
        x: torch.Tensor
            Target representations: (batch_size, tgt_len, d_model).
        memory: torch.Tensor
            Encoder output representations: (batch_size, src_len, d_model).
        tgt_mask: Optional[torch.Tensor]
            Target causal and/or padding mask: (batch_size, tgt_len, tgt_len) or (tgt_len, tgt_len).
        memory_mask: Optional[torch.Tensor]
            Source/memory padding mask: (batch_size, 1, 1, src_len) or (batch_size, src_len).

        Returns:
        --------
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            - Decoded output: (batch_size, tgt_len, d_model).
            - Self-attention weights: (batch_size, num_heads, tgt_len, tgt_len).
            - Cross-attention weights: (batch_size, num_heads, tgt_len, src_len).
        """
        if x.ndim != 3:
            raise ValueError(f"Expected 3D target input (batch_size, tgt_len, d_model), got {x.ndim}D tensor")
        if memory.ndim != 3:
            raise ValueError(f"Expected 3D memory tensor (batch_size, src_len, d_model), got {memory.ndim}D tensor")
        if x.size(-1) != self.d_model:
            raise ValueError(f"Target dimension ({x.size(-1)}) must match d_model ({self.d_model})")
        if memory.size(-1) != self.d_model:
            raise ValueError(f"Memory dimension ({memory.size(-1)}) must match d_model ({self.d_model})")

        # 1. Masked Self-Attention + Residual + LayerNorm
        self_out, self_weights = self.self_attn(
            query=x,
            key=x,
            value=x,
            mask=tgt_mask
        )
        if self.dropout1 is not None:
            self_out = self.dropout1(self_out)
        x = self.norm1(x + self_out)

        # 2. Cross-Attention over Encoder Memory + Residual + LayerNorm
        cross_out, cross_weights = self.cross_attn(
            query=x,
            key=memory,
            value=memory,
            mask=memory_mask
        )
        if self.dropout2 is not None:
            cross_out = self.dropout2(cross_out)
        x = self.norm2(x + cross_out)

        # 3. Position-wise Feed-Forward + Residual + LayerNorm
        ffn_out = self.feed_forward(x)
        if self.dropout3 is not None:
            ffn_out = self.dropout3(ffn_out)
        x = self.norm3(x + ffn_out)

        return x, self_weights, cross_weights


class TransformerDecoder(nn.Module):
    """
    Stack of N identical Transformer Decoder layers.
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
            TransformerDecoderLayer(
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
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        """
        Passes target input through all stacked decoder layers.

        Parameters:
        -----------
        x: torch.Tensor
            Target embeddings: (batch_size, tgt_len, d_model).
        memory: torch.Tensor
            Encoder representations: (batch_size, src_len, d_model).
        tgt_mask: Optional[torch.Tensor]
            Causal / target padding mask.
        memory_mask: Optional[torch.Tensor]
            Source padding mask.

        Returns:
        --------
        Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
            - Decoded output: (batch_size, tgt_len, d_model).
            - List of self-attention weights from each layer.
            - List of cross-attention weights from each layer.
        """
        all_self_weights: List[torch.Tensor] = []
        all_cross_weights: List[torch.Tensor] = []
        out = x

        for layer in self.layers:
            out, self_w, cross_w = layer(
                out,
                memory=memory,
                tgt_mask=tgt_mask,
                memory_mask=memory_mask
            )
            all_self_weights.append(self_w)
            all_cross_weights.append(cross_w)

        return out, all_self_weights, all_cross_weights
