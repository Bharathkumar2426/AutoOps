"""positional_encoding.py - Sinusoidal Positional Encoding in PyTorch.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.6)

Implements standard sinusoidal positional encoding as introduced in "Attention Is All You Need":
    PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))

Key Features:
1. Deterministic trigonometric representation of token positions.
2. Handles both even and odd model dimensions cleanly.
3. Precomputed non-trainable buffer registered via register_buffer to avoid recomputation.
4. Broadcastable across batch-first tensors: (1, max_len, d_model) -> (batch_size, seq_len, d_model).
5. Comprehensive input dimension and sequence length validation.
"""

from typing import Optional
import math
import torch
import torch.nn as nn


def sinusoidal_positional_encoding(max_len: int, d_model: int) -> torch.Tensor:
    """
    Computes a deterministic sinusoidal positional encoding matrix.

    Parameters:
    -----------
    max_len: int
        Maximum sequence length supported.
    d_model: int
        Dimensionality of the model embedding space.

    Returns:
    --------
    torch.Tensor: Matrix of shape (max_len, d_model) with dtype torch.float32.
    """
    if max_len <= 0:
        raise ValueError(f"max_len must be a positive integer, got {max_len}")
    if d_model <= 0:
        raise ValueError(f"d_model must be a positive integer, got {d_model}")

    pe = torch.zeros(max_len, d_model, dtype=torch.float32)
    position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)  # (max_len, 1)

    # Division term for 2i: 10000^(2i / d_model) = exp(2i * -log(10000) / d_model)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
    )

    # Apply sin to even indices (2i) and cos to odd indices (2i+1)
    # Correctly handles even and odd d_model
    num_even = (d_model + 1) // 2
    num_odd = d_model // 2

    pe[:, 0::2] = torch.sin(position * div_term[:num_even])
    pe[:, 1::2] = torch.cos(position * div_term[:num_odd])

    return pe


class PositionalEncoding(nn.Module):
    """
    Sinusoidal Positional Encoding module for PyTorch Transformer architectures.
    """

    def __init__(
        self,
        d_model: int,
        max_len: int = 512,
        dropout_p: float = 0.0
    ):
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if max_len <= 0:
            raise ValueError(f"max_len must be positive, got {max_len}")
        if not (0.0 <= dropout_p < 1.0):
            raise ValueError(f"dropout_p must be in [0.0, 1.0), got {dropout_p}")

        self.d_model = d_model
        self.max_len = max_len

        # Precompute (max_len, d_model) and register as persistent buffer
        pe = sinusoidal_positional_encoding(max_len, d_model)
        # Register buffer of shape (1, max_len, d_model) for batch-first broadcasting
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

        self.dropout = nn.Dropout(p=dropout_p) if dropout_p > 0.0 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Adds positional encodings to token embeddings.

        Parameters:
        -----------
        x: torch.Tensor
            Batch-first token embeddings of shape (batch_size, seq_len, d_model).

        Returns:
        --------
        torch.Tensor: Shape (batch_size, seq_len, d_model) with positional encoding added.
        """
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input (batch_size, seq_len, d_model), got {x.ndim}D tensor")

        batch_size, seq_len, d_in = x.shape
        if d_in != self.d_model:
            raise ValueError(f"Input feature dimension ({d_in}) must match d_model ({self.d_model})")
        if seq_len > self.max_len:
            raise ValueError(
                f"Sequence length ({seq_len}) exceeds configured max_len ({self.max_len})"
            )

        # Add precomputed positional slice: (1, seq_len, d_model) broadcast over batch_size
        out = x + self.pe[:, :seq_len]

        if self.dropout is not None:
            out = self.dropout(out)

        return out
