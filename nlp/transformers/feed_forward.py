"""feed_forward.py - Position-wise Feed-Forward Network for Transformers.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.6)

Implements the standard Transformer Position-wise Feed-Forward Network:
    FFN(x) = activation(x * W_1 + b_1) * W_2 + b_2

Key Requirements:
1. Two linear transformations with non-linear activation in between.
2. Supports configurable activation functions ("relu" or "gelu").
3. Configurable input dimension d_model and inner hidden dimension d_ff.
4. Preserves input dimension at the output: (batch_size, seq_len, d_model).
5. Configurable dropout between the layers for regularization.
"""

from typing import Union
import torch
import torch.nn as nn


class PositionwiseFeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network (FFN) block.
    """

    SUPPORTED_ACTIVATIONS = {"relu", "gelu"}

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        activation: str = "relu",
        dropout_p: float = 0.0
    ):
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be a positive integer, got {d_model}")
        if d_ff <= 0:
            raise ValueError(f"d_ff must be a positive integer, got {d_ff}")
        if not (0.0 <= dropout_p < 1.0):
            raise ValueError(f"dropout_p must be in [0.0, 1.0), got {dropout_p}")

        act_name = activation.lower().strip()
        if act_name not in self.SUPPORTED_ACTIVATIONS:
            raise ValueError(
                f"Unsupported activation '{activation}'. Choose from: {sorted(list(self.SUPPORTED_ACTIVATIONS))}"
            )

        self.d_model = d_model
        self.d_ff = d_ff
        self.activation_name = act_name

        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)

        if act_name == "relu":
            self.activation = nn.ReLU()
        elif act_name == "gelu":
            self.activation = nn.GELU()

        self.dropout = nn.Dropout(p=dropout_p) if dropout_p > 0.0 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of position-wise feed-forward block.

        Parameters:
        -----------
        x: torch.Tensor
            Input tensor of shape (batch_size, seq_len, d_model).

        Returns:
        --------
        torch.Tensor: Output tensor of shape (batch_size, seq_len, d_model).
        """
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input (batch_size, seq_len, d_model), got {x.ndim}D tensor")
        if x.size(-1) != self.d_model:
            raise ValueError(
                f"Feature dimension ({x.size(-1)}) does not match configured d_model ({self.d_model})"
            )

        # 1. First linear projection: (B, T, d_model) -> (B, T, d_ff)
        h = self.linear1(x)
        # 2. Non-linear activation
        h = self.activation(h)
        # 3. Intermediate dropout
        if self.dropout is not None:
            h = self.dropout(h)
        # 4. Second linear projection: (B, T, d_ff) -> (B, T, d_model)
        out = self.linear2(h)

        return out
