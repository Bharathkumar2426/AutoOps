"""sequence_classifier.py - Unified PyTorch Recurrent Sequence Classifier (RNN, LSTM, GRU).

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.4)

Provides a unified recurrent sequence classification module supporting:
1. Interchangeable recurrent backbones: Vanilla RNN (nn.RNN), LSTM (nn.LSTM), or GRU (nn.GRU).
2. Proper variable-length sequence handling using PyTorch packed sequences (pack_padded_sequence),
   preventing padded zero tokens from polluting final sequence representations.
3. Strict tensor validation guarding against zero-length sequences, mismatched batch sizes,
   or invalid out-of-range indices.
4. Parameter counting and modular classification heads.
"""

from typing import List, Dict, Optional, Tuple, Any, Union
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class RecurrentLogClassifier(nn.Module):
    """
    Unified PyTorch sequence classifier for operational log categorization.
    Supports Vanilla RNN, LSTM, and GRU backbones.
    """

    SUPPORTED_CELLS = {"rnn", "lstm", "gru"}

    def __init__(
        self,
        cell_type: str,
        vocab_size: int,
        embedding_dim: int,
        hidden_dim: int,
        num_classes: int,
        num_layers: int = 1,
        dropout_p: float = 0.0,
        bidirectional: bool = False,
        padding_idx: int = 0
    ):
        super().__init__()
        cell = cell_type.lower().strip()
        if cell not in self.SUPPORTED_CELLS:
            raise ValueError(
                f"Unsupported cell_type '{cell_type}'. "
                f"Supported architectures: {list(self.SUPPORTED_CELLS)}"
            )
        if vocab_size <= 0 or embedding_dim <= 0 or hidden_dim <= 0 or num_classes <= 0:
            raise ValueError("vocab_size, embedding_dim, hidden_dim, and num_classes must be positive integers.")

        self.cell_type = cell
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        # 1. Embedding layer
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=padding_idx
        )

        # 2. Dropout
        self.dropout = nn.Dropout(p=dropout_p) if dropout_p > 0.0 else nn.Identity()

        # 3. Recurrent backbone
        recurrent_dropout = dropout_p if num_layers > 1 else 0.0
        if self.cell_type == "rnn":
            self.recurrent = nn.RNN(
                input_size=embedding_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=recurrent_dropout,
                bidirectional=bidirectional
            )
        elif self.cell_type == "lstm":
            self.recurrent = nn.LSTM(
                input_size=embedding_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=recurrent_dropout,
                bidirectional=bidirectional
            )
        elif self.cell_type == "gru":
            self.recurrent = nn.GRU(
                input_size=embedding_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=recurrent_dropout,
                bidirectional=bidirectional
            )

        # 4. Classification head
        classifier_input_dim = hidden_dim * self.num_directions
        self.classifier = nn.Linear(classifier_input_dim, num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        lengths: Union[List[int], torch.Tensor]
    ) -> torch.Tensor:
        """
        Forward pass with packed sequence handling.

        Parameters:
        -----------
        input_ids: torch.Tensor
            2D LongTensor of shape (batch_size, max_seq_len).
        lengths: Union[List[int], torch.Tensor]
            Sequence lengths for each sample in the batch.

        Returns:
        --------
        torch.Tensor: Classification logits of shape (batch_size, num_classes).
        """
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be 2D (batch_size, max_seq_len), got shape {input_ids.shape}")

        batch_size, max_seq_len = input_ids.shape

        # Validate lengths
        if isinstance(lengths, torch.Tensor):
            lengths_cpu = lengths.detach().cpu()
            lengths_list = lengths_cpu.tolist()
        else:
            lengths_list = list(lengths)
            lengths_cpu = torch.tensor(lengths_list, dtype=torch.long)

        if len(lengths_list) != batch_size:
            raise ValueError(f"Length count ({len(lengths_list)}) does not match batch_size ({batch_size})")

        for idx, l in enumerate(lengths_list):
            if l <= 0:
                raise ValueError(
                    f"Sample at index {idx} has non-positive sequence length {l}. "
                    "Empty sequences must be handled or filtered before model execution."
                )
            if l > max_seq_len:
                raise ValueError(
                    f"Sample at index {idx} has length {l} exceeding tensor width {max_seq_len}"
                )

        # 1. Embedding lookup -> (batch_size, max_seq_len, embedding_dim)
        embedded = self.embedding(input_ids)
        embedded = self.dropout(embedded)

        # 2. Pack padded sequence to bypass pad tokens during recurrence
        # enforce_sorted=False handles batches where sequences are not sorted by length
        packed_input = pack_padded_sequence(
            embedded,
            lengths_cpu,
            batch_first=True,
            enforce_sorted=False
        )

        # 3. Recurrent forward pass
        if self.cell_type == "lstm":
            packed_out, (h_n, c_n) = self.recurrent(packed_input)
        else:
            packed_out, h_n = self.recurrent(packed_input)

        # 4. Extract final state from h_n
        # h_n shape: (num_layers * num_directions, batch_size, hidden_dim)
        if self.bidirectional:
            # Concatenate forward and backward hidden states from the top recurrent layer
            # Forward is at index -2, Backward is at index -1
            h_forward = h_n[-2, :, :]
            h_backward = h_n[-1, :, :]
            final_h = torch.cat([h_forward, h_backward], dim=1)  # (batch_size, hidden_dim * 2)
        else:
            final_h = h_n[-1, :, :]  # (batch_size, hidden_dim)

        final_h = self.dropout(final_h)

        # 5. Classification projection
        logits = self.classifier(final_h)  # (batch_size, num_classes)
        return logits


def count_parameters(model: nn.Module) -> int:
    """Calculates total trainable parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
