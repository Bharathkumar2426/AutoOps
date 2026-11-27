"""lstm_model.py - PyTorch LSTM Neural Network for Log Classification.

AutoOps AI – Sequence Learning & LSTM Implementation

This module defines LogClassifierLSTM:
1. nn.Embedding layer:
   - Maps integer token IDs to dense vectors of dimension embedding_dim.
   - padding_idx=0 ensures embedding weights for <PAD> remain zero and receive zero gradients.
2. nn.LSTM layer:
   - batch_first=True for standard (Batch, Seq, Features) tensor alignment.
   - Hidden dimension hidden_dim.
   - 1 recurrent layer to maintain minimal parameter overhead on small datasets.
3. Regularization:
   - Dropout layer (dropout_p) applied after the recurrent layer.
4. Fully Connected Output:
   - nn.Linear(hidden_dim, num_classes=3) mapping final hidden representation to class logits.
"""

import torch
import torch.nn as nn
from typing import Dict, Optional


class LogClassifierLSTM(nn.Module):
    """
    Compact LSTM Log Classifier designed for small-to-medium log corpora.
    
    Architecture:
    Input (Batch, Seq_Len)
      -> nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
      -> nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
      -> Dropout(p=dropout_p)
      -> nn.Linear(hidden_dim, num_classes)
      -> Logits (Batch, num_classes)
    """
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 32,
        hidden_dim: int = 24,
        num_classes: int = 3,
        dropout_p: float = 0.30,
        padding_idx: int = 0
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.dropout_p = dropout_p
        self.padding_idx = padding_idx

        # 1. Token Embedding Layer
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=padding_idx
        )

        # 2. LSTM Recurrent Layer
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=False
        )

        # 3. Regularization Dropout
        self.dropout = nn.Dropout(p=dropout_p)

        # 4. Final Classification Projection
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass.
        Args:
            x: torch.LongTensor of shape (batch_size, seq_len)
            lengths: optional 1D tensor of valid sequence lengths. If None,
                     automatically computed as non-zero token count per sequence.
        Returns:
            logits: torch.FloatTensor of shape (batch_size, num_classes)
        """
        batch_size = x.size(0)

        # 1. Embed tokens: (batch_size, seq_len) -> (batch_size, seq_len, embedding_dim)
        embedded = self.embedding(x)

        # 2. Recurrent forward pass:
        # out: (batch_size, seq_len, hidden_dim)
        # h_n: (1, batch_size, hidden_dim)
        out, (h_n, c_n) = self.lstm(embedded)

        # 3. Valid-Length Indexing:
        # Prevents trailing <PAD> steps from overwriting the meaningful last token representation.
        if lengths is None:
            # Count non-pad tokens per row (clamp to min 1 for all-pad edge cases)
            lengths = (x != self.padding_idx).sum(dim=1).clamp(min=1)

        # Extract the hidden state at each sample's true last token: out[i, lengths[i] - 1]
        batch_indices = torch.arange(batch_size, device=x.device)
        last_hidden = out[batch_indices, lengths - 1]  # shape: (batch_size, hidden_dim)

        # 4. Apply Dropout
        dropped = self.dropout(last_hidden)

        # 5. Class logits projection
        logits = self.fc(dropped)
        return logits

    def count_parameters(self) -> Dict[str, int]:
        """Calculates total and trainable parameters."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}


if __name__ == "__main__":
    print("=" * 75)
    print("AUTOOPS AI – LSTM LOG CLASSIFIER ARCHITECTURE VERIFICATION")
    print("=" * 75)

    vocab_size = 164
    model = LogClassifierLSTM(
        vocab_size=vocab_size,
        embedding_dim=32,
        hidden_dim=24,
        num_classes=3,
        dropout_p=0.30
    )

    params = model.count_parameters()
    print(f"Vocab Size            : {vocab_size}")
    print(f"Embedding Dimension   : {model.embedding_dim}")
    print(f"LSTM Hidden Dimension : {model.hidden_dim}")
    print(f"Output Classes        : {model.num_classes} (INFO, WARNING, ERROR)")
    print(f"Total Parameters      : {params['total']:,}")
    print(f"Trainable Parameters  : {params['trainable']:,}")

    # Dummy batch of 2 sequences of length 12
    dummy_input = torch.randint(0, vocab_size, (2, 12), dtype=torch.long)
    dummy_logits = model(dummy_input)

    print(f"\nDummy Input Shape  : {dummy_input.shape}")
    print(f"Output Logits Shape: {dummy_logits.shape} (Expected: [2, 3])")
    print(f"Sample Logits      :\n{dummy_logits.detach().numpy()}")

    print("\n" + "=" * 75)
    print("MODEL MODULE COMPLETE: Forward pass validated.")
    print("=" * 75)
