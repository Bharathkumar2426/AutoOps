"""model.py - PyTorch Neural Network Architecture for Log Classification.

AutoOps AI – Deep Learning: Log Classification

This script defines:
1. LogClassifierMLP: Multi-Layer Perceptron architecture subclassing nn.Module.
2. Structure:
   - Input Layer  : D features (matching training vocabulary, e.g. 194)
   - Hidden Layer 1: 16 neurons with ReLU + Dropout(p=0.30)
   - Hidden Layer 2: 8 neurons with ReLU
   - Output Layer  : 3 raw logits corresponding to [INFO (0), WARNING (1), ERROR (2)]
3. Output representation: Raw logits (unnormalized) for direct use with nn.CrossEntropyLoss.
4. Parameter inspection and architectural summary.
"""

import torch
import torch.nn as nn


class LogClassifierMLP(nn.Module):
    """
    Compact Multi-Layer Perceptron for log severity classification.
    Designed with Dropout and small layer dimensions to combat overfitting
    on small-scale log datasets.
    """
    def __init__(self, input_dim: int, num_classes: int = 3, dropout_p: float = 0.30):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.dropout_p = dropout_p

        # Standardized sub-module attribute name: self.net
        self.net = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Computes forward pass mapping feature tensors to raw class logits.
        Args:
            x: FloatTensor of shape (batch_size, input_dim)
        Returns:
            FloatTensor of raw unnormalized logits of shape (batch_size, num_classes)
        """
        return self.net(x)

    def count_parameters(self) -> dict:
        """Returns total and trainable parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}


if __name__ == "__main__":
    print("=" * 75)
    print("AUTOOPS AI – PYTORCH LOG CLASSIFIER MODEL SPECIFICATION")
    print("=" * 75)

    # Instantiate model with 194 vocabulary features (matching Phase 3 vocabulary)
    VOCAB_DIM = 194
    model = LogClassifierMLP(input_dim=VOCAB_DIM, num_classes=3, dropout_p=0.30)

    print("\nModel Architecture:\n", model)

    param_info = model.count_parameters()
    print(f"\nInput Vocabulary Dimensions: {VOCAB_DIM}")
    print(f"Output Classes              : 3 [INFO, WARNING, ERROR]")
    print(f"Total Parameters            : {param_info['total']}")
    print(f"Trainable Parameters        : {param_info['trainable']}")

    # Verification forward pass
    dummy_input = torch.randn(2, VOCAB_DIM)
    model.eval()
    with torch.no_grad():
        dummy_logits = model(dummy_input)
        dummy_probs = torch.softmax(dummy_logits, dim=-1)

    print(f"\nVerification Dummy Input Shape : {dummy_input.shape}")
    print(f"Verification Output Logits Shape: {dummy_logits.shape} (Raw logits for CrossEntropyLoss)")
    print(f"Softmax Probabilities:\n{dummy_probs.round(decimals=3)}")

    print("\n" + "=" * 75)
    print("MODEL MODULE COMPLETE: Architecture defined and verified.")
    print("=" * 75)
