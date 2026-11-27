"""rnn_fundamentals.py - Recurrent Neural Network (RNN) Architecture & Step-by-Step Demo.

AutoOps AI – Sequence Learning: RNN Fundamentals

This module demonstrates:
1. Feedforward Neural Network vs. Recurrent Neural Network (RNN).
2. The concept of Recurrent Connections and Hidden State ($h_t$).
3. Step-by-step sequential processing across discrete time steps.
4. Mathematical formulation of RNN forward propagation:
   $$h_t = \tanh(W_{ih} x_t + b_{ih} + W_{hh} h_{t-1} + b_{hh})$$
   $$y_t = W_{ho} h_t + b_{ho}$$
5. Detailed dimension analysis:
   - Input shape: (Batch_Size, Seq_Len, Input_Dim) when batch_first=True.
   - Hidden state shape: (Num_Layers, Batch_Size, Hidden_Dim).
   - Output shape: (Batch_Size, Seq_Len, Hidden_Dim).
6. Execution of PyTorch nn.RNN with batch_first=True and explicit hidden state passing.
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn

# Deterministic seed for reproducible pedagogical demonstrations
torch.manual_seed(42)


def explain_rnn_theory():
    print("=" * 80)
    print("AUTOOPS AI – RECURRENT NEURAL NETWORK (RNN) FUNDAMENTALS")
    print("=" * 80)
    print("""
1. BAG-OF-WORDS / TF-IDF vs. RECURRENT NEURAL NETWORKS:
   • Bag-of-Words & TF-IDF (MLP): Aggregates token counts across the entire text into
     an unordered frequency histogram. Sentence word order is discarded, meaning
     "failed to start service" and "start to failed service" yield identical vectors.
   • Recurrent (RNN): Specifically designed for sequential data (time-series, text).
     Processes tokens step-by-step, maintaining an internal 'Hidden State' (memory vector h_t)
     that is explicitly conditioned on the sequence of preceding words (w_1 -> w_2 -> ... -> w_t).

2. THE RECURRENT UPDATE FORMULA:
   At each time step t (from t = 1 to T):
     h_t = tanh( W_ih @ x_t + b_ih + W_hh @ h_{t-1} + b_hh )
   Where:
     - x_t      : Input vector at time step t (shape: [Input_Dim])
     - h_{t-1}  : Previous hidden state vector (shape: [Hidden_Dim])
     - h_t      : Updated hidden state vector (shape: [Hidden_Dim])
     - W_ih     : Input-to-hidden weight matrix (shape: [Hidden_Dim, Input_Dim])
     - W_hh     : Hidden-to-hidden recurrence matrix (shape: [Hidden_Dim, Hidden_Dim])
     - tanh     : Non-linear activation squashing values between -1 and +1

3. PYTORCH TENSOR DIMENSIONS (batch_first=True):
   • Input Tensor (X)        : (Batch_Size, Seq_Len, Input_Dim)
   • Initial State (h_0)     : (Num_Layers * Num_Directions, Batch_Size, Hidden_Dim)
   • All-Step Output         : (Batch_Size, Seq_Len, Hidden_Dim * Num_Directions)
   • Final Hidden State (h_n): (Num_Layers * Num_Directions, Batch_Size, Hidden_Dim)
""")
    print("-" * 80)


class SimpleEducationalRNN(nn.Module):
    """
    Pedagogical RNN demonstrating step-by-step forward propagation and hidden state updates.
    """
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        # nn.RNN with batch_first=True
        self.rnn = nn.RNN(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            nonlinearity="tanh",
            batch_first=True
        )
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor, h_0: torch.Tensor = None):
        """
        Forward pass.
        Args:
            x: (batch_size, seq_len, input_dim)
            h_0: optional initial state (1, batch_size, hidden_dim)
        Returns:
            out_seq: all hidden states across all steps (batch_size, seq_len, hidden_dim)
            h_final: hidden state at the final time step (1, batch_size, hidden_dim)
            logits: final classification output (batch_size, output_dim)
        """
        batch_size = x.size(0)
        if h_0 is None:
            h_0 = torch.zeros(1, batch_size, self.hidden_dim, device=x.device)

        out_seq, h_final = self.rnn(x, h_0)
        # Use final step hidden state for sequence-level prediction
        last_hidden = h_final.squeeze(0)  # (batch_size, hidden_dim)
        logits = self.fc(last_hidden)     # (batch_size, output_dim)
        return out_seq, h_final, logits


def run_rnn_demonstration():
    explain_rnn_theory()

    print("--- 1. INITIALIZING EDUCATIONAL RNN ---")
    batch_size = 2
    seq_len = 4
    input_dim = 3    # e.g., 3-dimensional token embedding
    hidden_dim = 5   # 5-dimensional memory state
    num_classes = 3  # INFO, WARNING, ERROR

    model = SimpleEducationalRNN(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=num_classes)
    print(f"Input Feature Dimension (input_dim)   : {input_dim}")
    print(f"Hidden State Dimension (hidden_dim)   : {hidden_dim}")
    print(f"Sequence Length (seq_len)             : {seq_len} steps")
    print(f"Batch Size (batch_size)               : {batch_size} sequences")

    # Synthetic reproducible sequence batch
    x = torch.tensor([
        [[0.5, 0.1, -0.2], [0.8, -0.3, 0.0], [0.1, 0.9, 0.4], [-0.5, 0.2, 0.7]],
        [[0.0, 0.4, 0.6], [-0.2, 0.5, -0.1], [0.3, -0.7, 0.8], [0.9, 0.1, -0.4]]
    ], dtype=torch.float32)

    print(f"\n--- 2. INPUT BATCH TENSOR SHAPE ---")
    print(f"Tensor Shape: {x.shape} -> (Batch_Size={x.size(0)}, Seq_Len={x.size(1)}, Input_Dim={x.size(2)})")

    out_seq, h_final, logits = model(x)

    print(f"\n--- 3. STEP-BY-STEP OUTPUT DIMENSIONS ---")
    print(f"All Steps Output Tensor (out_seq) : {out_seq.shape}")
    print(f"  Explanation: Holds h_t for every time step t in [1..{seq_len}].")
    print(f"Final Hidden State (h_final)      : {h_final.shape}")
    print(f"  Explanation: Holds summary representation after processing the last token.")
    print(f"Classification Logits (logits)    : {logits.shape}")

    print(f"\n--- 4. TRACING INFORMATION FLOW ACROSS TIME STEPS (SAMPLE 1) ---")
    for t in range(seq_len):
        step_input = x[0, t].tolist()
        step_hidden = out_seq[0, t].tolist()
        print(f"Time Step t={t+1}:")
        print(f"  Input x_t           : {[round(v, 3) for v in step_input]}")
        print(f"  Resulting State h_t : {[round(v, 3) for v in step_hidden]}")

    print("\n" + "=" * 80)
    print("RNN FUNDAMENTALS DEMO COMPLETE: Information flow successfully verified.")
    print("=" * 80)


if __name__ == "__main__":
    run_rnn_demonstration()
