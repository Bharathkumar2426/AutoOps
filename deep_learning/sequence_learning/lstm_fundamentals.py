r"""lstm_fundamentals.py - Long Short-Term Memory (LSTM) Architecture & Gate Mechanics.

AutoOps AI – Sequence Learning: LSTM Fundamentals

This module explains and demonstrates:
1. Why vanilla RNNs struggle with long-term dependencies (Vanishing & Exploding Gradients).
2. The LSTM Cell Architecture:
   - Cell State ($C_t$): The 'conveyor belt' holding long-term memory.
   - Hidden State ($h_t$): Working memory passed to the next step and output.
3. The Three Gating Mechanisms:
   - Forget Gate ($f_t$): What to discard from the previous cell state.
     $$f_t = \sigma(W_f x_t + U_f h_{t-1} + b_f)$$
   - Input Gate ($i_t$) & Candidate Cell ($\tilde{C}_t$): What new information to store.
     $$i_t = \sigma(W_i x_t + U_i h_{t-1} + b_i)$$
     $$\tilde{C}_t = \tanh(W_c x_t + U_c h_{t-1} + b_c)$$
   - Cell State Update:
     $$C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$$
   - Output Gate ($o_t$) & Hidden State Update:
     $$o_t = \sigma(W_o x_t + U_o h_{t-1} + b_o)$$
     $$h_t = o_t \odot \tanh(C_t)$$
4. Execution of PyTorch nn.LSTM with batch_first=True and dual-state tracking ((h_n, c_n)).
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn

torch.manual_seed(42)


def explain_lstm_theory():
    print("=" * 80)
    print("AUTOOPS AI – LONG SHORT-TERM MEMORY (LSTM) ARCHITECTURE")
    print("=" * 80)
    print("""
1. THE VANISHING GRADIENT PROBLEM IN BASIC RNNs:
   In vanilla RNNs, gradients flowing backwards through time undergo repeated matrix
   multiplications:
     d(h_T)/d(h_1) = prod_{k=2}^T (W_hh^T @ diag(1 - tanh^2))
   If the eigenvalues of W_hh are < 1, gradients shrink exponentially toward 0 as T increases.
   This prevents ordinary RNNs from connecting distant causes (e.g., word 1) to effects (e.g., word 12).

2. THE LSTM SOLUTION: DUAL MEMORY & GATING:
   LSTM introduces a dedicated 'Cell State' (C_t) that acts as an uninterrupted linear
   conveyor belt, modulated only by additive updates controlled by 3 non-linear gates:

   ┌────────────────────────────────────────────────────────────────────────┐
   │ 1. FORGET GATE (f_t): Decides what fraction of C_{t-1} to erase.       │
   │    f_t = sigmoid( W_f @ x_t + U_f @ h_{t-1} + b_f )      [0 to 1]      │
   │                                                                        │
   │ 2. INPUT GATE (i_t): Decides which components of new info to update.    │
   │    i_t = sigmoid( W_i @ x_t + U_i @ h_{t-1} + b_i )      [0 to 1]      │
   │                                                                        │
   │ 3. CANDIDATE STATE (~C_t): Creates candidate new information vector.   │
   │    ~C_t = tanh( W_c @ x_t + U_c @ h_{t-1} + b_c )         [-1 to +1]    │
   │                                                                        │
   │ 4. CELL STATE UPDATE (C_t): Linear additive combination.               │
   │    C_t = f_t * C_{t-1}  +  i_t * ~C_t                                  │
   │                                                                        │
   │ 5. OUTPUT GATE (o_t): Decides what part of C_t to reveal as h_t.       │
   │    o_t = sigmoid( W_o @ x_t + U_o @ h_{t-1} + b_o )      [0 to 1]      │
   │                                                                        │
   │ 6. FINAL HIDDEN STATE (h_t):                                           │
   │    h_t = o_t * tanh( C_t )                                             │
   └────────────────────────────────────────────────────────────────────────┘

3. PYTORCH nn.LSTM TENSOR DIMENSIONS (batch_first=True):
   • Input X           : (Batch_Size, Seq_Len, Input_Dim)
   • Initial States    : Tuple (h_0, c_0)
     - h_0: (Num_Layers * Num_Directions, Batch_Size, Hidden_Dim)
     - c_0: (Num_Layers * Num_Directions, Batch_Size, Hidden_Dim)
   • Outputs           : out_seq, (h_n, c_n)
     - out_seq: (Batch_Size, Seq_Len, Hidden_Dim)
     - h_n    : (Num_Layers, Batch_Size, Hidden_Dim)
     - c_n    : (Num_Layers, Batch_Size, Hidden_Dim)
""")
    print("-" * 80)


class SimpleEducationalLSTM(nn.Module):
    """
    Pedagogical LSTM demonstrating dual state tracking ((h, c)) and classification.
    """
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        # nn.LSTM with batch_first=True
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True
        )
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor, state: tuple = None):
        batch_size = x.size(0)
        if state is None:
            h_0 = torch.zeros(1, batch_size, self.hidden_dim, device=x.device)
            c_0 = torch.zeros(1, batch_size, self.hidden_dim, device=x.device)
            state = (h_0, c_0)

        out_seq, (h_n, c_n) = self.lstm(x, state)
        last_hidden = h_n.squeeze(0)  # (batch_size, hidden_dim)
        logits = self.fc(last_hidden)  # (batch_size, output_dim)
        return out_seq, (h_n, c_n), logits


def run_lstm_demonstration():
    explain_lstm_theory()

    print("--- 1. INITIALIZING EDUCATIONAL LSTM ---")
    batch_size = 2
    seq_len = 4
    input_dim = 3
    hidden_dim = 6
    num_classes = 3

    model = SimpleEducationalLSTM(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=num_classes)
    print(f"Input Feature Dimension (input_dim)   : {input_dim}")
    print(f"Hidden & Cell State Dim (hidden_dim)  : {hidden_dim}")
    print(f"Sequence Length (seq_len)             : {seq_len} steps")
    print(f"Batch Size (batch_size)               : {batch_size} sequences")

    x = torch.tensor([
        [[0.2, -0.1, 0.9], [0.4, 0.8, -0.5], [-0.1, 0.3, 0.2], [0.7, -0.6, 0.1]],
        [[-0.4, 0.5, 0.1], [0.9, -0.2, 0.3], [0.0, 0.6, -0.8], [-0.3, 0.1, 0.4]]
    ], dtype=torch.float32)

    print(f"\n--- 2. INPUT TENSOR SHAPE ---")
    print(f"Shape: {x.shape} -> (Batch_Size={x.size(0)}, Seq_Len={x.size(1)}, Input_Dim={x.size(2)})")

    out_seq, (h_n, c_n), logits = model(x)

    print(f"\n--- 3. STEP-BY-STEP OUTPUT DIMENSIONS ---")
    print(f"All Steps Hidden Output (out_seq): {out_seq.shape}")
    print(f"  Explanation: Holds h_t for all {seq_len} time steps.")
    print(f"Final Hidden State (h_n)          : {h_n.shape}")
    print(f"  Explanation: Working memory after observing entire sequence.")
    print(f"Final Cell State (c_n)            : {c_n.shape}")
    print(f"  Explanation: Long-term memory conveyor belt state.")
    print(f"Classification Logits (logits)    : {logits.shape}")

    print(f"\n--- 4. COMPARING CELL STATE vs. HIDDEN STATE (SAMPLE 1) ---")
    final_h = h_n[0, 0].tolist()
    final_c = c_n[0, 0].tolist()
    print(f"Final Hidden State h_T (revealed output memory):")
    print(f"  {[round(v, 4) for v in final_h]}")
    print(f"Final Cell State C_T (internal linear memory):")
    print(f"  {[round(v, 4) for v in final_c]}")

    print("\n" + "=" * 80)
    print("LSTM FUNDAMENTALS DEMO COMPLETE: Dual-state mechanics verified.")
    print("=" * 80)


if __name__ == "__main__":
    run_lstm_demonstration()
