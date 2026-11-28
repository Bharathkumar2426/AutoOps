"""recurrent_cells.py - Mathematical Foundations of RNN, LSTM, and GRU Cells.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.4)

Provides mathematical reference implementations and gate dynamics for recurrent units:
1. Vanilla RNN Cell:
   Single non-linear recurrence:
       h_t = tanh(W_x x_t + W_h h_(t-1) + b)
   Limitation: Repeated matrix multiplication through continuous time steps leads to
   vanishing or exploding gradients (eigenvalues of W_h > 1 or < 1).

2. Long Short-Term Memory (LSTM) Cell:
   Preserves long-term context via a dedicated linear cell memory c_t and three gates:
   - Forget Gate: f_t = sigma(W_f x_t + U_f h_(t-1) + b_f)  [what to discard from past]
   - Input Gate:  i_t = sigma(W_i x_t + U_i h_(t-1) + b_i)  [what to store from present]
   - Candidate:   c_tilde_t = tanh(W_c x_t + U_c h_(t-1) + b_c)
   - Cell State:  c_t = f_t (*) c_(t-1) + i_t (*) c_tilde_t   [additive constant error carousel]
   - Output Gate: o_t = sigma(W_o x_t + U_o h_(t-1) + b_o)  [what to emit to hidden state]
   - Hidden:      h_t = o_t (*) tanh(c_t)

3. Gated Recurrent Unit (GRU) Cell:
   Combines cell state and hidden state into a single vector using two gates:
   - Reset Gate:  r_t = sigma(W_r x_t + U_r h_(t-1) + b_r)  [how much past to forget for candidate]
   - Update Gate: z_t = sigma(W_z x_t + U_z h_(t-1) + b_z)  [interpolation between past and candidate]
   - Candidate:   h_tilde_t = tanh(W_h x_t + U_h (r_t (*) h_(t-1)) + b_h)
   - Hidden:      h_t = (1 - z_t) (*) h_(t-1) + z_t (*) h_tilde_t
"""

from typing import Tuple, Dict, Any
import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid function."""
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def vanilla_rnn_step(
    x_t: np.ndarray,
    h_prev: np.ndarray,
    W_x: np.ndarray,
    W_h: np.ndarray,
    b: np.ndarray
) -> np.ndarray:
    """
    Executes a single time-step of a Vanilla RNN:
    h_t = tanh(x_t @ W_x + h_(t-1) @ W_h + b)

    Parameters:
    -----------
    x_t: np.ndarray of shape (batch_size, input_dim)
    h_prev: np.ndarray of shape (batch_size, hidden_dim)
    W_x: np.ndarray of shape (input_dim, hidden_dim)
    W_h: np.ndarray of shape (hidden_dim, hidden_dim)
    b: np.ndarray of shape (hidden_dim,)

    Returns:
    --------
    np.ndarray: Updated hidden state h_t of shape (batch_size, hidden_dim).
    """
    linear = np.dot(x_t, W_x) + np.dot(h_prev, W_h) + b
    return np.tanh(linear)


def lstm_step(
    x_t: np.ndarray,
    h_prev: np.ndarray,
    c_prev: np.ndarray,
    W: Dict[str, np.ndarray],
    U: Dict[str, np.ndarray],
    b: Dict[str, np.ndarray]
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """
    Executes a single time-step of an LSTM cell.

    Returns:
    --------
    Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]: (h_t, c_t, gate_activations)
    """
    # 1. Forget gate
    f_t = sigmoid(np.dot(x_t, W["f"]) + np.dot(h_prev, U["f"]) + b["f"])
    # 2. Input gate
    i_t = sigmoid(np.dot(x_t, W["i"]) + np.dot(h_prev, U["i"]) + b["i"])
    # 3. Candidate memory
    c_tilde = np.tanh(np.dot(x_t, W["c"]) + np.dot(h_prev, U["c"]) + b["c"])
    # 4. Cell state update (additive gradient highway)
    c_t = f_t * c_prev + i_t * c_tilde
    # 5. Output gate
    o_t = sigmoid(np.dot(x_t, W["o"]) + np.dot(h_prev, U["o"]) + b["o"])
    # 6. Hidden state
    h_t = o_t * np.tanh(c_t)

    gates = {"f": f_t, "i": i_t, "c_tilde": c_tilde, "o": o_t}
    return h_t, c_t, gates


def gru_step(
    x_t: np.ndarray,
    h_prev: np.ndarray,
    W: Dict[str, np.ndarray],
    U: Dict[str, np.ndarray],
    b: Dict[str, np.ndarray]
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Executes a single time-step of a Gated Recurrent Unit (GRU).

    Returns:
    --------
    Tuple[np.ndarray, Dict[str, np.ndarray]]: (h_t, gate_activations)
    """
    # 1. Reset gate
    r_t = sigmoid(np.dot(x_t, W["r"]) + np.dot(h_prev, U["r"]) + b["r"])
    # 2. Update gate
    z_t = sigmoid(np.dot(x_t, W["z"]) + np.dot(h_prev, U["z"]) + b["z"])
    # 3. Candidate hidden state
    h_tilde = np.tanh(np.dot(x_t, W["h"]) + np.dot(r_t * h_prev, U["h"]) + b["h"])
    # 4. Hidden state update (linear interpolation)
    h_t = (1.0 - z_t) * h_prev + z_t * h_tilde

    gates = {"r": r_t, "z": z_t, "h_tilde": h_tilde}
    return h_t, gates
