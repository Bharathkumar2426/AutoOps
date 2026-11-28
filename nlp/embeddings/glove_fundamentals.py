"""glove_fundamentals.py - Co-occurrence Matrix Construction and GloVe Log-Bilinear Model.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.3)

Provides educational, mathematically rigorous implementations of GloVe (Global Vectors for Word Representation):
1. Co-occurrence Matrix Construction:
   - Counts co-occurrences of words within a symmetric sliding context window.
   - Supports distance weighting (1/d) or unweighted counting.
2. GloVe Weighting Function:
   - f(X_ij) = (X_ij / x_max)^alpha if X_ij < x_max else 1.0 (default x_max=100.0, alpha=0.75).
   - Dampens the influence of extremely frequent stop-word pairs while preventing zero-count noise.
3. GloVe Log-Bilinear Objective:
   - J = sum_{i,j} f(X_ij) * (w_i^T * w_tilde_j + b_i + b_tilde_j - log(X_ij))^2
4. PyTorch GloVe Model:
   - Learnable word embeddings w_i, context embeddings w_tilde_j, and bias terms b_i, b_tilde_j.
   - Combined final embeddings: w + w_tilde.
"""

from typing import List, Tuple, Dict, Optional, Any, Union
import math
import numpy as np
import torch
import torch.nn as nn


def build_cooccurrence_matrix(
    token_sequences: List[List[int]],
    vocab_size: int,
    window_size: int = 2,
    distance_weighting: bool = True
) -> np.ndarray:
    """
    Constructs a symmetric co-occurrence matrix from sequences of integer token IDs.

    Parameters:
    -----------
    token_sequences: List[List[int]]
        List of documents tokenized into integer IDs.
    vocab_size: int
        Total vocabulary dimension.
    window_size: int
        Symmetric context window radius.
    distance_weighting: bool
        If True, increments pair count by 1 / distance (harmonic decay).
        If False, increments pair count by 1.0.

    Returns:
    --------
    np.ndarray: 2D array of shape (vocab_size, vocab_size) with co-occurrence counts.
    """
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}")

    cooc = np.zeros((vocab_size, vocab_size), dtype=np.float32)

    for seq in token_sequences:
        seq_len = len(seq)
        for i in range(seq_len):
            target = seq[i]
            if not (0 <= target < vocab_size):
                continue

            start = max(0, i - window_size)
            end = min(seq_len, i + window_size + 1)
            for j in range(start, end):
                if i != j:
                    context = seq[j]
                    if not (0 <= context < vocab_size):
                        continue

                    dist = abs(i - j)
                    increment = (1.0 / float(dist)) if distance_weighting else 1.0
                    cooc[target, context] += increment

    return cooc


def glove_weighting_function(
    x: Union[float, np.ndarray, torch.Tensor],
    x_max: float = 100.0,
    alpha: float = 0.75
) -> Any:
    """
    Evaluates the GloVe weighting function:
    f(x) = (x / x_max)^alpha if x < x_max else 1.0
    """
    if isinstance(x, (float, int)):
        if x <= 0.0:
            return 0.0
        return (x / x_max) ** alpha if x < x_max else 1.0
    elif isinstance(x, np.ndarray):
        with np.errstate(divide='ignore', invalid='ignore'):
            weights = np.where(x < x_max, (x / x_max) ** alpha, 1.0)
            weights[x <= 0.0] = 0.0
            return weights
    elif isinstance(x, torch.Tensor):
        weights = torch.where(x < x_max, (x / x_max) ** alpha, torch.ones_like(x))
        weights = torch.where(x <= 0.0, torch.zeros_like(x), weights)
        return weights
    else:
        raise TypeError(f"Unsupported type for glove weighting: {type(x)}")


class GloVeModel(nn.Module):
    """
    GloVe log-bilinear regression model in PyTorch.
    Optimizes word vectors and context vectors against log co-occurrence frequencies.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        x_max: float = 100.0,
        alpha: float = 0.75
    ):
        super().__init__()
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")
        if embedding_dim <= 0:
            raise ValueError(f"embedding_dim must be positive, got {embedding_dim}")

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.x_max = x_max
        self.alpha = alpha

        # Word vectors and context vectors
        self.w_embeddings = nn.Embedding(vocab_size, embedding_dim)
        self.w_tilde_embeddings = nn.Embedding(vocab_size, embedding_dim)

        # Word biases and context biases
        self.w_biases = nn.Embedding(vocab_size, 1)
        self.w_tilde_biases = nn.Embedding(vocab_size, 1)

        # Initialize weights randomly scaled by dimension
        nn.init.normal_(self.w_embeddings.weight, mean=0.0, std=1.0 / (embedding_dim ** 0.5))
        nn.init.normal_(self.w_tilde_embeddings.weight, mean=0.0, std=1.0 / (embedding_dim ** 0.5))
        nn.init.zeros_(self.w_biases.weight)
        nn.init.zeros_(self.w_tilde_biases.weight)

    def forward(
        self,
        i_indices: torch.Tensor,
        j_indices: torch.Tensor,
        counts: torch.Tensor
    ) -> torch.Tensor:
        """
        Calculates the GloVe weighted mean squared error objective:
        J = sum_{i,j} f(X_ij) * (w_i^T * w_tilde_j + b_i + b_tilde_j - log(X_ij))^2

        Parameters:
        -----------
        i_indices: torch.Tensor
            LongTensor of shape (batch_size,) with target word IDs.
        j_indices: torch.Tensor
            LongTensor of shape (batch_size,) with context word IDs.
        counts: torch.Tensor
            FloatTensor of shape (batch_size,) with co-occurrence counts X_ij.

        Returns:
        --------
        torch.Tensor: Scalar differentiable loss.
        """
        # Embeddings: (batch_size, embedding_dim)
        w_i = self.w_embeddings(i_indices)
        w_tilde_j = self.w_tilde_embeddings(j_indices)

        # Biases: (batch_size,)
        b_i = self.w_biases(i_indices).squeeze(1)
        b_tilde_j = self.w_tilde_biases(j_indices).squeeze(1)

        # Dot product: (batch_size,)
        dot_product = torch.sum(w_i * w_tilde_j, dim=1)

        # Predicted log count
        prediction = dot_product + b_i + b_tilde_j

        # Target: log(X_ij)
        log_counts = torch.log(counts + 1e-8)

        # Weighting: f(X_ij)
        weights = glove_weighting_function(counts, x_max=self.x_max, alpha=self.alpha)

        # Weighted squared loss
        diff = prediction - log_counts
        loss = torch.mean(weights * (diff ** 2))
        return loss

    def get_embeddings(self) -> torch.Tensor:
        """
        In GloVe, the word vectors w and context vectors w_tilde are symmetric.
        The standard final representation is the sum: w + w_tilde.
        """
        return (self.w_embeddings.weight + self.w_tilde_embeddings.weight).detach()


def extract_glove_dataset(
    cooc_matrix: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extracts non-zero (i, j, X_ij) tuples from a co-occurrence matrix for mini-batching.
    """
    rows, cols = np.nonzero(cooc_matrix)
    counts = cooc_matrix[rows, cols]
    return rows.astype(np.int64), cols.astype(np.int64), counts.astype(np.float32)
