"""one_hot.py - One-Hot Encoding and Geometric Limitations.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.3)

Provides mathematical demonstrations and utilities for one-hot vector representations:
1. One-hot vector generation from vocabulary indices.
2. Batch one-hot encoding with strict bounds validation.
3. Geometric analysis: orthogonality proof (dot product = 0.0 for distinct terms).
4. Sparsity and semantic distance limitations:
   - High dimensionality ($V$ dimensions for vocabulary size $V$).
   - Extreme sparsity: $(V - 1) / V$ elements are zero.
   - Equidistance: Euclidean distance between any two distinct one-hot vectors is identically sqrt(2).
   - Zero semantic proximity: Cosine similarity between any two distinct words is identically 0.0,
     preventing the model from recognizing that "timeout" and "latency" are related.
"""

from typing import List, Dict, Any, Union
import numpy as np


def one_hot_encode(index: int, vocab_size: int, dtype: np.dtype = np.float32) -> np.ndarray:
    """
    Generates a one-hot vector for a single vocabulary index.

    Parameters:
    -----------
    index: int
        The token index to encode. Must satisfy 0 <= index < vocab_size.
    vocab_size: int
        Total vocabulary dimension. Must be > 0.
    dtype: np.dtype
        Output NumPy data type.

    Returns:
    --------
    np.ndarray: 1D array of shape (vocab_size,) with 1 at `index` and 0 elsewhere.
    """
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}")
    if not (0 <= index < vocab_size):
        raise ValueError(f"index {index} is out of bounds for vocab_size {vocab_size}")

    vec = np.zeros(vocab_size, dtype=dtype)
    vec[index] = 1.0
    return vec


def batch_one_hot_encode(
    indices: List[int],
    vocab_size: int,
    dtype: np.dtype = np.float32
) -> np.ndarray:
    """
    Encodes a list of token indices into a 2D one-hot matrix.

    Returns:
    --------
    np.ndarray: 2D array of shape (len(indices), vocab_size).
    """
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}")

    if not indices:
        return np.empty((0, vocab_size), dtype=dtype)

    matrix = np.zeros((len(indices), vocab_size), dtype=dtype)
    for row_idx, token_idx in enumerate(indices):
        if not (0 <= token_idx < vocab_size):
            raise ValueError(f"index {token_idx} at position {row_idx} is out of bounds for vocab_size {vocab_size}")
        matrix[row_idx, token_idx] = 1.0

    return matrix


def compute_orthogonality(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Computes the dot product between two vectors to test orthogonality.
    If dot_product == 0.0, the vectors are orthogonal (angle = 90 degrees).
    """
    if vec_a.shape != vec_b.shape:
        raise ValueError(f"Vector shapes must match, got {vec_a.shape} vs {vec_b.shape}")
    return float(np.dot(vec_a, vec_b))


def demonstrate_one_hot_limitations(
    indices: List[int],
    vocab_size: int
) -> Dict[str, Any]:
    """
    Demonstrates the mathematical and semantic limitations of one-hot representations.
    """
    matrix = batch_one_hot_encode(indices, vocab_size)
    n_tokens = len(indices)

    # Compute pairwise dot products
    dot_products = np.dot(matrix, matrix.T)

    # Compute pairwise Euclidean distances: sqrt(sum((u - v)^2)) = sqrt(1 + 1) = sqrt(2) for distinct
    distances = np.zeros((n_tokens, n_tokens), dtype=np.float32)
    for i in range(n_tokens):
        for j in range(n_tokens):
            distances[i, j] = float(np.linalg.norm(matrix[i] - matrix[j]))

    sparsity = 1.0 - (float(np.count_nonzero(matrix)) / float(matrix.size)) if matrix.size > 0 else 1.0

    return {
        "vocab_size": vocab_size,
        "n_tokens": n_tokens,
        "matrix_shape": list(matrix.shape),
        "sparsity_ratio": sparsity,
        "pairwise_dot_products": dot_products.tolist(),
        "pairwise_distances": distances.tolist(),
        "is_mutually_orthogonal": bool(np.all(dot_products[~np.eye(n_tokens, dtype=bool)] == 0.0)) if n_tokens > 1 else True,
        "explanation": (
            "One-hot vectors are mutually orthogonal (dot product = 0) and equidistant (Euclidean distance = sqrt(2)). "
            "They fail to represent semantic similarity because words sharing similar operational meanings "
            "(e.g., 'timeout' and 'latency') have zero geometric overlap."
        )
    }
