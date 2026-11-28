"""visualize_embeddings.py - 2D PCA Projection and Visualization of Word Embeddings.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.3)

Provides dimensionality reduction and visualization for dense word vectors:
1. Two-dimensional PCA (Principal Component Analysis) projection implemented via SVD.
2. Input validation guarding against insufficient dimensions or vocabulary counts.
3. Headless, deterministic Matplotlib plotting saving to nlp/outputs/embedding_space.png.
"""

from pathlib import Path
from typing import List, Dict, Optional, Any, Union
import numpy as np
import torch


def project_embeddings_pca(
    embeddings: np.ndarray,
    n_components: int = 2
) -> np.ndarray:
    """
    Projects high-dimensional embedding vectors to n_components using Principal Component Analysis (via SVD).

    Parameters:
    -----------
    embeddings: np.ndarray
        Array of shape (N, D) where N is number of samples, D is embedding dimension.
    n_components: int
        Target projection dimension (default 2).

    Returns:
    --------
    np.ndarray: Projected coordinates of shape (N, n_components).

    Raises:
    -------
    ValueError: If N < n_components or D < n_components.
    """
    if embeddings.ndim != 2:
        raise ValueError(f"embeddings must be a 2D array, got shape {embeddings.shape}")

    n_samples, n_dim = embeddings.shape
    if n_samples < n_components:
        raise ValueError(
            f"Insufficient samples to compute {n_components}D PCA projection. "
            f"Need at least {n_components} samples, got {n_samples}."
        )
    if n_dim < n_components:
        raise ValueError(
            f"Embedding dimension ({n_dim}) is smaller than requested PCA components ({n_components})."
        )

    # 1. Mean-center the data
    mean_vec = np.mean(embeddings, axis=0)
    centered = embeddings - mean_vec

    # 2. Singular Value Decomposition: X_c = U * S * V^T
    # V^T rows are the principal directions
    u, s, vt = np.linalg.svd(centered, full_matrices=False)

    # 3. Project data onto the top n_components principal axes: X_proj = centered @ V^T[:n_components].T
    # Mathematically equivalent to U[:, :n_components] * S[:n_components]
    projected = np.dot(centered, vt[:n_components].T)
    return projected.astype(np.float32)


def plot_embedding_space(
    words: List[str],
    embeddings: Union[np.ndarray, torch.Tensor],
    token_to_idx: Dict[str, int],
    output_path: Optional[Union[str, Path]] = None,
    title: str = "AutoOps AI - Word Embeddings (2D PCA)"
) -> Path:
    """
    Projects selected word embeddings to 2D using PCA and saves a labeled scatter plot.
    """
    if isinstance(embeddings, torch.Tensor):
        embed_matrix = embeddings.detach().cpu().numpy().astype(np.float32)
    else:
        embed_matrix = np.asarray(embeddings, dtype=np.float32)

    # Filter words present in vocabulary
    valid_words = [w for w in words if w in token_to_idx]
    if len(valid_words) < 2:
        raise ValueError(
            f"Need at least 2 valid vocabulary words to visualize embedding space, found {len(valid_words)}."
        )

    # Extract vectors
    indices = [token_to_idx[w] for w in valid_words]
    word_vectors = embed_matrix[indices]

    # Compute 2D PCA projection
    coords_2d = project_embeddings_pca(word_vectors, n_components=2)

    # Setup output path
    if output_path is None:
        target_path = Path(__file__).resolve().parent.parent / "outputs" / "embedding_space.png"
    else:
        target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    # Matplotlib headless plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    ax.scatter(coords_2d[:, 0], coords_2d[:, 1], color="#2563eb", s=60, edgecolors="black", linewidth=0.8, alpha=0.9)

    for i, word in enumerate(valid_words):
        ax.annotate(
            word,
            (coords_2d[i, 0], coords_2d[i, 1]),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=9,
            weight="semibold",
            color="#1e293b"
        )

    ax.set_title(title, fontsize=12, pad=12, weight="bold")
    ax.set_xlabel("Principal Component 1", fontsize=10)
    ax.set_ylabel("Principal Component 2", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()

    fig.savefig(target_path)
    plt.close(fig)

    return target_path
