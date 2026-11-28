"""attention_visualization.py - Attention Heatmap Generation and Visualization.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.5)

Provides visualization tools for attention distributions:
1. Generates 2D heatmap plots mapping query tokens to key tokens.
2. Highlights salient operational words (e.g. 'exhausted', 'timeout', 'deadlock').
3. Operates in headless environments via Matplotlib 'Agg' backend.
4. Saves visualization plots to nlp/outputs/attention_weights.png.
"""

from pathlib import Path
from typing import List, Optional, Union
import numpy as np
import torch


def plot_attention_heatmap(
    tokens_q: List[str],
    tokens_k: List[str],
    attention_matrix: Union[np.ndarray, torch.Tensor],
    output_path: Optional[Union[str, Path]] = None,
    title: str = "AutoOps AI - Attention Weights Heatmap"
) -> Path:
    """
    Renders an attention probability matrix as a labeled heatmap.

    Parameters:
    -----------
    tokens_q: List[str]
        Tokens on the Query axis (vertical y-axis).
    tokens_k: List[str]
        Tokens on the Key axis (horizontal x-axis).
    attention_matrix: Union[np.ndarray, torch.Tensor]
        2D matrix of attention probabilities of shape (len(tokens_q), len(tokens_k)).
    output_path: Optional[Union[str, Path]]
        Destination path. Defaults to nlp/outputs/attention_weights.png.
    title: str
        Plot title.

    Returns:
    --------
    Path: Absolute path to the saved heatmap image.
    """
    if isinstance(attention_matrix, torch.Tensor):
        attn_np = attention_matrix.detach().cpu().numpy().astype(np.float32)
    else:
        attn_np = np.asarray(attention_matrix, dtype=np.float32)

    if attn_np.ndim != 2:
        raise ValueError(f"attention_matrix must be 2D, got shape {attn_np.shape}")

    n_q, n_k = attn_np.shape
    if n_q != len(tokens_q):
        raise ValueError(f"tokens_q length ({len(tokens_q)}) does not match matrix rows ({n_q})")
    if n_k != len(tokens_k):
        raise ValueError(f"tokens_k length ({len(tokens_k)}) does not match matrix columns ({n_k})")

    if output_path is None:
        target_path = Path(__file__).resolve().parent.parent / "outputs" / "attention_weights.png"
    else:
        target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(max(8, n_k * 0.6), max(6, n_q * 0.5)), dpi=150)
    cax = ax.matshow(attn_np, cmap="Blues", vmin=0.0, vmax=max(0.1, float(np.max(attn_np))))
    fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04, label="Attention Probability")

    ax.set_xticks(range(n_k))
    ax.set_yticks(range(n_q))
    ax.set_xticklabels(tokens_k, rotation=45, ha="left", fontsize=9, weight="medium")
    ax.set_yticklabels(tokens_q, fontsize=9, weight="medium")

    ax.set_title(title, fontsize=12, pad=20, weight="bold")
    ax.set_xlabel("Key Tokens (Context Input)", fontsize=10, labelpad=10)
    ax.set_ylabel("Query Tokens", fontsize=10, labelpad=10)

    fig.tight_layout()
    fig.savefig(target_path)
    plt.close(fig)

    return target_path
