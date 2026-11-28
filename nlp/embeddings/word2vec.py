"""word2vec.py - PyTorch Continuous Bag-of-Words (CBOW) and Skip-Gram with Negative Sampling.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.3)

Provides educational, mathematically rigorous PyTorch implementations of Word2Vec:
1. CBOW (Continuous Bag-of-Words):
   - Projects symmetric context token window into dense embedding space.
   - Averages context vectors.
   - Predicts target center word via linear vocabulary classification.
2. Skip-Gram with Negative Sampling (SGNS):
   - Dual embedding architecture (target center embeddings and context embeddings).
   - Negative sampling formulation optimizing positive pairs and noise-contrastive negative pairs.
   - Exact differentiable logsigmoid loss.
3. Dataset extraction utilities for sliding context windows and negative sampling.
"""

from typing import List, Tuple, Dict, Optional, Any, Set
import random
import torch
import torch.nn as nn
import torch.nn.functional as F


class CBOWModel(nn.Module):
    """
    Continuous Bag-of-Words (CBOW) architecture in PyTorch.
    Predicts center target word from the average of surrounding context word embeddings.
    """

    def __init__(self, vocab_size: int, embedding_dim: int):
        super().__init__()
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")
        if embedding_dim <= 0:
            raise ValueError(f"embedding_dim must be positive, got {embedding_dim}")

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

        # Context token embedding layer
        self.embeddings = nn.Embedding(vocab_size, embedding_dim)
        # Linear projection layer mapping averaged context vector to vocabulary logits
        self.output_layer = nn.Linear(embedding_dim, vocab_size, bias=False)

        # Initialize weights with standard normal distribution scaled by embedding dimension
        nn.init.normal_(self.embeddings.weight, mean=0.0, std=1.0 / (embedding_dim ** 0.5))
        nn.init.normal_(self.output_layer.weight, mean=0.0, std=1.0 / (embedding_dim ** 0.5))

    def forward(self, context_indices: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Parameters:
        -----------
        context_indices: torch.Tensor
            LongTensor of shape (batch_size, context_size).

        Returns:
        --------
        torch.Tensor: Logits over vocabulary of shape (batch_size, vocab_size).
        """
        if context_indices.ndim != 2:
            raise ValueError(f"Expected 2D context_indices (batch_size, context_size), got shape {context_indices.shape}")

        # Shape: (batch_size, context_size, embedding_dim)
        embeds = self.embeddings(context_indices)
        # Mean pooling across context tokens: (batch_size, embedding_dim)
        context_mean = torch.mean(embeds, dim=1)
        # Logits: (batch_size, vocab_size)
        logits = self.output_layer(context_mean)
        return logits

    def get_embeddings(self) -> torch.Tensor:
        """Returns the learned embedding weight tensor of shape (vocab_size, embedding_dim)."""
        return self.embeddings.weight.detach()


class SkipGramModel(nn.Module):
    """
    Skip-Gram architecture with Negative Sampling (SGNS) in PyTorch.
    Optimizes representation of center words predicting surrounding context words against negative samples.
    """

    def __init__(self, vocab_size: int, embedding_dim: int):
        super().__init__()
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")
        if embedding_dim <= 0:
            raise ValueError(f"embedding_dim must be positive, got {embedding_dim}")

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

        # Target center word embeddings
        self.target_embeddings = nn.Embedding(vocab_size, embedding_dim)
        # Context word embeddings
        self.context_embeddings = nn.Embedding(vocab_size, embedding_dim)

        nn.init.normal_(self.target_embeddings.weight, mean=0.0, std=1.0 / (embedding_dim ** 0.5))
        nn.init.normal_(self.context_embeddings.weight, mean=0.0, std=1.0 / (embedding_dim ** 0.5))

    def forward(
        self,
        center_words: torch.Tensor,
        pos_contexts: torch.Tensor,
        neg_contexts: torch.Tensor
    ) -> torch.Tensor:
        """
        Calculates the negative sampling loss for a batch.

        Parameters:
        -----------
        center_words: torch.Tensor
            LongTensor of shape (batch_size,) representing target center words.
        pos_contexts: torch.Tensor
            LongTensor of shape (batch_size,) representing true positive context words.
        neg_contexts: torch.Tensor
            LongTensor of shape (batch_size, num_negatives) representing noise-sampled negative words.

        Returns:
        --------
        torch.Tensor: Scalar differentiable loss.
        """
        if center_words.ndim != 1 or pos_contexts.ndim != 1:
            raise ValueError("center_words and pos_contexts must be 1D tensors")
        if neg_contexts.ndim != 2:
            raise ValueError("neg_contexts must be a 2D tensor of shape (batch_size, num_negatives)")

        batch_size = center_words.shape[0]

        # 1. Lookup vectors
        # v_c: (batch_size, embedding_dim)
        v_c = self.target_embeddings(center_words)
        # u_pos: (batch_size, embedding_dim)
        u_pos = self.context_embeddings(pos_contexts)
        # u_neg: (batch_size, num_negatives, embedding_dim)
        u_neg = self.context_embeddings(neg_contexts)

        # 2. Positive pair score: dot product (v_c . u_pos) -> (batch_size,)
        pos_scores = torch.sum(v_c * u_pos, dim=1)
        # log(sigmoid(pos_scores))
        pos_loss = F.logsigmoid(pos_scores)

        # 3. Negative pairs score: (batch_size, num_negatives)
        # v_c unsqueezed: (batch_size, 1, embedding_dim)
        # bmm with transposed u_neg: (batch_size, 1, num_negatives) -> squeeze -> (batch_size, num_negatives)
        neg_scores = torch.bmm(u_neg, v_c.unsqueeze(2)).squeeze(2)
        # log(sigmoid(-neg_scores))
        neg_loss = torch.sum(F.logsigmoid(-neg_scores), dim=1)

        # 4. Total loss = - mean(pos_loss + neg_loss)
        total_loss = -torch.mean(pos_loss + neg_loss)
        return total_loss

    def get_embeddings(self) -> torch.Tensor:
        """
        Returns center embeddings (or average of center + context embeddings) as final vectors.
        """
        return self.target_embeddings.weight.detach()


def create_cbow_dataset(
    token_ids: List[int],
    window_size: int = 2
) -> List[Tuple[List[int], int]]:
    """
    Extracts (context_tokens, target_token) pairs from a sequence of integer token IDs.

    Parameters:
    -----------
    token_ids: List[int]
        Sequence of vocabulary indices.
    window_size: int
        Symmetric window radius (context size = 2 * window_size).

    Returns:
    --------
    List[Tuple[List[int], int]]: List of (context_list, target_id) pairs.
    """
    if len(token_ids) < 2 * window_size + 1:
        return []

    samples: List[Tuple[List[int], int]] = []
    for i in range(window_size, len(token_ids) - window_size):
        context = (
            token_ids[i - window_size:i] +
            token_ids[i + 1:i + window_size + 1]
        )
        target = token_ids[i]
        samples.append((context, target))
    return samples


def create_skipgram_dataset(
    token_ids: List[int],
    window_size: int = 2
) -> List[Tuple[int, int]]:
    """
    Extracts (center_token, context_token) pairs from a sequence of integer token IDs.

    Returns:
    --------
    List[Tuple[int, int]]: List of (center_id, context_id) training pairs.
    """
    if len(token_ids) < 2:
        return []

    pairs: List[Tuple[int, int]] = []
    seq_len = len(token_ids)
    for i in range(seq_len):
        center = token_ids[i]
        start = max(0, i - window_size)
        end = min(seq_len, i + window_size + 1)
        for j in range(start, end):
            if i != j:
                pairs.append((center, token_ids[j]))
    return pairs


def sample_negative_indices(
    vocab_size: int,
    num_samples: int,
    exclude: Optional[Set[int]] = None
) -> List[int]:
    """
    Samples negative token indices uniformly from vocabulary, avoiding excluded tokens.
    """
    if exclude is None:
        exclude = set()

    samples: List[int] = []
    while len(samples) < num_samples:
        candidate = random.randint(0, vocab_size - 1)
        if candidate not in exclude or len(exclude) >= vocab_size:
            samples.append(candidate)
    return samples
