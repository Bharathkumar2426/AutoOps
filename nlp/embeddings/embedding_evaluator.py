"""embedding_evaluator.py - Cosine Similarity, Nearest Neighbors, and Geometric Metrics.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.3)

Provides quantitative evaluation tools for dense word embeddings:
1. Cosine similarity calculation with zero-vector safeguarding.
2. Top-k nearest-neighbor lookup across vocabulary.
3. Pairwise similarity matrix computation.
4. Input validation: vector dimension matching and out-of-vocabulary handling.

Educational Notice:
Embeddings trained on small corpora (such as the 250-row educational dataset)
demonstrate mathematical algorithms and geometric mechanics, but do not provide
reliable real-world semantic relationships. Evaluations report actual numerical
similarity scores without asserting arbitrary correctness thresholds.
"""

from typing import List, Tuple, Dict, Optional, Any, Union
import numpy as np
import torch


def compute_cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Computes cosine similarity between two 1D NumPy vectors:
    cos(u, v) = (u . v) / (||u|| * ||v||)

    Safe against zero-vectors: returns 0.0 if either vector has zero magnitude.
    """
    if vec_a.shape != vec_b.shape:
        raise ValueError(f"Vector dimensions must match, got {vec_a.shape} vs {vec_b.shape}")

    dot_product = float(np.dot(vec_a, vec_b))
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    sim = dot_product / (norm_a * norm_b)
    # Clamp to [-1.0, 1.0] to prevent floating point inaccuracies
    return float(np.clip(sim, -1.0, 1.0))


class EmbeddingEvaluator:
    """
    Evaluator for dense word embedding spaces.
    """

    def __init__(
        self,
        embeddings: Union[np.ndarray, torch.Tensor],
        token_to_idx: Dict[str, int]
    ):
        if isinstance(embeddings, torch.Tensor):
            self.embeddings = embeddings.detach().cpu().numpy().astype(np.float32)
        else:
            self.embeddings = np.asarray(embeddings, dtype=np.float32)

        if self.embeddings.ndim != 2:
            raise ValueError(f"embeddings must be 2D (vocab_size, embedding_dim), got {self.embeddings.shape}")

        self.token_to_idx = dict(token_to_idx)
        self.idx_to_token = {idx: tok for tok, idx in self.token_to_idx.items()}
        self.vocab_size, self.embedding_dim = self.embeddings.shape

        # Precompute normalized embeddings for fast matrix cosine similarity
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        # Safe divide
        norms[norms == 0.0] = 1.0
        self.normalized_embeddings = self.embeddings / norms

    def get_vector(self, word: str) -> np.ndarray:
        """Retrieves embedding vector for a word."""
        if word not in self.token_to_idx:
            raise KeyError(f"Word '{word}' is not in the evaluator vocabulary.")
        idx = self.token_to_idx[word]
        if idx >= self.vocab_size:
            raise IndexError(f"Token index {idx} exceeds embedding matrix size {self.vocab_size}")
        return self.embeddings[idx]

    def similarity(self, word_a: str, word_b: str) -> float:
        """Calculates cosine similarity between two vocabulary words."""
        vec_a = self.get_vector(word_a)
        vec_b = self.get_vector(word_b)
        return compute_cosine_similarity(vec_a, vec_b)

    def find_nearest_neighbors(
        self,
        query: Union[str, np.ndarray],
        top_k: int = 5
    ) -> List[Tuple[str, float]]:
        """
        Finds the top-k nearest neighbors by cosine similarity.
        """
        if isinstance(query, str):
            if query not in self.token_to_idx:
                raise KeyError(f"Word '{query}' is not in the evaluator vocabulary.")
            query_idx = self.token_to_idx[query]
            query_vec = self.normalized_embeddings[query_idx]
            exclude_idx: Optional[int] = query_idx
        elif isinstance(query, (np.ndarray, torch.Tensor)):
            if isinstance(query, torch.Tensor):
                query = query.detach().cpu().numpy()
            query = np.asarray(query, dtype=np.float32).flatten()
            if query.shape[0] != self.embedding_dim:
                raise ValueError(f"Query vector dimension {query.shape[0]} != embedding_dim {self.embedding_dim}")
            norm = np.linalg.norm(query)
            query_vec = query / norm if norm > 0.0 else query
            exclude_idx = None
        else:
            raise TypeError(f"query must be str or np.ndarray, got {type(query)}")

        # Dot product with all normalized vectors computes cosine similarity
        similarities = np.dot(self.normalized_embeddings, query_vec)

        # Sort descending
        ranked_indices = np.argsort(-similarities)

        results: List[Tuple[str, float]] = []
        for idx in ranked_indices:
            idx = int(idx)
            if exclude_idx is not None and idx == exclude_idx:
                continue
            token = self.idx_to_token.get(idx, f"<token_{idx}>")
            results.append((token, float(similarities[idx])))
            if len(results) >= top_k:
                break

        return results

    def compute_similarity_matrix(self, words: List[str]) -> np.ndarray:
        """
        Computes pairwise cosine similarity matrix for a list of words.
        """
        n_words = len(words)
        matrix = np.zeros((n_words, n_words), dtype=np.float32)

        vectors = []
        for w in words:
            if w in self.token_to_idx:
                vectors.append(self.normalized_embeddings[self.token_to_idx[w]])
            else:
                vectors.append(np.zeros(self.embedding_dim, dtype=np.float32))

        vec_array = np.vstack(vectors)
        matrix = np.dot(vec_array, vec_array.T)
        return matrix
