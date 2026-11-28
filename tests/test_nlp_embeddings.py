"""test_nlp_embeddings.py - Unit & Integration Tests for Subphase 5.3.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.3)

Verifies:
1. One-Hot encoding generation, batch matrix, orthogonality, and invalid index validation.
2. Word2Vec CBOW forward pass shapes, configurable dimensions, loss calculation, and backpropagation.
3. Word2Vec Skip-Gram with Negative Sampling training pair extraction, negative sampling,
   differentiable logsigmoid loss, and gradient flow.
4. GloVe co-occurrence matrix symmetric counting, weighting function behavior,
   log-bilinear loss computation, and backpropagation.
5. EmbeddingEvaluator cosine similarity, nearest-neighbor ranking, similarity matrix,
   and safe zero-vector / unknown-word handling.
6. 2D PCA projection coordinates, insufficient vocabulary validation, and plot generation.
"""

from pathlib import Path
import math
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.optim as optim

from nlp.embeddings.one_hot import (
    one_hot_encode,
    batch_one_hot_encode,
    compute_orthogonality,
    demonstrate_one_hot_limitations
)
from nlp.embeddings.word2vec import (
    CBOWModel,
    SkipGramModel,
    create_cbow_dataset,
    create_skipgram_dataset,
    sample_negative_indices
)
from nlp.embeddings.glove_fundamentals import (
    build_cooccurrence_matrix,
    glove_weighting_function,
    GloVeModel,
    extract_glove_dataset
)
from nlp.embeddings.embedding_evaluator import (
    compute_cosine_similarity,
    EmbeddingEvaluator
)
from nlp.embeddings.visualize_embeddings import (
    project_embeddings_pca,
    plot_embedding_space
)


class TestOneHotEncoding:
    """Tests one-hot encoding generation, bounds, and geometric orthogonality."""

    def test_one_hot_vector_generation(self):
        vec = one_hot_encode(index=3, vocab_size=10)
        assert vec.shape == (10,)
        assert vec[3] == 1.0
        assert np.sum(vec) == 1.0

    def test_batch_one_hot_encoding(self):
        indices = [1, 4, 0]
        matrix = batch_one_hot_encode(indices, vocab_size=6)
        assert matrix.shape == (3, 6)
        assert matrix[0, 1] == 1.0
        assert matrix[1, 4] == 1.0
        assert matrix[2, 0] == 1.0

        empty_mat = batch_one_hot_encode([], vocab_size=5)
        assert empty_mat.shape == (0, 5)

    def test_one_hot_invalid_index_handling(self):
        with pytest.raises(ValueError, match="out of bounds"):
            one_hot_encode(index=10, vocab_size=10)

        with pytest.raises(ValueError, match="out of bounds"):
            one_hot_encode(index=-1, vocab_size=10)

        with pytest.raises(ValueError, match="positive"):
            one_hot_encode(index=0, vocab_size=0)

    def test_orthogonality_and_limitations(self):
        vec_a = one_hot_encode(1, vocab_size=5)
        vec_b = one_hot_encode(3, vocab_size=5)

        # Dot product of distinct one-hot vectors is strictly 0.0
        dot_ab = compute_orthogonality(vec_a, vec_b)
        assert dot_ab == 0.0

        # Dot product with itself is 1.0
        dot_aa = compute_orthogonality(vec_a, vec_a)
        assert dot_aa == 1.0

        demo = demonstrate_one_hot_limitations([0, 1, 2], vocab_size=10)
        assert demo["is_mutually_orthogonal"] is True
        assert demo["sparsity_ratio"] > 0.6


class TestWord2VecCBOW:
    """Tests PyTorch CBOW model architecture, forward pass, and backpropagation."""

    def test_cbow_forward_shapes(self):
        vocab_size = 50
        embedding_dim = 16
        batch_size = 4
        context_size = 4

        model = CBOWModel(vocab_size=vocab_size, embedding_dim=embedding_dim)
        # Context indices tensor: (batch_size, context_size)
        contexts = torch.randint(0, vocab_size, (batch_size, context_size))
        logits = model(contexts)

        assert logits.shape == (batch_size, vocab_size)

    def test_cbow_dataset_creation(self):
        token_ids = [5, 12, 18, 22, 30]
        # Window size 1 -> context size 2
        dataset = create_cbow_dataset(token_ids, window_size=1)
        assert len(dataset) == 3

        context_0, target_0 = dataset[0]
        assert context_0 == [5, 18]
        assert target_0 == 12

    def test_cbow_loss_and_gradients(self):
        vocab_size = 20
        embedding_dim = 8
        model = CBOWModel(vocab_size=vocab_size, embedding_dim=embedding_dim)
        optimizer = optim.SGD(model.parameters(), lr=0.1)
        criterion = nn.CrossEntropyLoss()

        contexts = torch.tensor([[1, 2, 4, 5]], dtype=torch.long)
        targets = torch.tensor([3], dtype=torch.long)

        optimizer.zero_grad()
        logits = model(contexts)
        loss = criterion(logits, targets)
        loss.backward()

        assert loss.item() > 0.0
        assert model.embeddings.weight.grad is not None
        assert model.output_layer.weight.grad is not None


class TestWord2VecSkipGram:
    """Tests Skip-Gram architecture with Negative Sampling."""

    def test_skipgram_dataset_and_negative_sampling(self):
        tokens = [1, 2, 3, 4]
        pairs = create_skipgram_dataset(tokens, window_size=1)
        assert len(pairs) > 0
        # Check first token pairs
        assert (1, 2) in pairs

        # Sample negatives
        negs = sample_negative_indices(vocab_size=20, num_samples=3, exclude={1, 2})
        assert len(negs) == 3
        for n in negs:
            assert n not in {1, 2}

    def test_skipgram_forward_loss_and_gradients(self):
        vocab_size = 25
        embedding_dim = 12
        num_negatives = 4
        batch_size = 2

        model = SkipGramModel(vocab_size=vocab_size, embedding_dim=embedding_dim)
        optimizer = optim.SGD(model.parameters(), lr=0.05)

        center_words = torch.tensor([5, 8], dtype=torch.long)
        pos_contexts = torch.tensor([6, 9], dtype=torch.long)
        neg_contexts = torch.randint(0, vocab_size, (batch_size, num_negatives), dtype=torch.long)

        optimizer.zero_grad()
        loss = model(center_words, pos_contexts, neg_contexts)
        loss.backward()

        assert loss.ndim == 0  # scalar
        assert loss.item() > 0.0
        assert model.target_embeddings.weight.grad is not None
        assert model.context_embeddings.weight.grad is not None

    def test_skipgram_invalid_inputs(self):
        model = SkipGramModel(vocab_size=10, embedding_dim=4)
        with pytest.raises(ValueError):
            # center_words must be 1D
            model(torch.zeros((2, 2), dtype=torch.long), torch.zeros(2, dtype=torch.long), torch.zeros((2, 3), dtype=torch.long))


class TestGloVeFundamentals:
    """Tests co-occurrence counting, weighting, and log-bilinear model."""

    def test_cooccurrence_matrix_symmetry(self):
        docs = [
            [1, 2, 3, 2, 1],
            [3, 2, 1]
        ]
        vocab_size = 4
        # Distance weighting False -> simple integer counting
        cooc = build_cooccurrence_matrix(docs, vocab_size=vocab_size, window_size=1, distance_weighting=False)

        assert cooc.shape == (vocab_size, vocab_size)
        # Symmetry check
        np.testing.assert_allclose(cooc, cooc.T)
        # Co-occurrence between 1 and 2 must be positive
        assert cooc[1, 2] > 0.0

    def test_glove_weighting_function(self):
        # f(0) = 0
        assert glove_weighting_function(0.0) == 0.0
        # f(100) = 1.0 (at x_max)
        assert glove_weighting_function(100.0, x_max=100.0) == 1.0
        # f(200) = 1.0 (beyond x_max capped)
        assert glove_weighting_function(200.0, x_max=100.0) == 1.0
        # Array input
        arr = np.array([0.0, 50.0, 150.0])
        weights = glove_weighting_function(arr, x_max=100.0)
        assert weights[0] == 0.0
        assert 0.0 < weights[1] < 1.0
        assert weights[2] == 1.0

    def test_glove_model_loss_and_gradients(self):
        vocab_size = 15
        embedding_dim = 6
        model = GloVeModel(vocab_size=vocab_size, embedding_dim=embedding_dim)
        optimizer = optim.Adam(model.parameters(), lr=0.01)

        i_indices = torch.tensor([1, 3], dtype=torch.long)
        j_indices = torch.tensor([2, 4], dtype=torch.long)
        counts = torch.tensor([4.0, 10.0], dtype=torch.float32)

        optimizer.zero_grad()
        loss = model(i_indices, j_indices, counts)
        loss.backward()

        assert loss.ndim == 0
        assert loss.item() >= 0.0
        assert model.w_embeddings.weight.grad is not None
        assert model.w_tilde_embeddings.weight.grad is not None


class TestEmbeddingEvaluator:
    """Tests cosine similarity, nearest neighbors, and edge cases."""

    def test_cosine_similarity_values(self):
        u = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        v = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        w = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        neg_u = np.array([-1.0, 0.0, 0.0], dtype=np.float32)

        # Identical vectors -> 1.0
        assert abs(compute_cosine_similarity(u, v) - 1.0) < 1e-6
        # Orthogonal vectors -> 0.0
        assert abs(compute_cosine_similarity(u, w) - 0.0) < 1e-6
        # Opposite vectors -> -1.0
        assert abs(compute_cosine_similarity(u, neg_u) - (-1.0)) < 1e-6

    def test_zero_vector_handling(self):
        zero = np.zeros(3, dtype=np.float32)
        v = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        # Must return 0.0 safely without ZeroDivisionError
        assert compute_cosine_similarity(zero, v) == 0.0
        assert compute_cosine_similarity(zero, zero) == 0.0

    def test_nearest_neighbors_lookup(self):
        token_to_idx = {"database": 0, "query": 1, "timeout": 2, "network": 3}
        # Synthetic embeddings
        embeds = np.array([
            [1.0, 0.8],   # database
            [0.9, 0.7],   # query (near database)
            [0.0, 1.0],   # timeout
            [-1.0, 0.0]   # network (far)
        ], dtype=np.float32)

        evaluator = EmbeddingEvaluator(embeds, token_to_idx)
        neighbors = evaluator.find_nearest_neighbors("database", top_k=2)

        assert len(neighbors) == 2
        # Nearest neighbor to "database" should be "query"
        top_neighbor, top_sim = neighbors[0]
        assert top_neighbor == "query"
        assert top_sim > 0.8

    def test_evaluator_unknown_word(self):
        token_to_idx = {"database": 0}
        evaluator = EmbeddingEvaluator(np.ones((1, 2)), token_to_idx)
        with pytest.raises(KeyError):
            evaluator.similarity("database", "unknown_word")


class TestEmbeddingVisualization:
    """Tests 2D PCA projection and plotting."""

    def test_pca_projection_shape(self):
        # 5 samples in 4 dimensions
        data = np.random.randn(5, 4).astype(np.float32)
        projected = project_embeddings_pca(data, n_components=2)
        assert projected.shape == (5, 2)

    def test_pca_insufficient_samples_or_dimensions(self):
        # 1 sample cannot compute 2 components
        with pytest.raises(ValueError, match="Insufficient samples"):
            project_embeddings_pca(np.ones((1, 4)), n_components=2)

        # 1 dimension cannot compute 2 components
        with pytest.raises(ValueError, match="smaller than requested"):
            project_embeddings_pca(np.ones((5, 1)), n_components=2)

    def test_plot_embedding_space_file_generation(self, tmp_path):
        token_to_idx = {"database": 0, "connection": 1, "timeout": 2}
        embeds = np.random.randn(3, 8).astype(np.float32)

        out_file = tmp_path / "test_embedding_plot.png"
        result_path = plot_embedding_space(
            words=["database", "connection", "timeout"],
            embeddings=embeds,
            token_to_idx=token_to_idx,
            output_path=out_file
        )

        assert result_path.exists()
        assert result_path.stat().st_size > 0
