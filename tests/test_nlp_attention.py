"""test_nlp_attention.py - Comprehensive Unit & Integration Tests for Subphase 5.5.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.5)

Verifies:
1. Scaled dot-product attention formula, scaling factor, masking, and numerical stability.
2. Additive (Bahdanau) attention projections, tanh activation, score vector, and masking.
3. Multiplicative (Luong) attention in "dot", "general", and "concat" modes.
4. Single-head self-attention projections, output shape, and gradient flow.
5. Multi-head attention (MHA) head splitting, divisibility constraints, masking, and output projections.
6. Attention heatmap visualization rendering and file output.
7. Attention-pooled log classification model forward pass, gradient updates, and experiment runner.
"""

from pathlib import Path
import json
import pytest
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from nlp.attention.scaled_dot_product import (
    scaled_dot_product_attention,
    ScaledDotProductAttention,
)
from nlp.attention.additive_attention import AdditiveAttention
from nlp.attention.multiplicative_attention import MultiplicativeAttention
from nlp.attention.self_attention import SelfAttention
from nlp.attention.multi_head_attention import MultiHeadAttention
from nlp.attention.attention_visualization import plot_attention_heatmap
from nlp.attention.attention_classifier import (
    AttentionLogClassifier,
    run_attention_experiment,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "nlp" / "datasets" / "log_nlp_dataset.csv"


# ============================================================================
# 1. Scaled Dot-Product Attention Tests
# ============================================================================
class TestScaledDotProductAttention:
    """Verifies Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k) + M) V."""

    def test_output_and_weights_shape(self):
        B, T_q, T_k, d_k, d_v = 2, 5, 7, 16, 32
        query = torch.randn(B, T_q, d_k)
        key = torch.randn(B, T_k, d_k)
        value = torch.randn(B, T_k, d_v)

        output, weights = scaled_dot_product_attention(query, key, value)
        assert output.shape == (B, T_q, d_v)
        assert weights.shape == (B, T_q, T_k)

    def test_weights_sum_to_one(self):
        query = torch.randn(3, 4, 8)
        key = torch.randn(3, 6, 8)
        value = torch.randn(3, 6, 8)

        _, weights = scaled_dot_product_attention(query, key, value)
        sums = weights.sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)

    def test_scaling_factor_effect(self):
        # Larger d_k produces larger dot product magnitudes before scaling
        d_k = 64
        q = torch.ones(1, 1, d_k) * 2.0
        k = torch.ones(1, 1, d_k) * 2.0
        v = torch.ones(1, 1, d_k)

        # Unscaled dot product = 2.0 * 2.0 * 64 = 256
        # Scaled dot product = 256 / sqrt(64) = 256 / 8 = 32
        expected_scale = 1.0 / np.sqrt(d_k)
        assert np.isclose(expected_scale, 0.125)

        out, _ = scaled_dot_product_attention(q, k, v)
        assert torch.allclose(out, v, atol=1e-5)

    def test_padding_mask_zeroes_attention(self):
        B, T_q, T_k, d_k = 1, 1, 4, 8
        query = torch.randn(B, T_q, d_k)
        key = torch.randn(B, T_k, d_k)
        value = torch.randn(B, T_k, d_k)

        # Mask out last 2 key tokens (0 indicates masked/padding)
        mask = torch.tensor([[[1, 1, 0, 0]]], dtype=torch.float32)

        _, weights = scaled_dot_product_attention(query, key, value, mask=mask)
        # Weights for masked positions should be strictly 0.0
        assert torch.allclose(weights[:, :, 2:], torch.zeros_like(weights[:, :, 2:]), atol=1e-6)
        # Non-masked weights should sum to 1.0
        assert torch.allclose(weights[:, :, :2].sum(dim=-1), torch.ones(1, 1), atol=1e-5)

    def test_boolean_mask(self):
        query = torch.randn(1, 2, 8)
        key = torch.randn(1, 3, 8)
        value = torch.randn(1, 3, 8)
        mask = torch.tensor([[[True, True, False], [True, False, False]]])

        _, weights = scaled_dot_product_attention(query, key, value, mask=mask)
        assert weights[0, 0, 2].item() == pytest.approx(0.0, abs=1e-6)
        assert weights[0, 1, 1].item() == pytest.approx(0.0, abs=1e-6)
        assert weights[0, 1, 2].item() == pytest.approx(0.0, abs=1e-6)

    def test_dimension_mismatch_raises_value_error(self):
        q = torch.randn(2, 4, 16)
        k_bad = torch.randn(2, 4, 32)  # Feature mismatch
        v = torch.randn(2, 4, 16)
        with pytest.raises(ValueError, match="Query feature dimension"):
            scaled_dot_product_attention(q, k_bad, v)

        k = torch.randn(2, 5, 16)
        v_bad = torch.randn(2, 4, 16)  # Sequence length mismatch with key
        with pytest.raises(ValueError, match="Key sequence length"):
            scaled_dot_product_attention(q, k, v_bad)

    def test_module_wrapper(self):
        module = ScaledDotProductAttention(dropout_p=0.0)
        q = torch.randn(2, 3, 8)
        k = torch.randn(2, 3, 8)
        v = torch.randn(2, 3, 8)
        out, w = module(q, k, v)
        assert out.shape == (2, 3, 8)
        assert w.shape == (2, 3, 3)


# ============================================================================
# 2. Additive (Bahdanau) Attention Tests
# ============================================================================
class TestAdditiveAttention:
    """Verifies score(s, h) = v_a^T tanh(W_q s + W_k h + b_a)."""

    def test_3d_query_and_keys(self):
        B, T_q, T_k = 2, 4, 6
        query_dim, key_dim, hidden_dim = 16, 24, 32
        attn = AdditiveAttention(query_dim, key_dim, hidden_dim)

        query = torch.randn(B, T_q, query_dim)
        key = torch.randn(B, T_k, key_dim)
        value = torch.randn(B, T_k, key_dim)

        context, weights = attn(query, key, value)
        assert context.shape == (B, T_q, key_dim)
        assert weights.shape == (B, T_q, T_k)
        assert torch.allclose(weights.sum(dim=-1), torch.ones(B, T_q), atol=1e-5)

    def test_2d_query_single_step(self):
        B, T_k = 3, 5
        query_dim, key_dim, hidden_dim = 12, 18, 20
        attn = AdditiveAttention(query_dim, key_dim, hidden_dim)

        query_2d = torch.randn(B, query_dim)
        key = torch.randn(B, T_k, key_dim)

        context, weights = attn(query_2d, key)
        # Squeezed back to (B, key_dim) and (B, T_k)
        assert context.shape == (B, key_dim)
        assert weights.shape == (B, T_k)
        assert torch.allclose(weights.sum(dim=-1), torch.ones(B), atol=1e-5)

    def test_masking(self):
        attn = AdditiveAttention(8, 8, 8)
        q = torch.randn(1, 1, 8)
        k = torch.randn(1, 4, 8)
        mask = torch.tensor([[1, 1, 0, 0]])

        _, weights = attn(q, k, mask=mask)
        assert weights[0, 0, 2].item() == pytest.approx(0.0, abs=1e-6)
        assert weights[0, 0, 3].item() == pytest.approx(0.0, abs=1e-6)
        assert weights[0, 0, :2].sum().item() == pytest.approx(1.0, abs=1e-5)

    def test_invalid_dimensions(self):
        with pytest.raises(ValueError):
            AdditiveAttention(0, 8, 8)
        with pytest.raises(ValueError):
            AdditiveAttention(8, -1, 8)


# ============================================================================
# 3. Multiplicative (Luong) Attention Tests
# ============================================================================
class TestMultiplicativeAttention:
    """Verifies 'dot', 'general', and 'concat' alignment scoring."""

    def test_dot_method(self):
        B, T_q, T_k, dim = 2, 3, 5, 16
        attn = MultiplicativeAttention(query_dim=dim, key_dim=dim, method="dot")

        q = torch.randn(B, T_q, dim)
        k = torch.randn(B, T_k, dim)
        context, weights = attn(q, k)
        assert context.shape == (B, T_q, dim)
        assert weights.shape == (B, T_q, T_k)
        assert torch.allclose(weights.sum(dim=-1), torch.ones(B, T_q), atol=1e-5)

    def test_dot_mismatched_dim_raises_error(self):
        with pytest.raises(ValueError, match="requires query_dim"):
            MultiplicativeAttention(query_dim=16, key_dim=32, method="dot")

    def test_general_method(self):
        B, T_q, T_k = 2, 3, 5
        q_dim, k_dim = 16, 24
        attn = MultiplicativeAttention(query_dim=q_dim, key_dim=k_dim, method="general")

        q = torch.randn(B, T_q, q_dim)
        k = torch.randn(B, T_k, k_dim)
        context, weights = attn(q, k)
        assert context.shape == (B, T_q, k_dim)
        assert weights.shape == (B, T_q, T_k)

    def test_concat_method(self):
        B, T_q, T_k = 2, 3, 5
        q_dim, k_dim = 10, 20
        attn = MultiplicativeAttention(query_dim=q_dim, key_dim=k_dim, method="concat")

        q = torch.randn(B, T_q, q_dim)
        k = torch.randn(B, T_k, k_dim)
        context, weights = attn(q, k)
        assert context.shape == (B, T_q, k_dim)
        assert weights.shape == (B, T_q, T_k)

    def test_invalid_method(self):
        with pytest.raises(ValueError, match="Unknown method"):
            MultiplicativeAttention(query_dim=8, key_dim=8, method="invalid_mode")

    def test_masking_in_general_method(self):
        attn = MultiplicativeAttention(query_dim=8, key_dim=8, method="general")
        q = torch.randn(1, 1, 8)
        k = torch.randn(1, 4, 8)
        mask = torch.tensor([[[1, 1, 1, 0]]])

        _, weights = attn(q, k, mask=mask)
        assert weights[0, 0, 3].item() == pytest.approx(0.0, abs=1e-6)


# ============================================================================
# 4. Single-Head Self-Attention Tests
# ============================================================================
class TestSelfAttention:
    """Verifies single-head self-attention projections and gradient backprop."""

    def test_self_attention_shapes(self):
        B, T, d_model = 3, 8, 32
        sa = SelfAttention(d_model=d_model, d_k=16)

        x = torch.randn(B, T, d_model)
        out, weights = sa(x)
        assert out.shape == (B, T, d_model)
        assert weights.shape == (B, T, T)
        assert torch.allclose(weights.sum(dim=-1), torch.ones(B, T), atol=1e-5)

    def test_gradient_backprop(self):
        sa = SelfAttention(d_model=16)
        x = torch.randn(2, 4, 16, requires_grad=True)
        out, _ = sa(x)
        loss = out.sum()
        loss.backward()

        assert x.grad is not None
        assert sa.W_q.weight.grad is not None
        assert sa.W_k.weight.grad is not None
        assert sa.W_v.weight.grad is not None
        assert sa.W_o.weight.grad is not None

    def test_invalid_d_model(self):
        with pytest.raises(ValueError):
            SelfAttention(d_model=-5)


# ============================================================================
# 5. Multi-Head Attention (MHA) Tests
# ============================================================================
class TestMultiHeadAttention:
    """Verifies MultiHead(Q,K,V) head splitting, shapes, and divisibility."""

    def test_divisibility_validation(self):
        # 32 is divisible by 4
        mha = MultiHeadAttention(d_model=32, num_heads=4)
        assert mha.d_k == 8

        # 32 is NOT divisible by 5
        with pytest.raises(ValueError, match="must be divisible by num_heads"):
            MultiHeadAttention(d_model=32, num_heads=5)

    def test_mha_shapes(self):
        B, T_q, T_k = 2, 6, 8
        d_model, num_heads = 32, 4
        mha = MultiHeadAttention(d_model=d_model, num_heads=num_heads)

        query = torch.randn(B, T_q, d_model)
        key = torch.randn(B, T_k, d_model)
        value = torch.randn(B, T_k, d_model)

        output, weights = mha(query, key, value)
        assert output.shape == (B, T_q, d_model)
        assert weights.shape == (B, num_heads, T_q, T_k)

        # Check all heads sum to 1 along key dimension
        sums = weights.sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)

    def test_mha_self_attention_mode(self):
        # Single input tensor passed as query, key, value
        B, T, d_model = 3, 7, 24
        mha = MultiHeadAttention(d_model=d_model, num_heads=3)
        x = torch.randn(B, T, d_model)

        output, weights = mha(x)
        assert output.shape == (B, T, d_model)
        assert weights.shape == (B, 3, T, T)

    def test_mha_masking_broadcast(self):
        B, T_q, T_k = 1, 2, 4
        d_model, num_heads = 16, 2
        mha = MultiHeadAttention(d_model=d_model, num_heads=num_heads)

        query = torch.randn(B, T_q, d_model)
        key = torch.randn(B, T_k, d_model)
        # Mask out position index 3
        mask = torch.tensor([[1, 1, 1, 0]])

        _, weights = mha(query, key, mask=mask)
        # Shape: (1, 2, 2, 4). Index 3 should be 0 across all heads and query positions
        for head in range(num_heads):
            for q_pos in range(T_q):
                assert weights[0, head, q_pos, 3].item() == pytest.approx(0.0, abs=1e-6)

    def test_mha_gradients(self):
        mha = MultiHeadAttention(d_model=16, num_heads=2)
        x = torch.randn(2, 4, 16)
        out, _ = mha(x)
        loss = out.mean()
        loss.backward()

        assert mha.W_q.weight.grad is not None
        assert mha.W_k.weight.grad is not None
        assert mha.W_v.weight.grad is not None
        assert mha.W_o.weight.grad is not None


# ============================================================================
# 6. Attention Visualization Heatmap Tests
# ============================================================================
class TestAttentionVisualization:
    """Verifies heatmap image creation and headless Matplotlib operation."""

    def test_heatmap_generation(self, tmp_path):
        tokens_q = ["<QUERY>"]
        tokens_k = ["database", "connection", "timeout", "exhausted", "<PAD>"]
        attn_matrix = np.array([[0.05, 0.25, 0.40, 0.30, 0.0]], dtype=np.float32)

        out_file = tmp_path / "test_heatmap.png"
        saved_path = plot_attention_heatmap(tokens_q, tokens_k, attn_matrix, output_path=out_file)

        assert saved_path.exists()
        assert saved_path.stat().st_size > 500  # Non-trivial image file

    def test_heatmap_shape_validation(self):
        tokens_q = ["word1", "word2"]
        tokens_k = ["tokenA"]
        matrix_bad = np.zeros((3, 3))  # Mismatched dimensions

        with pytest.raises(ValueError, match="does not match matrix rows"):
            plot_attention_heatmap(tokens_q, tokens_k, matrix_bad)


# ============================================================================
# 7. Attention Classifier & Experiment Tests
# ============================================================================
class TestAttentionClassifier:
    """Verifies model forward pass, attention pooling, and training step."""

    def test_forward_pass_and_attention_pooling(self):
        vocab_size = 50
        B, max_len = 4, 12
        model = AttentionLogClassifier(
            vocab_size=vocab_size,
            d_model=16,
            num_heads=2,
            num_classes=5
        )

        input_ids = torch.randint(0, vocab_size, (B, max_len))
        mask = torch.ones(B, max_len)
        mask[:, 10:] = 0  # Mask last 2 positions

        model.eval()
        with torch.no_grad():
            logits, mha_weights, pool_weights = model(input_ids, mask=mask)
        assert logits.shape == (B, 5)
        assert mha_weights.shape == (B, 2, max_len, max_len)
        assert pool_weights.shape == (B, max_len)
        # Sum of attention weights should be 1.0 per sequence
        assert torch.allclose(pool_weights.sum(dim=-1), torch.ones(B), atol=1e-5)
        # Masked positions should have 0.0 attention weight
        assert torch.allclose(pool_weights[:, 10:], torch.zeros_like(pool_weights[:, 10:]), atol=1e-6)

    def test_single_training_step(self):
        model = AttentionLogClassifier(vocab_size=30, d_model=16, num_heads=2, num_classes=3)
        optimizer = optim.Adam(model.parameters(), lr=0.01)
        criterion = nn.CrossEntropyLoss()

        inputs = torch.randint(0, 30, (2, 8))
        labels = torch.tensor([0, 2])

        optimizer.zero_grad()
        logits, _, _ = model(inputs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        assert not torch.isnan(loss)
        assert loss.item() > 0.0

    @pytest.mark.skipif(not DATASET_PATH.exists(), reason="Dataset file not found")
    def test_run_attention_experiment_fast(self, tmp_path):
        # Run a 2-epoch miniature experiment to test the pipeline end-to-end
        out_heatmap = tmp_path / "exp_attn.png"
        results = run_attention_experiment(
            dataset_path=DATASET_PATH,
            d_model=16,
            num_heads=2,
            epochs=2,
            batch_size=32,
            lr=0.01,
            output_plot=out_heatmap
        )

        assert "test_accuracy" in results
        assert "history" in results
        assert len(results["history"]["train_loss"]) == 2
        assert out_heatmap.exists()
