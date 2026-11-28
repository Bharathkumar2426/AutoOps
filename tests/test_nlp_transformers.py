"""test_nlp_transformers.py - Comprehensive Unit & Integration Tests for Subphase 5.6.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.6)

Verifies:
1. Sinusoidal Positional Encoding (formulas, even/odd dimensions, shapes, max_len limits).
2. Position-wise Feed-Forward Network (shapes, ReLU/GELU activations, gradients).
3. Transformer Encoder Layer and Stack (shapes, MHA integration, padding masks, divisibility).
4. Transformer Decoder Layer and Stack (causal masks, cross-attention shapes, masking).
5. Complete Transformer Model (end-to-end forward pass, variable length, loss backprop, encode/decode).
6. Educational Seq2Seq Experiment (splitting, training step, metric calculation, JSON serialization).
"""

from pathlib import Path
import json
import pytest
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from nlp.transformers.positional_encoding import (
    PositionalEncoding,
    sinusoidal_positional_encoding,
)
from nlp.transformers.feed_forward import PositionwiseFeedForward
from nlp.transformers.encoder import (
    TransformerEncoderLayer,
    TransformerEncoder,
)
from nlp.transformers.decoder import (
    TransformerDecoderLayer,
    TransformerDecoder,
    generate_causal_mask,
)
from nlp.transformers.transformer_model import (
    TransformerModel,
    create_padding_mask,
    create_target_mask,
)
from nlp.transformers.transformer_experiment import (
    run_transformer_experiment,
    build_seq2seq_vocabularies,
    prepare_batches,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "nlp" / "datasets" / "log_nlp_dataset.csv"


# ============================================================================
# 1. Positional Encoding Tests
# ============================================================================
class TestPositionalEncoding:
    """Verifies sinusoidal positional encoding properties and formulas."""

    def test_sinusoidal_values_at_pos_zero(self):
        # At pos=0: sin(0) = 0 for even indices, cos(0) = 1 for odd indices
        pe = sinusoidal_positional_encoding(max_len=10, d_model=16)
        assert pe.shape == (10, 16)
        # Even indices at pos 0 should be 0.0
        assert torch.allclose(pe[0, 0::2], torch.zeros(8), atol=1e-6)
        # Odd indices at pos 0 should be 1.0
        assert torch.allclose(pe[0, 1::2], torch.ones(8), atol=1e-6)

    def test_even_and_odd_d_model(self):
        # Even dimension
        pe_even = sinusoidal_positional_encoding(max_len=12, d_model=32)
        assert pe_even.shape == (12, 32)
        assert not torch.isnan(pe_even).any()

        # Odd dimension (e.g. 17)
        pe_odd = sinusoidal_positional_encoding(max_len=12, d_model=17)
        assert pe_odd.shape == (12, 17)
        assert not torch.isnan(pe_odd).any()

    def test_positional_encoding_module_forward_shape(self):
        B, seq_len, d_model = 2, 8, 16
        pe_mod = PositionalEncoding(d_model=d_model, max_len=32, dropout_p=0.0)

        x = torch.zeros(B, seq_len, d_model)
        out = pe_mod(x)
        assert out.shape == (B, seq_len, d_model)
        # Since x is all zeros, output should match positional encoding directly
        expected_pe = sinusoidal_positional_encoding(max_len=32, d_model=d_model)[:seq_len]
        assert torch.allclose(out[0], expected_pe, atol=1e-5)
        assert torch.allclose(out[1], expected_pe, atol=1e-5)

    def test_deterministic_behavior(self):
        pe1 = sinusoidal_positional_encoding(max_len=20, d_model=16)
        pe2 = sinusoidal_positional_encoding(max_len=20, d_model=16)
        assert torch.equal(pe1, pe2)

    def test_max_len_exceeded_raises_error(self):
        pe_mod = PositionalEncoding(d_model=16, max_len=10)
        x_too_long = torch.randn(1, 15, 16)
        with pytest.raises(ValueError, match="exceeds configured max_len"):
            pe_mod(x_too_long)

    def test_invalid_dimension_raises_error(self):
        pe_mod = PositionalEncoding(d_model=16, max_len=10)
        x_bad_dim = torch.randn(1, 5, 32)
        with pytest.raises(ValueError, match="must match d_model"):
            pe_mod(x_bad_dim)


# ============================================================================
# 2. Position-wise Feed-Forward Network Tests
# ============================================================================
class TestPositionwiseFeedForward:
    """Verifies FFN(x) = activation(xW1 + b1)W2 + b2."""

    def test_ffn_output_shape(self):
        B, seq_len, d_model, d_ff = 3, 7, 16, 64
        ffn = PositionwiseFeedForward(d_model=d_model, d_ff=d_ff, activation="relu")

        x = torch.randn(B, seq_len, d_model)
        out = ffn(x)
        assert out.shape == (B, seq_len, d_model)

    def test_gelu_activation(self):
        ffn = PositionwiseFeedForward(d_model=8, d_ff=16, activation="gelu")
        x = torch.randn(2, 4, 8)
        out = ffn(x)
        assert out.shape == (2, 4, 8)
        assert not torch.isnan(out).any()

    def test_gradient_propagation(self):
        ffn = PositionwiseFeedForward(d_model=8, d_ff=16)
        x = torch.randn(2, 3, 8, requires_grad=True)
        out = ffn(x)
        loss = out.sum()
        loss.backward()

        assert x.grad is not None
        assert ffn.linear1.weight.grad is not None
        assert ffn.linear2.weight.grad is not None

    def test_invalid_activation_raises_error(self):
        with pytest.raises(ValueError, match="Unsupported activation"):
            PositionwiseFeedForward(d_model=8, d_ff=16, activation="sigmoid")


# ============================================================================
# 3. Transformer Encoder Tests
# ============================================================================
class TestTransformerEncoder:
    """Verifies Encoder layer and stack with multi-head attention and masking."""

    def test_encoder_layer_shapes(self):
        B, seq_len, d_model = 2, 6, 16
        layer = TransformerEncoderLayer(d_model=d_model, num_heads=2, d_ff=32)

        x = torch.randn(B, seq_len, d_model)
        out, attn_weights = layer(x)

        assert out.shape == (B, seq_len, d_model)
        assert attn_weights.shape == (B, 2, seq_len, seq_len)

    def test_encoder_divisibility_validation(self):
        with pytest.raises(ValueError, match="must be divisible"):
            TransformerEncoderLayer(d_model=16, num_heads=3, d_ff=32)

    def test_encoder_stack_num_layers(self):
        B, seq_len, d_model = 2, 5, 16
        num_layers = 3
        encoder = TransformerEncoder(
            num_layers=num_layers,
            d_model=d_model,
            num_heads=2,
            d_ff=32
        )

        x = torch.randn(B, seq_len, d_model)
        out, all_weights = encoder(x)

        assert out.shape == (B, seq_len, d_model)
        assert len(all_weights) == num_layers
        assert all_weights[0].shape == (B, 2, seq_len, seq_len)

    def test_encoder_padding_mask(self):
        B, seq_len, d_model = 1, 4, 8
        layer = TransformerEncoderLayer(d_model=d_model, num_heads=2, d_ff=16)

        x = torch.randn(B, seq_len, d_model)
        # Position 3 is padding (0)
        mask = torch.tensor([[1, 1, 1, 0]], dtype=torch.float32)

        _, attn_weights = layer(x, mask=mask)
        # Attention to position 3 should be 0 across all heads and queries
        assert torch.allclose(attn_weights[0, :, :, 3], torch.zeros(2, seq_len), atol=1e-6)


# ============================================================================
# 4. Transformer Decoder Tests
# ============================================================================
class TestTransformerDecoder:
    """Verifies Decoder layer, causal mask, cross-attention, and stack."""

    def test_generate_causal_mask(self):
        mask = generate_causal_mask(seq_len=4)
        assert mask.shape == (4, 4)
        # Expected lower triangular:
        # [[1, 0, 0, 0],
        #  [1, 1, 0, 0],
        #  [1, 1, 1, 0],
        #  [1, 1, 1, 1]]
        expected = torch.tensor([
            [True, False, False, False],
            [True, True, False, False],
            [True, True, True, False],
            [True, True, True, True],
        ])
        assert torch.equal(mask, expected)

    def test_decoder_layer_shapes(self):
        B, tgt_len, src_len, d_model = 2, 5, 7, 16
        layer = TransformerDecoderLayer(d_model=d_model, num_heads=2, d_ff=32)

        tgt = torch.randn(B, tgt_len, d_model)
        memory = torch.randn(B, src_len, d_model)

        out, self_attn, cross_attn = layer(tgt, memory=memory)
        assert out.shape == (B, tgt_len, d_model)
        assert self_attn.shape == (B, 2, tgt_len, tgt_len)
        assert cross_attn.shape == (B, 2, tgt_len, src_len)

    def test_decoder_causal_masking_effect(self):
        B, tgt_len, src_len, d_model = 1, 4, 4, 8
        layer = TransformerDecoderLayer(d_model=d_model, num_heads=1, d_ff=16)

        tgt = torch.randn(B, tgt_len, d_model)
        memory = torch.randn(B, src_len, d_model)
        causal_mask = generate_causal_mask(tgt_len)

        _, self_attn, _ = layer(tgt, memory=memory, tgt_mask=causal_mask)
        # Future positions should have 0.0 attention weight
        # At step 0, token 0 cannot attend to tokens 1, 2, 3
        assert torch.allclose(self_attn[0, 0, 0, 1:], torch.zeros(3), atol=1e-6)
        # At step 1, token 1 cannot attend to tokens 2, 3
        assert torch.allclose(self_attn[0, 0, 1, 2:], torch.zeros(2), atol=1e-6)

    def test_decoder_cross_attention_memory_mask(self):
        B, tgt_len, src_len, d_model = 1, 3, 5, 8
        layer = TransformerDecoderLayer(d_model=d_model, num_heads=1, d_ff=16)

        tgt = torch.randn(B, tgt_len, d_model)
        memory = torch.randn(B, src_len, d_model)
        # Mask out memory position 4
        mem_mask = torch.tensor([[1, 1, 1, 1, 0]], dtype=torch.float32)

        _, _, cross_attn = layer(tgt, memory=memory, memory_mask=mem_mask)
        # Cross-attention to memory position 4 should be strictly 0.0
        assert torch.allclose(cross_attn[0, 0, :, 4], torch.zeros(tgt_len), atol=1e-6)


# ============================================================================
# 5. Complete Transformer Model Tests
# ============================================================================
class TestCompleteTransformerModel:
    """Verifies end-to-end Seq2Seq Transformer model."""

    def test_forward_pass_logits_shape(self):
        src_vocab_size = 50
        tgt_vocab_size = 60
        B, src_len, tgt_len = 2, 10, 8
        d_model = 16

        model = TransformerModel(
            src_vocab_size=src_vocab_size,
            tgt_vocab_size=tgt_vocab_size,
            d_model=d_model,
            num_heads=2,
            num_encoder_layers=1,
            num_decoder_layers=1,
            d_ff=32
        )

        src = torch.randint(1, src_vocab_size, (B, src_len))
        tgt = torch.randint(1, tgt_vocab_size, (B, tgt_len))

        logits, attentions = model(src, tgt)
        assert logits.shape == (B, tgt_len, tgt_vocab_size)
        assert "encoder_self_attention" in attentions
        assert "decoder_self_attention" in attentions
        assert "decoder_cross_attention" in attentions

    def test_encode_and_decode_methods(self):
        model = TransformerModel(
            src_vocab_size=20,
            tgt_vocab_size=20,
            d_model=16,
            num_heads=2,
            num_encoder_layers=1,
            num_decoder_layers=1,
            d_ff=32
        )

        src = torch.randint(1, 20, (1, 5))
        tgt = torch.randint(1, 20, (1, 3))

        memory, enc_attn = model.encode(src)
        assert memory.shape == (1, 5, 16)
        assert len(enc_attn) == 1

        dec_out, dec_self, dec_cross = model.decode(tgt, memory=memory)
        assert dec_out.shape == (1, 3, 16)
        assert len(dec_self) == 1
        assert len(dec_cross) == 1

        logits = model.output_projection(dec_out)
        assert logits.shape == (1, 3, 20)

    def test_end_to_end_gradient_propagation(self):
        model = TransformerModel(
            src_vocab_size=30,
            tgt_vocab_size=30,
            d_model=16,
            num_heads=2,
            num_encoder_layers=1,
            num_decoder_layers=1,
            d_ff=32
        )
        optimizer = optim.Adam(model.parameters(), lr=0.01)
        criterion = nn.CrossEntropyLoss()

        src = torch.randint(1, 30, (2, 6))
        tgt_in = torch.randint(1, 30, (2, 5))
        tgt_out = torch.randint(1, 30, (2, 5))

        optimizer.zero_grad()
        logits, _ = model(src, tgt_in)
        loss = criterion(logits.view(-1, 30), tgt_out.view(-1))
        loss.backward()
        optimizer.step()

        assert not torch.isnan(loss)
        assert loss.item() > 0.0
        assert model.output_projection.weight.grad is not None
        assert model.src_embedding.weight.grad is not None


# ============================================================================
# 6. Educational Experiment Tests
# ============================================================================
class TestTransformerExperiment:
    """Verifies seq2seq pipeline, training loop, and serialization."""

    def test_build_seq2seq_vocabularies(self):
        src_texts = ["Error 404 not found", "Database timeout after 1000ms"]
        tgt_texts = ["error <NUM> not found", "database timeout after <DURATION>"]

        src_vocab, tgt_vocab, tokenizer = build_seq2seq_vocabularies(src_texts, tgt_texts)
        assert len(src_vocab) > 0
        assert len(tgt_vocab) > 0
        assert "<bos>" in tgt_vocab
        assert "<eos>" in tgt_vocab

    def test_prepare_batches_teacher_forcing(self):
        src_ids = [[1, 2, 3], [4, 5]]
        tgt_ids = [[10, 11], [12, 13, 14]]
        batches = prepare_batches(
            src_ids, tgt_ids,
            pad_idx=0, sos_idx=2, eos_idx=3,
            batch_size=2
        )
        assert len(batches) == 1
        src_t, tgt_in, tgt_out = batches[0]
        assert src_t.shape == (2, 3)
        # tgt_in should start with sos_idx (2)
        assert tgt_in[0, 0].item() == 2
        assert tgt_in[1, 0].item() == 2
        # tgt_in and tgt_out should have matching sequence length
        assert tgt_in.shape == tgt_out.shape

    @pytest.mark.skipif(not DATASET_PATH.exists(), reason="Dataset file not found")
    def test_run_transformer_experiment_mini(self, tmp_path):
        # 1-epoch mini run to test the complete pipeline end-to-end
        out_report = tmp_path / "exp_report.json"
        report = run_transformer_experiment(
            dataset_path=DATASET_PATH,
            output_dir=tmp_path,
            d_model=16,
            num_heads=2,
            num_encoder_layers=1,
            num_decoder_layers=1,
            d_ff=32,
            epochs=1,
            batch_size=64
        )

        assert "metadata" in report
        assert "evaluation" in report
        assert "sample_prediction" in report
        assert (tmp_path / "transformer_experiment.json").exists()
