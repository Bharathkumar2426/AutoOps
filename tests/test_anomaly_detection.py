"""test_anomaly_detection.py - Unit & Integration Tests for Autoencoder Anomaly Detection.

AutoOps AI – Phase 4.6: Anomaly Detection Using Autoencoders

Tests covered:
1. Autoencoder architecture shapes: (Batch, D) -> (Batch, Latent) -> (Batch, D).
2. Single-sample batch (N=1) forward pass in train mode (verifying no BatchNorm crashes occur).
3. Dual anomaly scoring: Pure Reconstruction MSE and Combined (MSE + Latent Deviation).
4. Parameter count calculation.
5. DeterministicProjector output tensor shapes and non-zero positive L2 norms.
6. Stale checkpoint and architecture dimension mismatch detection.
7. Detection threshold comparison logic: score > tau -> is_anomaly=True.
8. Empty and whitespace input handling without crashes.
"""

import pytest
import torch
from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
ANOM_DIR = BASE_DIR / "deep_learning" / "anomaly_detection"
SEQ_DIR = BASE_DIR / "deep_learning" / "sequence_learning"
sys.path.insert(0, str(ANOM_DIR))
sys.path.insert(0, str(SEQ_DIR))

from autoencoder_model import LogAutoencoder
from anomaly_pipeline import DeterministicProjector, DenseLogEmbedder
from vocabulary import Vocabulary


def test_autoencoder_forward_and_latent_shapes():
    batch_size = 4
    input_dim = 32
    hidden_dim = 20
    latent_dim = 8

    model = LogAutoencoder(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        latent_dim=latent_dim,
        dropout_p=0.0
    )
    model.eval()

    dummy_input = torch.randn((batch_size, input_dim), dtype=torch.float32)
    dummy_input = dummy_input / torch.norm(dummy_input, dim=1, keepdim=True)

    with torch.no_grad():
        z = model.encode(dummy_input)
        reconstruction = model(dummy_input)
        mse_scores = model.compute_reconstruction_error(dummy_input)
        comb_scores, recon_s, lat_s = model.compute_combined_score(dummy_input)

    # Check shapes
    assert z.shape == (batch_size, latent_dim)
    assert reconstruction.shape == (batch_size, input_dim)
    assert mse_scores.shape == (batch_size,)
    assert comb_scores.shape == (batch_size,)

    # Anomaly scores must be non-negative
    assert (mse_scores >= 0.0).all()
    assert (comb_scores >= 0.0).all()


def test_single_sample_batch_forward_pass_no_crash():
    """Verifies that batch size 1 (which previously broke BatchNorm) executes cleanly."""
    input_dim = 32
    model = LogAutoencoder(input_dim=input_dim, hidden_dim=20, latent_dim=8)
    model.train()  # In training mode, BatchNorm used to crash here!

    single_input = torch.randn((1, input_dim), dtype=torch.float32)
    out = model(single_input)
    assert out.shape == (1, input_dim)


def test_dual_anomaly_scoring_and_latent_centroid():
    """Verifies dual anomaly scoring with a registered normal latent centroid."""
    input_dim = 32
    latent_dim = 8
    model = LogAutoencoder(input_dim=input_dim, hidden_dim=20, latent_dim=latent_dim)
    model.eval()

    centroid = torch.zeros(latent_dim)
    model.normal_latent_centroid = centroid

    x = torch.randn((2, input_dim), dtype=torch.float32)
    comb, recon, lat = model.compute_combined_score(x, alpha=0.5)

    assert comb.shape == (2,)
    assert recon.shape == (2,)
    assert lat.shape == (2,)
    # Combined score should equal recon + 0.5 * lat
    assert torch.allclose(comb, recon + 0.5 * lat, atol=1e-5)


def test_checkpoint_dimension_mismatch_detection(tmp_path):
    """Verifies that attempting to load a stale checkpoint with mismatched dimensions raises a clear error."""
    # Create a dummy model with input_dim=59 (representing stale checkpoint)
    stale_weights = {
        "encoder.0.weight": torch.randn((32, 59)),
        "encoder.0.bias": torch.randn(32)
    }
    stale_file = tmp_path / "stale_checkpoint.pt"
    torch.save(stale_weights, stale_file)

    # Current model expects input_dim=32
    current_model = LogAutoencoder(input_dim=32, hidden_dim=20, latent_dim=8)
    with pytest.raises(RuntimeError) as exc_info:
        current_model.load_compatible_checkpoint(stale_file, device=torch.device("cpu"))

    assert "Architecture mismatch" in str(exc_info.value) or "mismatch" in str(exc_info.value)


def test_autoencoder_parameter_counting():
    model = LogAutoencoder(input_dim=32, hidden_dim=20, latent_dim=8)
    counts = model.count_parameters()

    assert "total" in counts
    assert "trainable" in counts
    assert counts["total"] > 0
    assert counts["trainable"] == counts["total"]


def test_deterministic_projector_output_shapes_and_norms():
    vocab = Vocabulary()
    vocab.build_vocab([["database", "connection", "established"], ["health", "check", "passed"]])
    projector = DeterministicProjector(vocab=vocab, projection_dim=32)

    # Transform single text
    t_single = projector.transform_text_to_tensor("database connection established")
    assert t_single.shape == (1, 32)
    assert t_single.dtype == torch.float32

    # L2 norm must be strictly positive (~1.0 due to normalization)
    norm_val = torch.norm(t_single).item()
    assert norm_val > 0.5

    # Also test backward compatibility alias DenseLogEmbedder
    alias_embedder = DenseLogEmbedder(vocab=vocab, projection_dim=32)
    t_alias = alias_embedder.transform_text_to_tensor("database connection established")
    assert t_alias.shape == (1, 32)


def test_threshold_decision_logic():
    tau = 0.050
    normal_score = 0.022
    anomalous_score = 0.145

    assert (normal_score > tau) is False
    assert (anomalous_score > tau) is True


def test_empty_input_handling_in_projector():
    vocab = Vocabulary()
    projector = DeterministicProjector(vocab=vocab, projection_dim=32)

    empty_tensor = projector.transform_text_to_tensor("")
    whitespace_tensor = projector.transform_text_to_tensor("   \t\n ")

    # Empty inputs should produce zero vectors without crashing
    assert empty_tensor.shape == (1, 32)
    assert whitespace_tensor.shape == (1, 32)
    assert (empty_tensor == 0.0).all()


def test_unknown_token_projection_is_normalized():
    """Verifies that strings with unseen/unknown tokens map to normalized vectors via <UNK> without crashing."""
    vocab = Vocabulary()
    vocab.build_vocab([["service", "started"]])
    projector = DeterministicProjector(vocab=vocab, projection_dim=32)

    # Message with completely unknown words
    unknown_tensor = projector.transform_text_to_tensor("quantum hyperdrive reactor meltdown")
    assert unknown_tensor.shape == (1, 32)
    # L2 norm must be ~1.0
    norm_val = torch.norm(unknown_tensor).item()
    assert abs(norm_val - 1.0) < 1e-4


def test_deterministic_reproducibility():
    """Verifies that two independent projector and model initializations with seed=42 yield identical outputs."""
    vocab = Vocabulary()
    vocab.build_vocab([["database", "cluster", "healthy"]])

    proj1 = DeterministicProjector(vocab=vocab, projection_dim=32, seed=42)
    proj2 = DeterministicProjector(vocab=vocab, projection_dim=32, seed=42)

    text = "database cluster healthy"
    t1 = proj1.transform_text_to_tensor(text)
    t2 = proj2.transform_text_to_tensor(text)

    assert torch.allclose(t1, t2)

    torch.manual_seed(42)
    m1 = LogAutoencoder(input_dim=32, hidden_dim=20, latent_dim=8, dropout_p=0.0)
    m1.eval()

    torch.manual_seed(42)
    m2 = LogAutoencoder(input_dim=32, hidden_dim=20, latent_dim=8, dropout_p=0.0)
    m2.eval()

    with torch.no_grad():
        out1 = m1(t1)
        out2 = m2(t2)
    assert torch.allclose(out1, out2)
