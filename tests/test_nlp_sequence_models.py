"""test_nlp_sequence_models.py - Unit & Integration Tests for Subphase 5.4.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.4)

Verifies:
1. Mathematical recurrent cell steps (vanilla RNN, LSTM, GRU).
2. RecurrentLogClassifier forward pass shapes across RNN, LSTM, and GRU backbones.
3. Variable-length packed sequence handling with unsorted sequence lengths.
4. Input validation (zero-length sequence rejection, shape mismatch).
5. Loss calculation and gradient backpropagation across all three architectures.
6. Parameter count relationships: Param(RNN) < Param(GRU) < Param(LSTM).
7. Benchmark data loader, split stratification, and metrics calculation.
8. Benchmark runner execution and JSON serialization.
"""

from pathlib import Path
import json
import pytest
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from nlp.sequence_models.recurrent_cells import (
    vanilla_rnn_step,
    lstm_step,
    gru_step
)
from nlp.sequence_models.sequence_classifier import (
    RecurrentLogClassifier,
    count_parameters
)
from nlp.sequence_models.compare_recurrent_models import (
    calculate_metrics,
    load_and_split_dataset,
    run_recurrent_benchmark
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "nlp" / "datasets" / "log_nlp_dataset.csv"


class TestRecurrentCellFormulas:
    """Tests first-principles mathematical cell steps."""

    def test_vanilla_rnn_step(self):
        x_t = np.array([[1.0, -0.5]], dtype=np.float32)
        h_prev = np.zeros((1, 3), dtype=np.float32)
        W_x = np.ones((2, 3), dtype=np.float32)
        W_h = np.ones((3, 3), dtype=np.float32)
        b = np.zeros(3, dtype=np.float32)

        h_t = vanilla_rnn_step(x_t, h_prev, W_x, W_h, b)
        assert h_t.shape == (1, 3)
        assert np.all(h_t >= -1.0) and np.all(h_t <= 1.0)

    def test_lstm_step_gates(self):
        x_t = np.ones((1, 2), dtype=np.float32)
        h_prev = np.zeros((1, 2), dtype=np.float32)
        c_prev = np.zeros((1, 2), dtype=np.float32)

        W = {k: np.zeros((2, 2), dtype=np.float32) for k in ["f", "i", "c", "o"]}
        U = {k: np.zeros((2, 2), dtype=np.float32) for k in ["f", "i", "c", "o"]}
        b = {k: np.zeros(2, dtype=np.float32) for k in ["f", "i", "c", "o"]}

        h_t, c_t, gates = lstm_step(x_t, h_prev, c_prev, W, U, b)
        assert h_t.shape == (1, 2)
        assert c_t.shape == (1, 2)
        assert "f" in gates and "i" in gates and "o" in gates

    def test_gru_step_gates(self):
        x_t = np.ones((1, 2), dtype=np.float32)
        h_prev = np.zeros((1, 2), dtype=np.float32)

        W = {k: np.zeros((2, 2), dtype=np.float32) for k in ["r", "z", "h"]}
        U = {k: np.zeros((2, 2), dtype=np.float32) for k in ["r", "z", "h"]}
        b = {k: np.zeros(2, dtype=np.float32) for k in ["r", "z", "h"]}

        h_t, gates = gru_step(x_t, h_prev, W, U, b)
        assert h_t.shape == (1, 2)
        assert "r" in gates and "z" in gates


class TestRecurrentLogClassifier:
    """Tests RecurrentLogClassifier architecture, sequence packing, and validation."""

    @pytest.mark.parametrize("cell_type", ["rnn", "lstm", "gru"])
    def test_forward_pass_shapes(self, cell_type):
        vocab_size = 50
        embedding_dim = 16
        hidden_dim = 24
        num_classes = 5
        batch_size = 3

        model = RecurrentLogClassifier(
            cell_type=cell_type,
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes
        )

        input_ids = torch.tensor([
            [5, 12, 18, 0],
            [22, 14, 0, 0],
            [7, 8, 9, 10]
        ], dtype=torch.long)
        lengths = [3, 2, 4]  # Unsorted lengths

        logits = model(input_ids, lengths)
        assert logits.shape == (batch_size, num_classes)

    def test_bidirectional_shape(self):
        model = RecurrentLogClassifier(
            cell_type="lstm",
            vocab_size=30,
            embedding_dim=8,
            hidden_dim=12,
            num_classes=3,
            bidirectional=True
        )
        input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
        lengths = [3]

        logits = model(input_ids, lengths)
        assert logits.shape == (1, 3)

    def test_zero_length_validation(self):
        model = RecurrentLogClassifier(
            cell_type="gru",
            vocab_size=20,
            embedding_dim=8,
            hidden_dim=8,
            num_classes=2
        )
        input_ids = torch.tensor([[0, 0]], dtype=torch.long)
        # Length 0 must raise clear ValueError
        with pytest.raises(ValueError, match="non-positive sequence length"):
            model(input_ids, lengths=[0])

    def test_mismatched_batch_size_validation(self):
        model = RecurrentLogClassifier(
            cell_type="rnn",
            vocab_size=20,
            embedding_dim=8,
            hidden_dim=8,
            num_classes=2
        )
        input_ids = torch.tensor([[1, 2], [3, 4]], dtype=torch.long)
        with pytest.raises(ValueError, match="does not match batch_size"):
            model(input_ids, lengths=[2])  # 1 length for 2 samples

    def test_parameter_counts_relative_order(self):
        common = dict(vocab_size=100, embedding_dim=16, hidden_dim=32, num_classes=5)
        rnn_model = RecurrentLogClassifier(cell_type="rnn", **common)
        lstm_model = RecurrentLogClassifier(cell_type="lstm", **common)
        gru_model = RecurrentLogClassifier(cell_type="gru", **common)

        p_rnn = count_parameters(rnn_model)
        p_lstm = count_parameters(lstm_model)
        p_gru = count_parameters(gru_model)

        # Architectural truth: RNN has 1 gate, GRU has 3 gate components, LSTM has 4 gates
        assert p_rnn < p_gru < p_lstm

    @pytest.mark.parametrize("cell_type", ["rnn", "lstm", "gru"])
    def test_training_step_and_gradients(self, cell_type):
        model = RecurrentLogClassifier(
            cell_type=cell_type,
            vocab_size=30,
            embedding_dim=8,
            hidden_dim=8,
            num_classes=3
        )
        optimizer = optim.SGD(model.parameters(), lr=0.05)
        criterion = nn.CrossEntropyLoss()

        input_ids = torch.tensor([[2, 4, 1], [3, 5, 0]], dtype=torch.long)
        lengths = [3, 2]
        targets = torch.tensor([0, 2], dtype=torch.long)

        optimizer.zero_grad()
        logits = model(input_ids, lengths)
        loss = criterion(logits, targets)
        loss.backward()

        assert loss.item() > 0.0
        # Check gradients exist on classifier and embedding
        assert model.classifier.weight.grad is not None
        assert model.embedding.weight.grad is not None


class TestRecurrentBenchmark:
    """Tests metrics, dataset splitting, and the 3-way comparative benchmark runner."""

    def test_calculate_metrics(self):
        y_true = [0, 1, 2, 0]
        y_pred = [0, 1, 2, 1]

        metrics = calculate_metrics(y_true, y_pred, num_classes=3)
        assert 0.0 <= metrics["accuracy"] <= 1.0
        assert 0.0 <= metrics["macro_f1"] <= 1.0
        assert metrics["accuracy"] == 0.75

    def test_load_and_split_dataset_stratification(self):
        train, val, test = load_and_split_dataset(DATASET_PATH, seed=42)
        total = len(train) + len(val) + len(test)

        assert total == 250
        assert len(train) == 175  # 70% of 250
        assert len(val) == 35 or len(val) == 38   # ~15%
        assert len(test) > 0

    def test_run_recurrent_benchmark_fast(self, tmp_path):
        out_json = tmp_path / "test_recurrent_comp.json"
        summary = run_recurrent_benchmark(
            dataset_path=DATASET_PATH,
            output_path=out_json,
            epochs=1,  # 1 epoch for fast deterministic test verification
            seed=42
        )

        assert out_json.exists()
        assert "models" in summary
        assert "rnn" in summary["models"]
        assert "lstm" in summary["models"]
        assert "gru" in summary["models"]

        for arch in ["rnn", "lstm", "gru"]:
            data = summary["models"][arch]
            assert "test_metrics" in data
            assert "accuracy" in data["test_metrics"]
            assert "macro_f1" in data["test_metrics"]
            assert len(data["train_loss_per_epoch"]) == 1
