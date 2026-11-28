"""test_nlp_pretrained.py - Comprehensive Unit & Integration Tests for Subphase 5.7.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.7)

Verifies:
1. BERT Fundamentals: Additive embeddings, special tokens, MLM simulation, NSP formatting, contextual shift.
2. Offline BERT Tokenizer: WordPiece tokenization, [CLS]/[SEP] framing, padding, truncation, batch encoding.
3. Model Wrappers: EducationalBERTClassifier, [CLS] pooler, gradient flow, and safety error checks.
4. Log Classification Engine: High-level classification, confidence scores, category probabilities.
5. Fine-Tuning Pipeline: Metric calculation, mini-epoch training step, JSON serialization.
6. Safety & Offline Guarantees: Missing local model exceptions, no automatic downloads.
"""

from pathlib import Path
import json
import pytest
import numpy as np
import torch
import torch.nn as nn

from nlp.pretrained.bert_fundamentals import (
    BERTEmbeddings,
    simulate_mlm_masking,
    format_sentence_pair_for_nsp,
    PolysemyContextualDemo,
    CLS_TOKEN,
    SEP_TOKEN,
    MASK_TOKEN,
    PAD_TOKEN,
    UNK_TOKEN,
    SPECIAL_TOKENS,
)
from nlp.pretrained.tokenizer import (
    OfflineBERTTokenizer,
    PretrainedTokenizerWrapper,
    is_transformers_available,
    TransformersNotAvailableError,
    PretrainedModelNotFoundError,
)
from nlp.pretrained.model_wrapper import (
    EducationalBERTClassifier,
    BERTModelWrapper,
)
from nlp.pretrained.log_classifier import (
    LogClassifier,
    CATEGORY_TO_ID,
    ID_TO_CATEGORY,
)
from nlp.pretrained.fine_tuning import (
    calculate_classification_metrics,
    run_finetuning_experiment,
)
from nlp.pretrained.model_comparison import (
    generate_cross_model_comparison,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "nlp" / "datasets" / "log_nlp_dataset.csv"


# ============================================================================
# 1. BERT Fundamentals Tests
# ============================================================================
class TestBERTFundamentals:
    """Verifies BERT structural embedding formulas, MLM, and NSP formatting."""

    def test_special_tokens_definitions(self):
        assert CLS_TOKEN == "[CLS]"
        assert SEP_TOKEN == "[SEP]"
        assert MASK_TOKEN == "[MASK]"
        assert PAD_TOKEN == "[PAD]"
        assert UNK_TOKEN == "[UNK]"
        assert len(SPECIAL_TOKENS) == 5

    def test_bert_additive_embeddings_shape(self):
        B, seq_len, hidden_size = 2, 8, 16
        emb_layer = BERTEmbeddings(
            vocab_size=50,
            hidden_size=hidden_size,
            max_position_embeddings=32,
            type_vocab_size=2
        )

        input_ids = torch.randint(0, 50, (B, seq_len))
        token_type_ids = torch.zeros((B, seq_len), dtype=torch.long)
        token_type_ids[:, 4:] = 1  # Second segment

        embeds = emb_layer(input_ids, token_type_ids=token_type_ids)
        assert embeds.shape == (B, seq_len, hidden_size)
        assert not torch.isnan(embeds).any()

    def test_bert_embeddings_max_len_exceeded_raises_error(self):
        emb_layer = BERTEmbeddings(vocab_size=20, hidden_size=8, max_position_embeddings=10)
        input_ids = torch.randint(0, 20, (1, 15))
        with pytest.raises(ValueError, match="exceeds max_position_embeddings"):
            emb_layer(input_ids)

    def test_simulate_mlm_masking(self):
        tokens = [CLS_TOKEN, "database", "connection", "pool", "exhausted", "timeout", SEP_TOKEN]
        vocab = ["error", "server", "failed", "retry", "network"]

        masked_tokens, targets = simulate_mlm_masking(
            tokens=tokens,
            vocab_tokens=vocab,
            mask_prob=0.5,  # High prob to ensure targets
            seed=42
        )

        assert len(masked_tokens) == len(tokens)
        assert masked_tokens[0] == CLS_TOKEN  # [CLS] never masked
        assert masked_tokens[-1] == SEP_TOKEN  # [SEP] never masked
        assert len(targets) > 0
        for pos, orig in targets:
            assert pos not in (0, len(tokens) - 1)
            assert orig in tokens

    def test_format_sentence_pair_for_nsp(self):
        sent_a = ["database", "connection", "failed"]
        sent_b = ["retrying", "in", "5s"]

        tokens, type_ids = format_sentence_pair_for_nsp(sent_a, sent_b)
        # Expected: [CLS] + sent_a + [SEP] + sent_b + [SEP]
        assert tokens == [CLS_TOKEN, "database", "connection", "failed", SEP_TOKEN, "retrying", "in", "5s", SEP_TOKEN]
        # Segments: 0 for CLS, sent_a, SEP; 1 for sent_b, SEP
        assert type_ids == [0, 0, 0, 0, 0, 1, 1, 1, 1]

    def test_contextual_divergence_demo(self):
        results = PolysemyContextualDemo.demonstrate_contextual_divergence(hidden_size=16, seed=42)
        assert results["static_cosine_similarity"] == pytest.approx(1.0, abs=1e-4)
        # Contextual vectors diverge based on different neighboring tokens
        assert results["contextual_cosine_similarity"] < 0.999


# ============================================================================
# 2. Offline BERT Tokenizer Tests
# ============================================================================
class TestOfflineBERTTokenizer:
    """Verifies WordPiece tokenizer and batch preparation."""

    def test_tokenizer_special_tokens(self):
        tok = OfflineBERTTokenizer()
        assert tok.vocab["[PAD]"] == 0
        assert tok.vocab["[UNK]"] == 1
        assert tok.vocab["[CLS]"] == 2
        assert tok.vocab["[SEP]"] == 3
        assert tok.vocab["[MASK]"] == 4

    def test_encode_plus_single_sentence(self):
        tok = OfflineBERTTokenizer(max_len=10)
        tok.add_tokens(["database", "error"])

        enc = tok.encode_plus("Database error", max_length=6, padding=True, truncation=True)
        # [CLS], database, error, [SEP], [PAD], [PAD]
        assert len(enc["input_ids"]) == 6
        assert enc["input_ids"][0] == OfflineBERTTokenizer.CLS_IDX
        assert enc["input_ids"][3] == OfflineBERTTokenizer.SEP_IDX
        assert enc["input_ids"][4:] == [OfflineBERTTokenizer.PAD_IDX, OfflineBERTTokenizer.PAD_IDX]
        assert enc["attention_mask"] == [1, 1, 1, 1, 0, 0]
        assert enc["token_type_ids"] == [0, 0, 0, 0, 0, 0]

    def test_encode_plus_sentence_pair(self):
        tok = OfflineBERTTokenizer(max_len=10)
        tok.add_tokens(["log", "alert"])

        enc = tok.encode_plus("log", text_pair="alert", max_length=6, padding=True)
        # [CLS] log [SEP] alert [SEP] [PAD]
        assert enc["input_ids"][0] == OfflineBERTTokenizer.CLS_IDX
        assert enc["input_ids"][2] == OfflineBERTTokenizer.SEP_IDX
        assert enc["input_ids"][4] == OfflineBERTTokenizer.SEP_IDX
        # token_type_ids: 0 for segment A, 1 for segment B
        assert enc["token_type_ids"][:3] == [0, 0, 0]
        assert enc["token_type_ids"][3:5] == [1, 1]

    def test_batch_encode_tensor_shapes(self):
        tok = OfflineBERTTokenizer(max_len=8)
        tok.add_tokens(["network", "timeout", "packet", "loss"])

        batch = tok.batch_encode(
            ["Network timeout", "Packet loss detected"],
            max_length=6,
            return_tensors="pt"
        )
        assert batch["input_ids"].shape == (2, 6)
        assert batch["attention_mask"].shape == (2, 6)
        assert batch["token_type_ids"].shape == (2, 6)

    def test_wordpiece_subword_splitting(self):
        tok = OfflineBERTTokenizer()
        tok.add_tokens(["connect", "##ing"])

        subwords = tok.tokenize("connecting")
        assert subwords == ["connect", "##ing"]


# ============================================================================
# 3. Model Wrapper & Educational Classifier Tests
# ============================================================================
class TestModelWrappers:
    """Verifies EducationalBERTClassifier, pooler head, and error safety."""

    def test_educational_classifier_shapes(self):
        vocab_size = 40
        hidden_size = 16
        num_classes = 5
        B, seq_len = 2, 8

        model = EducationalBERTClassifier(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_heads=2,
            num_layers=1,
            num_classes=num_classes
        )

        assert model.is_pretrained is False  # Safety truth marker

        input_ids = torch.randint(0, vocab_size, (B, seq_len))
        mask = torch.ones(B, seq_len)
        mask[:, 6:] = 0

        logits, pooled = model(input_ids, attention_mask=mask)
        assert logits.shape == (B, num_classes)
        assert pooled.shape == (B, hidden_size)

    def test_educational_classifier_gradient_propagation(self):
        model = EducationalBERTClassifier(vocab_size=20, hidden_size=8, num_heads=2, num_layers=1, num_classes=3)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        criterion = nn.CrossEntropyLoss()

        inputs = torch.randint(0, 20, (2, 4))
        labels = torch.tensor([0, 2])

        optimizer.zero_grad()
        logits, _ = model(inputs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        assert not torch.isnan(loss)
        assert model.classifier.weight.grad is not None
        assert model.embeddings.token_embeddings.weight.grad is not None

    def test_bert_wrapper_missing_model_raises_error(self):
        # Pointing to non-existent local directory must raise PretrainedModelNotFoundError or TransformersNotAvailableError
        if is_transformers_available():
            with pytest.raises(PretrainedModelNotFoundError):
                BERTModelWrapper(model_path="non_existent_bert_weights_dir_xyz")
        else:
            with pytest.raises(TransformersNotAvailableError):
                BERTModelWrapper(model_path="non_existent_bert_weights_dir_xyz")

    def test_pretrained_tokenizer_wrapper_offline_fallback(self):
        wrapper = PretrainedTokenizerWrapper(model_name_or_path="offline", use_hf=False, max_len=12)
        enc = wrapper.encode("Test operational log")
        assert "input_ids" in enc
        assert enc["input_ids"].shape == (1, 12)


# ============================================================================
# 4. Log Classifier Engine Tests
# ============================================================================
class TestLogClassifierEngine:
    """Verifies high-level inference engine."""

    def test_single_and_batch_classification(self):
        vocab_size = 50
        model = EducationalBERTClassifier(vocab_size=vocab_size, hidden_size=16, num_heads=2, num_layers=1, num_classes=5)
        tok = OfflineBERTTokenizer()
        tok.add_tokens(["database", "deadlock", "network", "drop"])

        engine = LogClassifier(model=model, tokenizer=tok)

        # Single classify
        res = engine.classify("Database deadlock occurred")
        assert "category" in res
        assert "confidence" in res
        assert "probabilities" in res
        assert 0.0 <= res["confidence"] <= 1.0
        assert len(res["probabilities"]) == 5

        # Batch classify
        batch_res = engine.batch_classify(["Database deadlock", "Network drop"])
        assert len(batch_res) == 2


# ============================================================================
# 5. Fine-Tuning Pipeline & Comparison Tests
# ============================================================================
class TestFineTuningAndComparison:
    """Verifies metrics calculation, fine-tuning step, and report generation."""

    def test_calculate_classification_metrics(self):
        y_true = [0, 1, 2, 0, 1, 2]
        y_pred = [0, 1, 2, 0, 1, 1]  # 5 out of 6 correct

        metrics = calculate_classification_metrics(y_true, y_pred, num_classes=3)
        assert metrics["accuracy"] == pytest.approx(5 / 6, abs=1e-4)
        assert "f1_macro" in metrics
        assert "precision_macro" in metrics
        assert "recall_macro" in metrics

    @pytest.mark.skipif(not DATASET_PATH.exists(), reason="Dataset file not found")
    def test_run_finetuning_experiment_fast(self, tmp_path):
        out_report = tmp_path / "finetune_report.json"
        rep = run_finetuning_experiment(
            dataset_path=DATASET_PATH,
            output_dir=tmp_path,
            hidden_size=16,
            num_heads=2,
            num_layers=1,
            epochs=1,
            batch_size=64
        )

        assert "metadata" in rep
        assert "history" in rep
        assert "evaluation_metrics" in rep
        assert rep["metadata"]["is_pretrained_weights"] is False
        assert (tmp_path / "bert_finetuning_experiment.json").exists()

    def test_generate_cross_model_comparison(self, tmp_path):
        report = generate_cross_model_comparison(outputs_dir=tmp_path)
        assert "models" in report
        assert "Pretrained BERT / DistilBERT" in report["models"]
        # Must confirm that without local weights, pretrained is explicitly flagged as NOT_EVALUATED
        assert "NOT_EVALUATED" in report["models"]["Pretrained BERT / DistilBERT"]["status"]
        assert (tmp_path / "nlp_models_comparison.json").exists()
