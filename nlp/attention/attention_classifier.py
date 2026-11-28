"""attention_classifier.py - Educational Attention-Pooled Sequence Classifier.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.5)

Implements an attention-based log classification pipeline combining:
1. Dense word embeddings.
2. Multi-Head Self-Attention capturing token-to-token contextual representations.
3. Attention-pooling using a learned query vector that attends across all sequence tokens,
   producing an interpretable probability distribution over operational words.
4. Linear classification head predicting the 5 log categories.
5. End-to-end training and visualization runner saving outputs to nlp/outputs/.
"""

from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any
import csv
import json
import time
import sys

# Ensure repository root in sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from nlp.preprocessing.log_preprocessor import LogPreprocessor
from nlp.tokenization.vocabulary import Vocabulary
from nlp.tokenization.padding import pad_batch
try:
    from .multi_head_attention import MultiHeadAttention
    from .additive_attention import AdditiveAttention
    from .attention_visualization import plot_attention_heatmap
except (ImportError, ValueError):
    from nlp.attention.multi_head_attention import MultiHeadAttention
    from nlp.attention.additive_attention import AdditiveAttention
    from nlp.attention.attention_visualization import plot_attention_heatmap


class AttentionLogClassifier(nn.Module):
    """
    Log classification model utilizing Multi-Head Self-Attention and Attention Pooling.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 32,
        num_heads: int = 4,
        num_classes: int = 5,
        dropout_p: float = 0.1,
        padding_idx: int = 0
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_classes = num_classes

        # 1. Word embedding layer
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model,
            padding_idx=padding_idx
        )

        # 2. Multi-Head Self-Attention layer
        self.self_attention = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout_p=dropout_p
        )

        # 3. Attention Pooling: learned query vector attending across token sequence
        self.pool_query = nn.Parameter(torch.randn(1, d_model))
        self.pool_attention = AdditiveAttention(
            query_dim=d_model,
            key_dim=d_model,
            hidden_dim=d_model,
            dropout_p=dropout_p
        )

        # 4. Classification head
        self.classifier = nn.Linear(d_model, num_classes)
        self.dropout = nn.Dropout(p=dropout_p)

    def forward(
        self,
        input_ids: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Parameters:
        -----------
        input_ids: torch.Tensor
            2D LongTensor of shape (batch_size, seq_len).
        mask: Optional[torch.Tensor]
            Padding mask of shape (batch_size, seq_len) where 1 indicates real token and 0 indicates pad.

        Returns:
        --------
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            - Logits: (batch_size, num_classes)
            - MHA Attention Weights: (batch_size, num_heads, seq_len, seq_len)
            - Pooling Attention Weights: (batch_size, seq_len)
        """
        batch_size, seq_len = input_ids.shape

        # 1. Embedding lookup -> (batch_size, seq_len, d_model)
        embeds = self.embedding(input_ids)
        embeds = self.dropout(embeds)

        # 2. Multi-Head Self-Attention
        mha_out, mha_weights = self.self_attention(
            query=embeds,
            key=embeds,
            value=embeds,
            mask=mask
        )

        # 3. Attention pooling over token representations
        # Expand query: (batch_size, d_model)
        query = self.pool_query.expand(batch_size, -1)
        pooled_context, pool_weights = self.pool_attention(
            query=query,
            key=mha_out,
            value=mha_out,
            mask=mask
        )

        # 4. Classification projection
        pooled_context = self.dropout(pooled_context)
        logits = self.classifier(pooled_context)

        return logits, mha_weights, pool_weights


def run_attention_experiment(
    dataset_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    d_model: int = 32,
    num_heads: int = 4,
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 0.01,
    seed: int = 42,
    output_plot: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Trains the AttentionLogClassifier on log_nlp_dataset.csv and generates attention visualizations.
    """
    if dataset_path is None:
        dataset_path = Path(__file__).resolve().parent.parent / "datasets" / "log_nlp_dataset.csv"
    if output_dir is None:
        output_dir = Path(__file__).resolve().parent.parent / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)

    # 1. Load dataset
    with open(dataset_path, "r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))

    category_map = {"Database": 0, "Network": 1, "Security": 2, "Resource": 3, "Application": 4}

    # 2. Preprocess
    preprocessor = LogPreprocessor(mask_entities=True, remove_stop_words=True)
    processed_logs = preprocessor.preprocess_batch([r["raw_message"] for r in reader])

    vocab = Vocabulary(min_freq=1)
    vocab.build_vocab([p.tokens for p in processed_logs])
    vocab_size = len(vocab)

    # 3. Prepare dataset
    all_seqs = [vocab.encode(p.tokens) for p in processed_logs]
    guarded_seqs = [seq if len(seq) > 0 else [Vocabulary.UNK_IDX] for seq in all_seqs]
    labels = [category_map[r["category"]] for r in reader]

    # Stratified split: 70% train (175), 15% val (38), 15% test (37)
    indices = list(range(len(guarded_seqs)))
    rng = np.random.RandomState(seed)
    rng.shuffle(indices)

    train_idx = indices[:175]
    val_idx = indices[175:213]
    test_idx = indices[213:]

    def _make_batch(idx_list: List[int]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seqs = [guarded_seqs[i] for i in idx_list]
        targets = [labels[i] for i in idx_list]
        padded = pad_batch(seqs, pad_idx=Vocabulary.PAD_IDX, padding_side="post")
        return (
            torch.tensor(padded.padded_tokens, dtype=torch.long),
            torch.tensor(padded.attention_mask, dtype=torch.long),
            torch.tensor(targets, dtype=torch.long)
        )

    train_x, train_m, train_y = _make_batch(train_idx)
    val_x, val_m, val_y = _make_batch(val_idx)
    test_x, test_m, test_y = _make_batch(test_idx)

    # 4. Model setup
    model = AttentionLogClassifier(
        vocab_size=vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_classes=5,
        dropout_p=0.1
    )
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    history = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits, _, _ = model(train_x, mask=train_m)
        loss = criterion(logits, train_y)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            v_logits, _, _ = model(val_x, mask=val_m)
            v_loss = criterion(v_logits, val_y)

        history["train_loss"].append(round(loss.item(), 4))
        history["val_loss"].append(round(v_loss.item(), 4))

    # 5. Evaluate on test set
    model.eval()
    with torch.no_grad():
        t_logits, _, _ = model(test_x, mask=test_m)
        t_preds = torch.argmax(t_logits, dim=1).tolist()
        t_true = test_y.tolist()
        test_acc = sum(1 for p, y in zip(t_preds, t_true) if p == y) / float(len(t_true))

    # 6. Attention Visualization on representative sample
    sample_text = "Database connection pool exhausted: 20 of 20 connections in use at 10.0.1.25:5432 after 4120ms"
    p_sample = preprocessor.preprocess(sample_text)
    sample_ids = vocab.encode(p_sample.tokens)
    sample_tensor = torch.tensor([sample_ids], dtype=torch.long)
    sample_mask = torch.ones((1, len(sample_ids)), dtype=torch.long)

    with torch.no_grad():
        _, _, pool_weights = model(sample_tensor, mask=sample_mask)

    weights_1d = pool_weights[0].numpy()
    plot_path = output_plot if output_plot is not None else (output_dir / "attention_weights.png")
    plot_attention_heatmap(
        tokens_q=["[Classification]"],
        tokens_k=p_sample.tokens,
        attention_matrix=weights_1d.reshape(1, -1),
        output_path=plot_path,
        title="Attention Weights on Database Incident Log"
    )

    report = {
        "metadata": {
            "model": "AttentionLogClassifier",
            "d_model": d_model,
            "num_heads": num_heads,
            "vocab_size": vocab_size,
            "epochs": epochs,
            "test_accuracy": round(test_acc, 4)
        },
        "test_accuracy": round(test_acc, 4),
        "history": history,
        "sample_tokens": p_sample.tokens,
        "sample_attention_weights": [round(float(w), 4) for w in weights_1d],
        "visualization_path": str(plot_path.name)
    }

    report_path = output_dir / "attention_experiment.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    rep = run_attention_experiment()
    print("Attention Experiment Finished:")
    print(f"  Test Accuracy: {rep['metadata']['test_accuracy']}")
    print(f"  Sample Tokens: {rep['sample_tokens']}")
    print(f"  Sample Weights: {rep['sample_attention_weights']}")
