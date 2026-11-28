"""transformer_experiment.py - Educational Sequence-to-Sequence Transformer Experiment.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.6)

Implements an educational sequence-to-sequence translation experiment on software logs:
- Source: Raw operational log tokens.
- Target: Masked canonical log tokens (with entities normalized to <IP>, <NUM>, <HEX>, etc.).
- Architecture: Encoder-Decoder Transformer with Sinusoidal Positional Encoding,
  Multi-Head Self-Attention, Masked Causal Decoder Self-Attention, and Cross-Attention.

Key Principles:
1. Pure CPU execution with deterministic random seeding (seed=42).
2. Strict train/validation/test split (70% / 15% / 15%) without data leakage.
3. Teacher forcing during training with target causal masking.
4. JSON report generation in nlp/outputs/transformer_experiment.json.
5. Explicit educational synthetic dataset disclaimer.
"""

from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import csv
import json
import time
import sys

# Ensure repository root is in sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from nlp.preprocessing.text_cleaner import TextCleaner
from nlp.tokenization.vocabulary import Vocabulary
from nlp.tokenization.padding import pad_batch
from nlp.tokenization.tokenizers import WordTokenizer

try:
    from .transformer_model import TransformerModel
except (ImportError, ValueError):
    from nlp.transformers.transformer_model import TransformerModel


def build_seq2seq_vocabularies(
    src_texts: List[str],
    tgt_texts: List[str]
) -> Tuple[Vocabulary, Vocabulary, WordTokenizer]:
    """
    Builds source and target vocabularies with special tokens.
    """
    tokenizer = WordTokenizer(lowercase=True)

    src_tokenized = [tokenizer.tokenize(t) for t in src_texts]
    tgt_tokenized = [tokenizer.tokenize(t) for t in tgt_texts]

    src_vocab = Vocabulary(min_freq=1)
    src_vocab.build_vocab(src_tokenized)

    tgt_vocab = Vocabulary(min_freq=1)
    tgt_vocab.build_vocab(tgt_tokenized)

    return src_vocab, tgt_vocab, tokenizer


def prepare_batches(
    src_token_ids: List[List[int]],
    tgt_token_ids: List[List[int]],
    pad_idx: int,
    sos_idx: int,
    eos_idx: int,
    batch_size: int = 32
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """
    Prepares batches with teacher-forcing shifted target sequences:
    - src_tensor: (batch_size, src_len)
    - tgt_in_tensor: (batch_size, tgt_len - 1) starting with <SOS>
    - tgt_out_tensor: (batch_size, tgt_len - 1) ending with <EOS>
    """
    batches = []
    n_samples = len(src_token_ids)

    for i in range(0, n_samples, batch_size):
        b_src = src_token_ids[i:i + batch_size]
        b_tgt = [[sos_idx] + t + [eos_idx] for t in tgt_token_ids[i:i + batch_size]]

        # Pad source sequences
        padded_src = pad_batch(b_src, pad_idx=pad_idx, padding_side="post")
        # Pad target sequences
        padded_tgt = pad_batch(b_tgt, pad_idx=pad_idx, padding_side="post")

        src_tensor = torch.tensor(padded_src.padded_tokens, dtype=torch.long)
        tgt_all = torch.tensor(padded_tgt.padded_tokens, dtype=torch.long)

        # Teacher forcing inputs and targets
        tgt_in = tgt_all[:, :-1].contiguous()
        tgt_out = tgt_all[:, 1:].contiguous()

        batches.append((src_tensor, tgt_in, tgt_out))

    return batches


def run_transformer_experiment(
    dataset_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    d_model: int = 32,
    num_heads: int = 2,
    num_encoder_layers: int = 2,
    num_decoder_layers: int = 2,
    d_ff: int = 64,
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 0.005,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Trains an Encoder-Decoder Transformer on log normalization.

    Parameters:
    -----------
    dataset_path: Optional[Path]
        Path to log_nlp_dataset.csv.
    output_dir: Optional[Path]
        Directory for saving experiment artifacts.
    d_model: int
        Model embedding dimension.
    num_heads: int
        Number of attention heads.
    num_encoder_layers: int
        Number of stacked encoder layers.
    num_decoder_layers: int
        Number of stacked decoder layers.
    d_ff: int
        Inner feed-forward dimension.
    epochs: int
        Number of training epochs.
    batch_size: int
        Batch size.
    lr: float
        Learning rate.
    seed: int
        Random seed for reproducibility.

    Returns:
    --------
    Dict[str, Any]: Detailed experiment report with metrics and sample outputs.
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

    raw_messages = [r["raw_message"] for r in reader]
    masked_messages = [r["masked_message"] for r in reader]

    # Stratified split indices (70% train = 175, 15% val = 38, 15% test = 37)
    indices = list(range(len(raw_messages)))
    rng = np.random.RandomState(seed)
    rng.shuffle(indices)

    train_idx = indices[:175]
    val_idx = indices[175:213]
    test_idx = indices[213:]

    # 2. Build vocabularies from training split to prevent data leakage
    train_src_raw = [raw_messages[i] for i in train_idx]
    train_tgt_raw = [masked_messages[i] for i in train_idx]

    src_vocab, tgt_vocab, tokenizer = build_seq2seq_vocabularies(
        src_texts=train_src_raw,
        tgt_texts=train_tgt_raw
    )

    pad_idx = Vocabulary.PAD_IDX
    sos_idx = Vocabulary.BOS_IDX
    eos_idx = Vocabulary.EOS_IDX

    # 3. Encode all splits
    def _encode_split(idx_list: List[int]):
        s_tokens = [tokenizer.tokenize(raw_messages[i]) for i in idx_list]
        t_tokens = [tokenizer.tokenize(masked_messages[i]) for i in idx_list]
        s_ids = [src_vocab.encode(toks) for toks in s_tokens]
        t_ids = [tgt_vocab.encode(toks) for toks in t_tokens]
        return s_ids, t_ids

    train_src_ids, train_tgt_ids = _encode_split(train_idx)
    val_src_ids, val_tgt_ids = _encode_split(val_idx)
    test_src_ids, test_tgt_ids = _encode_split(test_idx)

    train_batches = prepare_batches(train_src_ids, train_tgt_ids, pad_idx, sos_idx, eos_idx, batch_size)
    val_batches = prepare_batches(val_src_ids, val_tgt_ids, pad_idx, sos_idx, eos_idx, batch_size)
    test_batches = prepare_batches(test_src_ids, test_tgt_ids, pad_idx, sos_idx, eos_idx, batch_size)

    # 4. Initialize Transformer Model
    model = TransformerModel(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        d_model=d_model,
        num_heads=num_heads,
        num_encoder_layers=num_encoder_layers,
        num_decoder_layers=num_decoder_layers,
        d_ff=d_ff,
        dropout_p=0.1,
        pad_idx=pad_idx
    )

    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history = {"train_loss": [], "val_loss": []}
    start_time = time.time()

    # 5. Training Loop
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for src_b, tgt_in, tgt_out in train_batches:
            optimizer.zero_grad()
            logits, _ = model(src_b, tgt_in)
            loss = criterion(logits.reshape(-1, len(tgt_vocab)), tgt_out.reshape(-1))
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_train_loss = epoch_loss / max(1, n_batches)
        history["train_loss"].append(round(avg_train_loss, 4))

        # Validation
        model.eval()
        val_loss = 0.0
        val_batches_count = 0
        with torch.no_grad():
            for src_b, tgt_in, tgt_out in val_batches:
                logits, _ = model(src_b, tgt_in)
                v_loss = criterion(logits.reshape(-1, len(tgt_vocab)), tgt_out.reshape(-1))
                val_loss += v_loss.item()
                val_batches_count += 1

        avg_val_loss = val_loss / max(1, val_batches_count)
        history["val_loss"].append(round(avg_val_loss, 4))

    train_duration = round(time.time() - start_time, 3)

    # 6. Evaluation on Test Set
    model.eval()
    test_loss = 0.0
    correct_tokens = 0
    total_tokens = 0

    with torch.no_grad():
        for src_b, tgt_in, tgt_out in test_batches:
            logits, _ = model(src_b, tgt_in)
            t_loss = criterion(logits.reshape(-1, len(tgt_vocab)), tgt_out.reshape(-1))
            test_loss += t_loss.item()

            preds = torch.argmax(logits, dim=-1)
            mask = (tgt_out != pad_idx)
            correct_tokens += ((preds == tgt_out) & mask).sum().item()
            total_tokens += mask.sum().item()

    avg_test_loss = test_loss / max(1, len(test_batches))
    token_accuracy = correct_tokens / max(1, total_tokens)

    # 7. Sample Prediction
    sample_raw = "Database connection pool exhausted: 20 of 20 connections in use at 10.0.1.25:5432 after 4120ms"
    sample_tokens = tokenizer.tokenize(sample_raw)
    sample_src_ids = src_vocab.encode(sample_tokens)

    model.eval()
    with torch.no_grad():
        sample_tensor = torch.tensor([sample_src_ids], dtype=torch.long)
        # Greedy autoregressive decode up to 25 tokens
        memory, _ = model.encode(sample_tensor)
        cur_tokens = [sos_idx]

        for _ in range(25):
            tgt_t = torch.tensor([cur_tokens], dtype=torch.long)
            dec_out, _, _ = model.decode(tgt_t, memory=memory)
            next_logits = model.output_projection(dec_out[:, -1, :])
            next_id = int(torch.argmax(next_logits, dim=-1).item())
            if next_id == eos_idx:
                break
            cur_tokens.append(next_id)

    decoded_tokens = tgt_vocab.decode(cur_tokens[1:])  # Strip <SOS>

    report = {
        "metadata": {
            "model": "EncoderDecoderTransformer",
            "d_model": d_model,
            "num_heads": num_heads,
            "num_encoder_layers": num_encoder_layers,
            "num_decoder_layers": num_decoder_layers,
            "d_ff": d_ff,
            "src_vocab_size": len(src_vocab),
            "tgt_vocab_size": len(tgt_vocab),
            "epochs": epochs,
            "train_duration_seconds": train_duration,
            "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)
        },
        "evaluation": {
            "train_loss_final": history["train_loss"][-1],
            "val_loss_final": history["val_loss"][-1],
            "test_loss": round(avg_test_loss, 4),
            "test_token_accuracy": round(token_accuracy, 4)
        },
        "history": history,
        "sample_prediction": {
            "input": sample_raw,
            "input_tokens": sample_tokens,
            "greedy_predicted_tokens": decoded_tokens
        },
        "educational_disclaimer": (
            "This experiment was trained on an educational 250-row synthetic dataset. "
            "It validates architecture correctness (attention masking, teacher forcing, "
            "sinusoidal encodings, backpropagation) and does NOT represent production "
            "generalization or production-grade sequence-to-sequence translation."
        )
    }

    report_path = output_dir / "transformer_experiment.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    rep = run_transformer_experiment()
    print("Transformer Experiment Completed:")
    print(f"  Parameters: {rep['metadata']['parameters']}")
    print(f"  Test Loss: {rep['evaluation']['test_loss']}")
    print(f"  Token Accuracy: {rep['evaluation']['test_token_accuracy']}")
    print(f"  Sample Prediction: {rep['sample_prediction']['greedy_predicted_tokens']}")
