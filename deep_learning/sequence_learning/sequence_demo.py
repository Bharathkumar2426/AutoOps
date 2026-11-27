"""sequence_demo.py - Interactive Demonstration of Sequence Learning Fundamentals.

AutoOps AI – Sequence Learning Fundamentals

This script demonstrates:
1. End-to-end tokenization, numericalization, padding, and decoding on sample logs.
2. Handling Out-Of-Vocabulary (<UNK>) tokens on newly observed software logs.
3. Batching mechanics with PyTorch DataLoader (generating 2D LongTensors).
4. Inspecting special token index behaviors (<PAD> = 0, <UNK> = 1).
"""

import sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader

from tokenizer import LogTokenizer
from vocabulary import Vocabulary, PAD_IDX, UNK_IDX
from sequence_pipeline import LogSequencePipeline, prepare_log_sequences, VOCAB_PATH


def run_sequence_demo():
    print("=" * 80)
    print("AUTOOPS AI – SEQUENCE LEARNING FUNDAMENTALS INTERACTIVE DEMO")
    print("=" * 80)

    # 1. Initialize Pipeline & Load or Build Vocabulary
    print("\n[STEP 1] INITIALIZING PIPELINE & LOADING TRAINING DATA")
    pipeline, train_loader, val_loader, test_loader, (raw_test_x, raw_test_y, _, _), (raw_train_x, _, _, _), _ = prepare_log_sequences(max_len=12)
    pipeline.save(VOCAB_PATH)

    vocab = pipeline.vocab
    print(f"✓ Vocabulary size (fitted strictly on {len(raw_train_x)} training logs): {len(vocab)} words.")
    print(f"✓ Special Tokens: <PAD> -> {vocab.pad_idx}, <UNK> -> {vocab.unk_idx}")
    print(f"✓ Target Sequence Length (max_len): {pipeline.max_len} tokens")

    # 2. Detailed Single Log Walkthrough
    print("\n" + "-" * 80)
    print("[STEP 2] STEP-BY-STEP TOKEN TRANSFORMATION ON REAL LOG SAMPLES")
    print("-" * 80)

    sample_logs = [
        "Database connection failed: connection pool exhausted",
        "Scheduled health check passed for all microservices",
        "Kubernetes pod crashloopbackoff in namespace production"  # Contains unseen OOV words!
    ]

    for idx, log_text in enumerate(sample_logs, 1):
        print(f"\n--- Sample {idx}: \"{log_text}\" ---")
        
        # A. Tokenization
        tokens = pipeline.tokenizer.tokenize(log_text)
        print(f"1. Tokens ({len(tokens)} words) : {tokens}")

        # B. Numericalization
        raw_ids = [vocab.get_idx(t) for t in tokens]
        print(f"2. Raw Word IDs       : {raw_ids}")

        # C. Padding / Truncation
        tensor_2d = pipeline.transform_text_to_tensor(log_text)
        padded_ids = tensor_2d.squeeze(0).tolist()
        print(f"3. Padded LongTensor  : {padded_ids} (Length: {len(padded_ids)})")

        # D. Decoding back to tokens
        decoded = vocab.decode(padded_ids)
        print(f"4. Decoded Sequence   : {decoded}")

        # Count OOV (<UNK>) words
        unk_count = padded_ids.count(UNK_IDX)
        pad_count = padded_ids.count(PAD_IDX)
        print(f"5. Sequence Diagnostics: {len(tokens)} actual words | {pad_count} <PAD> tokens | {unk_count} <UNK> tokens")

    # 3. PyTorch Batching Mechanics
    print("\n" + "-" * 80)
    print("[STEP 3] PYTORCH BATCHING MECHANICS (DATALOADER)")
    print("-" * 80)
    demo_batch_size = 4
    sample_loader = DataLoader(train_loader.dataset, batch_size=demo_batch_size, shuffle=False)
    batch_seqs, batch_labels = next(iter(sample_loader))

    print(f"Batch Shape for RNN/LSTM Input : {batch_seqs.shape} (Batch_Size={demo_batch_size}, Max_Seq_Len={pipeline.max_len})")
    print(f"Batch Label Tensor Shape       : {batch_labels.shape} (Labels: {batch_labels.tolist()})")
    print("\nFirst Mini-Batch Tensor (Integer Token IDs):")
    for b_idx in range(demo_batch_size):
        seq = batch_seqs[b_idx].tolist()
        lbl = pipeline.idx_to_class[batch_labels[b_idx].item()]
        decoded_str = " ".join([vocab.get_token(i) for i in seq])
        print(f"  Sample {b_idx+1} [{lbl:<7}]: {seq}")
        print(f"            Decoded: {decoded_str}")

    # 4. Summary & Readiness for LSTM
    print("\n" + "=" * 80)
    print("[STEP 4] SUMMARY & READINESS FOR LSTM ARCHITECTURE")
    print("=" * 80)
    print("""Key takeaways for Sequence Learning:
1. Ordered Representation:
   - Word ordering is strictly preserved across time steps (t_1 to t_12).
2. Uniform Tensor Geometry:
   - All logs, regardless of length, are represented as fixed (12,) LongTensors.
3. Special Token Alignment:
   - <PAD> (0) enables uniform batching and can be masked out with padding_idx=0 in nn.Embedding.
   - <UNK> (1) ensures robustness against out-of-vocabulary words without runtime crashes.
4. Foundation Ready:
   - These sequence batches feed directly into an nn.Embedding layer:
     Input (Batch, 12) -> Embedding(Vocab_Size, Embed_Dim) -> (Batch, 12, Embed_Dim) -> nn.LSTM
""")
    print("=" * 80)


if __name__ == "__main__":
    run_sequence_demo()
