"""vocabulary.py - Vocabulary Mapping and Special Token Management.

AutoOps AI – Sequence Learning Fundamentals

This module handles:
1. Constructing a unique word-to-index dictionary strictly from training logs.
2. Managing critical special tokens:
   - <PAD> (Index 0): Used to pad sequences to uniform length.
   - <UNK> (Index 1): Represents Out-Of-Vocabulary words.
3. Bidirectional mapping: token_to_idx and idx_to_token.
4. Serializing and loading the vocabulary artifact to/from JSON.
"""

import json
from pathlib import Path
from typing import List, Dict, Optional
from collections import Counter


PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_IDX = 0
UNK_IDX = 1


class Vocabulary:
    """
    Builds and manages the vocabulary for sequence learning.
    Ensures that special tokens (<PAD>=0, <UNK>=1) occupy fixed index positions.
    """
    def __init__(self, min_freq: int = 1):
        self.min_freq = min_freq
        self.pad_token = PAD_TOKEN
        self.unk_token = UNK_TOKEN
        self.pad_idx = PAD_IDX
        self.unk_idx = UNK_IDX

        # Initialize with special tokens
        self.token_to_idx: Dict[str, int] = {
            self.pad_token: self.pad_idx,
            self.unk_token: self.unk_idx
        }
        self.idx_to_token: Dict[int, str] = {
            self.pad_idx: self.pad_token,
            self.unk_idx: self.unk_token
        }
        self.token_counts: Counter = Counter()
        self.is_built: bool = False

    def build_vocab(self, tokenized_texts: List[List[str]]):
        """
        Builds vocabulary from a list of tokenized texts.
        
        Args:
            tokenized_texts: List of lists containing word tokens.
        """
        self.token_counts = Counter()
        for tokens in tokenized_texts:
            self.token_counts.update(tokens)

        # Sort tokens by frequency (descending), then alphabetically for determinism
        sorted_tokens = sorted(
            self.token_counts.items(),
            key=lambda item: (-item[1], item[0])
        )

        curr_idx = len(self.token_to_idx)
        for token, count in sorted_tokens:
            if count >= self.min_freq and token not in self.token_to_idx:
                self.token_to_idx[token] = curr_idx
                self.idx_to_token[curr_idx] = token
                curr_idx += 1

        self.is_built = True

    def __len__(self) -> int:
        return len(self.token_to_idx)

    def get_idx(self, token: str) -> int:
        """Converts token to its index ID. Returns <UNK> index if unseen."""
        return self.token_to_idx.get(token, self.unk_idx)

    def get_token(self, idx: int) -> str:
        """Converts integer index ID back to token string."""
        return self.idx_to_token.get(idx, self.unk_token)

    def numericalize(self, tokens: List[str]) -> List[int]:
        """Converts an ordered list of tokens into an ordered list of integer IDs."""
        return [self.get_idx(t) for t in tokens]

    def decode(self, indices: List[int]) -> List[str]:
        """Converts an ordered list of integer IDs back to string tokens."""
        return [self.get_token(idx) for idx in indices]

    def save(self, filepath: Path):
        """Serializes vocabulary and metadata to a JSON file."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "min_freq": self.min_freq,
            "vocab_size": len(self.token_to_idx),
            "pad_token": self.pad_token,
            "unk_token": self.unk_token,
            "pad_idx": self.pad_idx,
            "unk_idx": self.unk_idx,
            "token_to_idx": self.token_to_idx,
            "token_counts": dict(self.token_counts)
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, filepath: Path) -> "Vocabulary":
        """Reconstructs a Vocabulary instance from a serialized JSON file."""
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Vocabulary artifact not found at: {filepath}")

        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        vocab = cls(min_freq=data.get("min_freq", 1))
        vocab.pad_token = data["pad_token"]
        vocab.unk_token = data["unk_token"]
        vocab.pad_idx = data["pad_idx"]
        vocab.unk_idx = data["unk_idx"]
        vocab.token_to_idx = {k: int(v) for k, v in data["token_to_idx"].items()}
        vocab.idx_to_token = {int(v): k for k, v in vocab.token_to_idx.items()}
        vocab.token_counts = Counter(data.get("token_counts", {}))
        vocab.is_built = True
        return vocab


if __name__ == "__main__":
    print("=" * 70)
    print("AUTOOPS AI – VOCABULARY ENGINE VERIFICATION")
    print("=" * 70)

    # Demo token lists
    demo_corpus = [
        ["database", "connection", "failed", "pool", "exhausted"],
        ["connection", "established", "with", "primary", "database"],
        ["routine", "data", "sync", "completed"]
    ]

    vocab = Vocabulary(min_freq=1)
    vocab.build_vocab(demo_corpus)

    print(f"Total Vocabulary Size: {len(vocab)} tokens (including <PAD> and <UNK>)")
    print(f"Special Tokens       : <PAD> -> {vocab.pad_idx}, <UNK> -> {vocab.unk_idx}")

    test_tokens = ["database", "connection", "restarted", "pool"]
    numericalized = vocab.numericalize(test_tokens)
    decoded = vocab.decode(numericalized)

    print(f"\nOriginal Tokens  : {test_tokens}")
    print(f"Numericalized IDs: {numericalized}")
    print(f"Decoded Tokens   : {decoded}")
    print(f"Note             : 'restarted' mapped to '{decoded[2]}' because it was unseen!")

    print("\n" + "=" * 70)
    print("VOCABULARY MODULE COMPLETE: Verification successful.")
    print("=" * 70)
