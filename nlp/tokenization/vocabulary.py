"""vocabulary.py - Vocabulary Engineering with Stable Special Tokens and OOV Handling.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.2)

Provides a robust, reusable Vocabulary class featuring:
1. Fixed, deterministic special-token indices:
   - <pad> : 0
   - <unk> : 1
   - <bos> : 2
   - <eos> : 3
   - <mask> : 4
2. Token-to-index and index-to-token bidirectional mapping.
3. Frequency-based filtering (min_freq and max_size thresholds).
4. OOV (out-of-vocabulary) fallback to <unk>.
5. Optional sequence framing with <bos> and <eos>.
6. Safe encoding and decoding methods.
"""

from typing import List, Dict, Set, Optional, Iterable, Any
from collections import Counter


class Vocabulary:
    """
    Vocabulary manager with stable special-token index assignments and OOV handling.
    """

    # Fixed Special Tokens with deterministic index contracts
    PAD_TOKEN = "<pad>"
    UNK_TOKEN = "<unk>"
    BOS_TOKEN = "<bos>"
    EOS_TOKEN = "<eos>"
    MASK_TOKEN = "<mask>"

    PAD_IDX = 0
    UNK_IDX = 1
    BOS_IDX = 2
    EOS_IDX = 3
    MASK_IDX = 4

    SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN, MASK_TOKEN]

    def __init__(
        self,
        min_freq: int = 1,
        max_size: Optional[int] = None,
        tokens: Optional[Iterable[str]] = None
    ):
        self.min_freq = min_freq
        self.max_size = max_size

        self.token_to_idx: Dict[str, int] = {}
        self.idx_to_token: Dict[int, str] = {}
        self.token_counts: Counter = Counter()

        # Initialize fixed special tokens
        for idx, token in enumerate(self.SPECIAL_TOKENS):
            self.token_to_idx[token] = idx
            self.idx_to_token[idx] = token

        if tokens:
            self.build_vocab([list(tokens)], min_freq=self.min_freq, max_size=self.max_size)

    def __len__(self) -> int:
        return len(self.token_to_idx)

    def __contains__(self, token: str) -> bool:
        return token in self.token_to_idx

    def __getitem__(self, token: str) -> int:
        return self.token_to_idx.get(token, self.UNK_IDX)

    def lookup_token(self, idx: int) -> str:
        """Looks up token string by index, returning <unk> if out of bounds."""
        return self.idx_to_token.get(idx, self.UNK_TOKEN)

    def add_token(self, token: str) -> int:
        """Adds a single token to vocabulary if not already present."""
        if token in self.token_to_idx:
            return self.token_to_idx[token]

        new_idx = len(self.token_to_idx)
        self.token_to_idx[token] = new_idx
        self.idx_to_token[new_idx] = token
        return new_idx

    def build_vocab(
        self,
        token_sequences: Iterable[List[str]],
        min_freq: Optional[int] = None,
        max_size: Optional[int] = None
    ) -> None:
        """
        Builds vocabulary from an iterable of token lists.
        Preserves special tokens at fixed indices (0-4).
        """
        if min_freq is not None:
            self.min_freq = min_freq
        if max_size is not None:
            self.max_size = max_size

        # Reset counts and word tokens (retaining special tokens)
        self.token_to_idx = {tok: idx for idx, tok in enumerate(self.SPECIAL_TOKENS)}
        self.idx_to_token = {idx: tok for idx, tok in enumerate(self.SPECIAL_TOKENS)}
        self.token_counts = Counter()

        # 1. Count token occurrences across all sequences
        for seq in token_sequences:
            for token in seq:
                # Do not re-count special tokens as vocabulary tokens
                if token not in self.SPECIAL_TOKENS:
                    self.token_counts[token] += 1

        # 2. Filter tokens by min_freq and sort by frequency (then alphabetically for determinism)
        sorted_tokens = sorted(
            [t for t, c in self.token_counts.items() if c >= self.min_freq],
            key=lambda t: (-self.token_counts[t], t)
        )

        # 3. Apply max_size budget (accounting for 5 special tokens)
        if self.max_size is not None:
            budget = max(0, self.max_size - len(self.SPECIAL_TOKENS))
            sorted_tokens = sorted_tokens[:budget]

        # 4. Assign deterministic stable sequential indices starting at index 5
        for token in sorted_tokens:
            new_idx = len(self.token_to_idx)
            self.token_to_idx[token] = new_idx
            self.idx_to_token[new_idx] = token

    def encode(
        self,
        tokens: List[str],
        add_bos: bool = False,
        add_eos: bool = False
    ) -> List[int]:
        """
        Encodes a list of token strings into vocabulary indices.
        Unseen/OOV tokens are mapped to UNK_IDX (1).
        """
        if not tokens:
            indices: List[int] = []
        else:
            indices = [self.token_to_idx.get(t, self.UNK_IDX) for t in tokens]

        if add_bos:
            indices = [self.BOS_IDX] + indices
        if add_eos:
            indices = indices + [self.EOS_IDX]

        return indices

    def decode(
        self,
        indices: List[int],
        skip_special_tokens: bool = False
    ) -> List[str]:
        """
        Decodes a list of integer indices back to token strings.
        """
        if not indices:
            return []

        tokens: List[str] = []
        for idx in indices:
            token = self.idx_to_token.get(idx, self.UNK_TOKEN)
            if skip_special_tokens and token in self.SPECIAL_TOKENS:
                continue
            tokens.append(token)
        return tokens

    def get_frequency(self, token: str) -> int:
        """Returns the training frequency of the given token."""
        return self.token_counts.get(token, 0)
