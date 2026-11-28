"""padding.py - Sequence Padding, Truncation, and Attention Mask Generation.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.2)

Provides robust padding, truncation, and batch structuring utilities:
1. Pre-padding and post-padding (default pad token index = 0 / <pad>).
2. Pre-truncation and post-truncation to a target maximum sequence length.
3. Attention-mask generation:
   - 1 for real content tokens.
   - 0 for padded positions.
4. Dynamic batch padding:
   - Pads batch to the length of the longest sequence in the batch (or explicit max_length).
5. Safe handling of empty sequences and empty batches.
6. Optional PyTorch tensor conversion via SequenceBatch.to_torch().
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Any, Union


@dataclass
class SequenceBatch:
    """
    Container for a batch of padded sequences with corresponding attention masks.
    """
    padded_tokens: List[List[int]]
    attention_mask: List[List[int]]
    lengths: List[int]

    @property
    def batch_size(self) -> int:
        return len(self.padded_tokens)

    @property
    def max_len(self) -> int:
        return len(self.padded_tokens[0]) if self.padded_tokens else 0

    def to_torch(self, device: Optional[Any] = None) -> Dict[str, Any]:
        """
        Converts batch lists to PyTorch LongTensors if PyTorch is available.
        """
        try:
            import torch
            return {
                "input_ids": torch.tensor(self.padded_tokens, dtype=torch.long, device=device),
                "attention_mask": torch.tensor(self.attention_mask, dtype=torch.long, device=device),
                "lengths": torch.tensor(self.lengths, dtype=torch.long, device=device)
            }
        except ImportError:
            raise ImportError(
                "PyTorch is not available. Install torch to use SequenceBatch.to_torch()."
            )


def truncate_sequence(
    sequence: List[int],
    max_length: int,
    truncation_side: str = "post"
) -> List[int]:
    """
    Truncates a sequence to max_length.

    Parameters:
    -----------
    sequence: List[int]
        Input sequence of token indices.
    max_length: int
        Maximum allowed sequence length.
    truncation_side: str
        'post' (default): keeps first max_length tokens, drops trailing tokens.
        'pre': keeps last max_length tokens, drops leading tokens.
    """
    if len(sequence) <= max_length:
        return list(sequence)

    if truncation_side == "post":
        return sequence[:max_length]
    elif truncation_side == "pre":
        return sequence[-max_length:]
    else:
        raise ValueError(f"Unknown truncation_side: '{truncation_side}'. Expected 'post' or 'pre'.")


def pad_sequence(
    sequence: List[int],
    target_length: int,
    pad_idx: int = 0,
    padding_side: str = "post"
) -> Tuple[List[int], List[int]]:
    """
    Pads a single sequence to target_length and generates its attention mask.

    Returns:
    --------
    Tuple[List[int], List[int]]: (padded_sequence, attention_mask)
    """
    seq_len = len(sequence)
    if seq_len >= target_length:
        # Sequence already meets or exceeds target length
        padded = list(sequence[:target_length])
        mask = [1] * len(padded)
        return padded, mask

    pad_needed = target_length - seq_len
    pad_tokens = [pad_idx] * pad_needed
    pad_mask = [0] * pad_needed

    if padding_side == "post":
        padded = list(sequence) + pad_tokens
        mask = [1] * seq_len + pad_mask
    elif padding_side == "pre":
        padded = pad_tokens + list(sequence)
        mask = pad_mask + [1] * seq_len
    else:
        raise ValueError(f"Unknown padding_side: '{padding_side}'. Expected 'post' or 'pre'.")

    return padded, mask


def pad_batch(
    sequences: List[List[int]],
    max_length: Optional[int] = None,
    pad_idx: int = 0,
    padding_side: str = "post",
    truncation_side: str = "post"
) -> SequenceBatch:
    """
    Pads and truncates a batch of sequences, generating unified 2D padded tokens and masks.

    Parameters:
    -----------
    sequences: List[List[int]]
        List of integer token lists.
    max_length: Optional[int]
        If specified, truncates and pads all sequences to max_length.
        If None, dynamically pads to the length of the longest sequence in the batch.
    pad_idx: int
        Pad token index (default 0 for <pad>).
    padding_side: str
        'post' (default) or 'pre'.
    truncation_side: str
        'post' (default) or 'pre'.
    """
    if not sequences:
        return SequenceBatch(padded_tokens=[], attention_mask=[], lengths=[])

    # 1. Truncate if max_length is specified
    truncated_seqs: List[List[int]] = []
    lengths: List[int] = []
    for seq in sequences:
        if max_length is not None:
            t_seq = truncate_sequence(seq, max_length=max_length, truncation_side=truncation_side)
        else:
            t_seq = list(seq)
        truncated_seqs.append(t_seq)
        lengths.append(len(t_seq))

    # 2. Determine target batch length
    if max_length is not None:
        target_len = max_length
    else:
        target_len = max(lengths) if lengths else 0

    # 3. Apply padding and construct attention masks
    padded_batch: List[List[int]] = []
    mask_batch: List[List[int]] = []

    for seq in truncated_seqs:
        padded, mask = pad_sequence(
            seq,
            target_length=target_len,
            pad_idx=pad_idx,
            padding_side=padding_side
        )
        padded_batch.append(padded)
        mask_batch.append(mask)

    return SequenceBatch(
        padded_tokens=padded_batch,
        attention_mask=mask_batch,
        lengths=lengths
    )
