"""transformer_model.py - Complete Encoder-Decoder Transformer Architecture.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.6)

Implements the complete Sequence-to-Sequence Transformer architecture:
    Source Tokens -> Src Embedding * sqrt(d_model) + PosEncoding -> Encoder
    Target Tokens -> Tgt Embedding * sqrt(d_model) + PosEncoding -> Decoder (with Encoder Memory)
    Decoder Output -> Linear Projection -> Target Vocabulary Logits (unnormalized)

Key Features:
1. Configurable source and target vocabulary sizes.
2. Configurable model dimension (d_model), attention heads, feed-forward dimension (d_ff),
   and number of encoder/decoder layers.
3. Automatic source padding mask, target padding mask, and target causal mask construction.
4. Separate encode() and decode() methods supporting step-by-step auto-regressive generation.
5. Returns raw logits with shape (batch_size, tgt_len, tgt_vocab_size) for CrossEntropyLoss.
"""

from typing import Tuple, Optional, Dict, Any, List
import math
import torch
import torch.nn as nn

from .positional_encoding import PositionalEncoding
from .encoder import TransformerEncoder
from .decoder import TransformerDecoder, generate_causal_mask


def create_padding_mask(seq: torch.Tensor, pad_idx: int = 0) -> torch.Tensor:
    """
    Creates a binary padding mask where 1 indicates real tokens and 0 indicates padding.

    Parameters:
    -----------
    seq: torch.Tensor
        Token ID tensor of shape (batch_size, seq_len).
    pad_idx: int
        Index used for padding tokens.

    Returns:
    --------
    torch.Tensor: Float or boolean mask of shape (batch_size, seq_len).
    """
    return (seq != pad_idx).float()


def create_target_mask(tgt: torch.Tensor, pad_idx: int = 0) -> torch.Tensor:
    """
    Creates a combined causal and padding mask for target sequences.

    Parameters:
    -----------
    tgt: torch.Tensor
        Target token ID tensor of shape (batch_size, tgt_len).
    pad_idx: int
        Index used for padding tokens.

    Returns:
    --------
    torch.Tensor: Boolean mask of shape (batch_size, tgt_len, tgt_len).
    """
    batch_size, tgt_len = tgt.shape
    device = tgt.device

    # 1. Causal mask: lower-triangular (tgt_len, tgt_len)
    causal_mask = generate_causal_mask(tgt_len, device=device)  # (tgt_len, tgt_len)

    # 2. Padding mask: (batch_size, 1, tgt_len)
    pad_mask = (tgt != pad_idx).unsqueeze(1)  # (batch_size, 1, tgt_len)

    # 3. Combined mask: (batch_size, tgt_len, tgt_len)
    # Position (b, i, j) is True only if j <= i and tgt[b, j] is not pad
    combined_mask = causal_mask.unsqueeze(0) & pad_mask

    return combined_mask


class TransformerModel(nn.Module):
    """
    Encoder-Decoder Transformer Model.
    """

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 64,
        num_heads: int = 4,
        num_encoder_layers: int = 2,
        num_decoder_layers: int = 2,
        d_ff: int = 128,
        max_len: int = 512,
        dropout_p: float = 0.1,
        activation: str = "relu",
        pad_idx: int = 0
    ):
        super().__init__()
        if src_vocab_size <= 0:
            raise ValueError(f"src_vocab_size must be positive, got {src_vocab_size}")
        if tgt_vocab_size <= 0:
            raise ValueError(f"tgt_vocab_size must be positive, got {tgt_vocab_size}")
        if d_model <= 0 or num_heads <= 0 or num_encoder_layers <= 0 or num_decoder_layers <= 0:
            raise ValueError("All layer counts and dimensions must be positive integers.")
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads}).")

        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.pad_idx = pad_idx

        # 1. Embeddings
        self.src_embedding = nn.Embedding(src_vocab_size, d_model, padding_idx=pad_idx)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model, padding_idx=pad_idx)
        self.scale = math.sqrt(d_model)

        # 2. Positional Encodings
        self.src_pos_encoder = PositionalEncoding(d_model=d_model, max_len=max_len, dropout_p=dropout_p)
        self.tgt_pos_encoder = PositionalEncoding(d_model=d_model, max_len=max_len, dropout_p=dropout_p)

        # 3. Transformer Encoder & Decoder Stacks
        self.encoder = TransformerEncoder(
            num_layers=num_encoder_layers,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            dropout_p=dropout_p,
            activation=activation
        )
        self.decoder = TransformerDecoder(
            num_layers=num_decoder_layers,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            dropout_p=dropout_p,
            activation=activation
        )

        # 4. Final output projection to target vocabulary logits
        self.output_projection = nn.Linear(d_model, tgt_vocab_size)

    def encode(
        self,
        src: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Encodes source token sequence.

        Parameters:
        -----------
        src: torch.Tensor
            Source token IDs: (batch_size, src_len).
        src_mask: Optional[torch.Tensor]
            Source padding mask: (batch_size, src_len) or (batch_size, 1, 1, src_len).

        Returns:
        --------
        Tuple[torch.Tensor, List[torch.Tensor]]:
            - Memory tensor: (batch_size, src_len, d_model).
            - List of encoder layer attention weights.
        """
        src_embed = self.src_embedding(src) * self.scale
        src_encoded = self.src_pos_encoder(src_embed)
        memory, enc_attn = self.encoder(src_encoded, mask=src_mask)
        return memory, enc_attn

    def decode(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        """
        Decodes target sequence given encoder memory representations.

        Parameters:
        -----------
        tgt: torch.Tensor
            Target token IDs: (batch_size, tgt_len).
        memory: torch.Tensor
            Encoder outputs: (batch_size, src_len, d_model).
        tgt_mask: Optional[torch.Tensor]
            Target causal and padding mask: (batch_size, tgt_len, tgt_len).
        memory_mask: Optional[torch.Tensor]
            Source padding mask: (batch_size, src_len) or (batch_size, 1, 1, src_len).

        Returns:
        --------
        Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
            - Decoder representations: (batch_size, tgt_len, d_model).
            - List of decoder self-attention weights.
            - List of decoder cross-attention weights.
        """
        tgt_embed = self.tgt_embedding(tgt) * self.scale
        tgt_encoded = self.tgt_pos_encoder(tgt_embed)
        dec_out, self_attn, cross_attn = self.decoder(
            tgt_encoded,
            memory=memory,
            tgt_mask=tgt_mask,
            memory_mask=memory_mask
        )
        return dec_out, self_attn, cross_attn

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Complete forward pass of Encoder-Decoder Transformer.

        Parameters:
        -----------
        src: torch.Tensor
            Source token IDs: (batch_size, src_len).
        tgt: torch.Tensor
            Target token IDs: (batch_size, tgt_len).
        src_mask: Optional[torch.Tensor]
            Optional source mask. If None, automatically derived from pad_idx.
        tgt_mask: Optional[torch.Tensor]
            Optional target mask. If None, automatically combines causal and pad masks.

        Returns:
        --------
        Tuple[torch.Tensor, Dict[str, Any]]:
            - Logits: (batch_size, tgt_len, tgt_vocab_size).
            - Attention dictionary containing encoder, decoder self, and decoder cross attention.
        """
        if src.ndim != 2:
            raise ValueError(f"Expected 2D src tensor (batch_size, src_len), got {src.ndim}D")
        if tgt.ndim != 2:
            raise ValueError(f"Expected 2D tgt tensor (batch_size, tgt_len), got {tgt.ndim}D")

        # 1. Automatic mask creation if not provided
        if src_mask is None:
            src_mask = create_padding_mask(src, pad_idx=self.pad_idx)
        if tgt_mask is None:
            tgt_mask = create_target_mask(tgt, pad_idx=self.pad_idx)

        # 2. Encode source sequence
        memory, enc_attn = self.encode(src, src_mask=src_mask)

        # 3. Decode target sequence with memory cross-attention
        dec_out, dec_self_attn, dec_cross_attn = self.decode(
            tgt,
            memory=memory,
            tgt_mask=tgt_mask,
            memory_mask=src_mask
        )

        # 4. Project to target vocabulary logits
        logits = self.output_projection(dec_out)

        attentions = {
            "encoder_self_attention": enc_attn,
            "decoder_self_attention": dec_self_attn,
            "decoder_cross_attention": dec_cross_attn
        }

        return logits, attentions
