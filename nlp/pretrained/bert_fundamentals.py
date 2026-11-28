"""bert_fundamentals.py - Educational Foundations of BERT & Pretrained Transformers.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.7)

Provides mathematical demonstrations and foundational components of BERT:
1. Bidirectional Contextual Representations vs. Static Embeddings (One-Hot, Word2Vec, GloVe).
2. BERT Input Embeddings:
       E = E_token + E_position + E_segment
3. Special Tokens: [CLS], [SEP], [MASK], [PAD], [UNK].
4. Masked Language Modeling (MLM) simulation: 15% token masking (80% [MASK], 10% random, 10% unchanged).
5. Next Sentence Prediction (NSP) framing: [CLS] Sentence A [SEP] Sentence B [SEP].
6. Architectural comparisons: BERT vs. DistilBERT vs. RoBERTa.
"""

from typing import List, Dict, Tuple, Optional, Any
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

from nlp.transformers.encoder import TransformerEncoderLayer


# BERT Canonical Special Tokens
CLS_TOKEN = "[CLS]"
SEP_TOKEN = "[SEP]"
MASK_TOKEN = "[MASK]"
PAD_TOKEN = "[PAD]"
UNK_TOKEN = "[UNK]"

SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, CLS_TOKEN, SEP_TOKEN, MASK_TOKEN]


class BERTEmbeddings(nn.Module):
    """
    Constructs the three-way additive BERT embedding:
        E = E_token + E_position + E_segment

    Where:
    - E_token:    Token identity embedding from vocabulary.
    - E_position: Learned positional embedding (unlike sinusoidal Transformer).
    - E_segment:  Token-type embedding distinguishing Sentence A (0) from Sentence B (1).
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int = 64,
        max_position_embeddings: int = 512,
        type_vocab_size: int = 2,
        dropout_p: float = 0.1,
        pad_idx: int = 0
    ):
        super().__init__()
        if vocab_size <= 0 or hidden_size <= 0:
            raise ValueError("vocab_size and hidden_size must be positive integers.")

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.max_position_embeddings = max_position_embeddings

        self.token_embeddings = nn.Embedding(vocab_size, hidden_size, padding_idx=pad_idx)
        self.position_embeddings = nn.Embedding(max_position_embeddings, hidden_size)
        self.segment_embeddings = nn.Embedding(type_vocab_size, hidden_size)

        self.layer_norm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(p=dropout_p) if dropout_p > 0.0 else None

    def forward(
        self,
        input_ids: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Parameters:
        -----------
        input_ids: torch.Tensor
            2D LongTensor of shape (batch_size, seq_len).
        token_type_ids: Optional[torch.Tensor]
            Segment indices of shape (batch_size, seq_len). Defaults to all 0s (Sentence A).

        Returns:
        --------
        torch.Tensor: Combined embeddings of shape (batch_size, seq_len, hidden_size).
        """
        if input_ids.ndim != 2:
            raise ValueError(f"Expected 2D input_ids (batch_size, seq_len), got {input_ids.ndim}D")

        batch_size, seq_len = input_ids.shape
        if seq_len > self.max_position_embeddings:
            raise ValueError(
                f"seq_len ({seq_len}) exceeds max_position_embeddings ({self.max_position_embeddings})"
            )

        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)

        # 1. Token Embeddings: (batch_size, seq_len, hidden_size)
        words_embeddings = self.token_embeddings(input_ids)

        # 2. Position Embeddings: (1, seq_len, hidden_size)
        position_ids = torch.arange(seq_len, dtype=torch.long, device=input_ids.device).unsqueeze(0)
        position_embeddings = self.position_embeddings(position_ids)

        # 3. Segment (Token-Type) Embeddings: (batch_size, seq_len, hidden_size)
        segment_embeddings = self.segment_embeddings(token_type_ids)

        # 4. Additive fusion
        embeddings = words_embeddings + position_embeddings + segment_embeddings
        embeddings = self.layer_norm(embeddings)

        if self.dropout is not None:
            embeddings = self.dropout(embeddings)

        return embeddings


def simulate_mlm_masking(
    tokens: List[str],
    vocab_tokens: List[str],
    mask_prob: float = 0.15,
    mask_token_prob: float = 0.80,
    random_token_prob: float = 0.10,
    seed: Optional[int] = None
) -> Tuple[List[str], List[Tuple[int, str]]]:
    """
    Demonstrates the BERT Masked Language Model (MLM) 80/10/10 pretraining corruption:
    - 15% of candidate tokens are selected.
    - Out of those:
      - 80% replaced with [MASK].
      - 10% replaced with a random token.
      - 10% kept unchanged.

    Parameters:
    -----------
    tokens: List[str]
        Input token list (including [CLS], [SEP] etc.).
    vocab_tokens: List[str]
        Available vocabulary words for random replacement.
    mask_prob: float
        Probability of masking a token.
    mask_token_prob: float
        Fraction of selected tokens replaced with [MASK].
    random_token_prob: float
        Fraction of selected tokens replaced with a random word.
    seed: Optional[int]
        Random seed for deterministic demonstration.

    Returns:
    --------
    Tuple[List[str], List[Tuple[int, str]]]:
        - Masked token list.
        - Ground truth targets as list of (position, original_token) tuples.
    """
    if seed is not None:
        rng = random.Random(seed)
    else:
        rng = random.Random()

    protected = {CLS_TOKEN, SEP_TOKEN, PAD_TOKEN, UNK_TOKEN, MASK_TOKEN}
    eligible_indices = [i for i, t in enumerate(tokens) if t not in protected]

    masked_tokens = list(tokens)
    masked_targets: List[Tuple[int, str]] = []

    for idx in eligible_indices:
        if rng.random() < mask_prob:
            original = tokens[idx]
            masked_targets.append((idx, original))
            r = rng.random()
            if r < mask_token_prob:
                masked_tokens[idx] = MASK_TOKEN
            elif r < (mask_token_prob + random_token_prob) and vocab_tokens:
                masked_tokens[idx] = rng.choice(vocab_tokens)
            else:
                # Kept unchanged (10%)
                masked_tokens[idx] = original

    return masked_tokens, masked_targets


def format_sentence_pair_for_nsp(
    sentence_a: List[str],
    sentence_b: List[str]
) -> Tuple[List[str], List[int]]:
    """
    Formats a sentence pair for BERT's Next Sentence Prediction (NSP) pretraining objective:
        Tokens:   [CLS] + sentence_a + [SEP] + sentence_b + [SEP]
        Segments:   0         0        0         1        1

    Returns:
    --------
    Tuple[List[str], List[int]]:
        - Sequence of formatted tokens.
        - Matching token_type_ids (0 for Sentence A, 1 for Sentence B).
    """
    tokens = [CLS_TOKEN] + sentence_a + [SEP_TOKEN] + sentence_b + [SEP_TOKEN]
    token_type_ids = [0] * (len(sentence_a) + 2) + [1] * (len(sentence_b) + 1)
    return tokens, token_type_ids


class PolysemyContextualDemo:
    """
    Demonstrates the difference between Static and Contextual Word Embeddings.

    For example, the operational word 'pool' has different contextual meanings:
    - Log 1: 'Database connection pool exhausted' (infrastructure resource)
    - Log 2: 'Thread worker pool execution timeout' (concurrency scheduler)
    - Non-ops: 'Recreational swimming pool temperature' (physical facility)

    Static word embeddings (Word2Vec, GloVe) assign an identical invariant vector
    to 'pool' in all three contexts. Contextual embeddings compute distinct vectors
    based on bidirectional self-attention with surrounding tokens.
    """

    @staticmethod
    def demonstrate_contextual_divergence(hidden_size: int = 16, seed: int = 42) -> Dict[str, float]:
        """
        Runs an educational demonstration showing how self-attention transforms
        identical input embeddings into distinct contextual representations.
        """
        torch.manual_seed(seed)

        # 3 toy sequences where token index 2 is 'pool'
        # Seq 1: [db, connection, pool]
        # Seq 2: [thread, worker, pool]
        vocab_size = 10
        pool_idx = 2

        # Static embedding table
        static_embed = nn.Embedding(vocab_size, hidden_size)

        seq1 = torch.tensor([[5, 6, pool_idx]])
        seq2 = torch.tensor([[7, 8, pool_idx]])

        # 1. Static representations of 'pool'
        static_vec1 = static_embed(seq1)[0, 2]
        static_vec2 = static_embed(seq2)[0, 2]
        static_cosine = F.cosine_similarity(static_vec1, static_vec2, dim=0).item()

        # 2. Contextual representation through a Transformer Encoder Layer
        encoder_layer = TransformerEncoderLayer(d_model=hidden_size, num_heads=2, d_ff=32)
        encoder_layer.eval()

        with torch.no_grad():
            x1 = static_embed(seq1)
            x2 = static_embed(seq2)
            ctx1, _ = encoder_layer(x1)
            ctx2, _ = encoder_layer(x2)

            ctx_pool1 = ctx1[0, 2]
            ctx_pool2 = ctx2[0, 2]
            contextual_cosine = F.cosine_similarity(ctx_pool1, ctx_pool2, dim=0).item()

        return {
            "static_cosine_similarity": round(static_cosine, 4),  # Exactly 1.0 (identical vector)
            "contextual_cosine_similarity": round(contextual_cosine, 4)  # < 1.0 (contextually shifted)
        }
