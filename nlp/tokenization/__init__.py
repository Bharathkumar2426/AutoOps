"""AutoOps AI - Tokenization and Text Representation Module (Subphase 5.2).

Exports:
- Tokenizers: WordTokenizer, CharTokenizer, BPETokenizer
- Vocabulary: Vocabulary
- Padding & Batching: pad_sequence, truncate_sequence, pad_batch, SequenceBatch
- Classical Representations: BagOfWords, NGramVectorizer, TfidfVectorizerScratch, extract_ngrams
"""

from .tokenizers import WordTokenizer, CharTokenizer, BPETokenizer
from .vocabulary import Vocabulary
from .padding import pad_sequence, truncate_sequence, pad_batch, SequenceBatch
from .text_representations import (
    BagOfWords,
    NGramVectorizer,
    TfidfVectorizerScratch,
    extract_ngrams
)

__all__ = [
    "WordTokenizer",
    "CharTokenizer",
    "BPETokenizer",
    "Vocabulary",
    "pad_sequence",
    "truncate_sequence",
    "pad_batch",
    "SequenceBatch",
    "BagOfWords",
    "NGramVectorizer",
    "TfidfVectorizerScratch",
    "extract_ngrams"
]
