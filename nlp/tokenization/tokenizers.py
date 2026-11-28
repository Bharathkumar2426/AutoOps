"""tokenizers.py - Word, Character, and Byte-Pair Encoding (BPE) Tokenizers.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.2)

Provides three tokenization granularities for software logs and operational text:
1. WordTokenizer:
   Splits text into words, numbers, punctuation, and domain entity tags (<IP>, <NUM>, etc.).
2. CharTokenizer:
   Splits text into individual unicode characters, with optional preservation of special tags.
3. BPETokenizer:
   Educational Byte-Pair Encoding (BPE) algorithm implemented completely from scratch:
   - Word representations initialized as space-separated characters + '</w>'.
   - Adjacent symbol pairs counted across frequency-weighted corpus.
   - Most frequent pairs iteratively merged into new subword units.
   - Deterministic ordered merge rules recorded.
   - New and unseen words tokenized using learned merge priorities.
"""

from typing import List, Dict, Tuple, Set, Optional, Any
from collections import Counter, defaultdict
import re
import unicodedata


class WordTokenizer:
    """
    Word-level tokenizer for software logs.
    Preserves special entity tags (<IP>, <PATH>, <NUM>, etc.) and punctuation boundaries.
    """

    # Matches special tokens like <IP>, words with dots/underscores, or individual punctuation marks
    TOKEN_PATTERN = re.compile(r'<[a-zA-Z_]+>|[a-zA-Z0-9_\.]+|[^\w\s<>]')

    def __init__(self, lowercase: bool = False):
        self.lowercase = lowercase

    def tokenize(self, text: Any) -> List[str]:
        """
        Tokenizes text into word-level units.
        Safe against None, empty, and non-string inputs.
        """
        if text is None:
            return []
        if not isinstance(text, str):
            text = str(text)
        if not text.strip():
            return []

        if self.lowercase:
            text = text.lower()

        raw_tokens = self.TOKEN_PATTERN.findall(text)
        tokens: List[str] = []
        for t in raw_tokens:
            if t.startswith("<") and t.endswith(">"):
                # Preserve entity tags in canonical uppercase format
                tokens.append(t.upper())
            else:
                # Strip leading/trailing dots unless token is entirely dots or numbers with dots
                cleaned = t.strip()
                if cleaned:
                    tokens.append(cleaned)
        return tokens


class CharTokenizer:
    """
    Character-level tokenizer.
    Splits text into individual characters while optionally preserving special tokens.
    """

    TAG_PATTERN = re.compile(r'<[A-Z_]+>')

    def __init__(self, preserve_special_tokens: bool = True):
        self.preserve_special_tokens = preserve_special_tokens

    def tokenize(self, text: Any) -> List[str]:
        """
        Splits text into character tokens.
        Handles unicode normalization and empty inputs safely.
        """
        if text is None:
            return []
        if not isinstance(text, str):
            text = str(text)
        if not text:
            return []

        # Canonical decomposition/composition for consistent unicode characters
        text = unicodedata.normalize("NFKC", text)

        if not self.preserve_special_tokens:
            return list(text)

        # Preserve entity tags like <IP>, <NUM> intact
        tokens: List[str] = []
        last_idx = 0
        for match in self.TAG_PATTERN.finditer(text):
            start, end = match.span()
            if start > last_idx:
                tokens.extend(list(text[last_idx:start]))
            tokens.append(match.group(0))
            last_idx = end
        if last_idx < len(text):
            tokens.extend(list(text[last_idx:]))

        return tokens


class BPETokenizer:
    """
    Educational Byte-Pair Encoding (BPE) subword tokenizer implemented from scratch.

    Algorithm Summary:
    1. Training:
       - Each unique word in the training corpus is broken down into a sequence of characters
         with an end-of-word marker ('</w>').
       - Adjacent symbol pairs are counted across all vocabulary words weighted by frequency.
       - The most frequent pair is merged into a new symbol.
       - The merge rule (pair -> merged_symbol) is stored in an ordered list.
       - Merges continue until target num_merges or max_vocab_size is reached.
    2. Tokenization:
       - New words are initialized with character tokens + '</w>'.
       - Learned merge rules are applied greedily in the exact order they were learned.
       - Subwords are returned as a list of strings.
    """

    END_OF_WORD = "</w>"

    def __init__(self, lowercase: bool = True):
        self.lowercase = lowercase
        # Ordered list of learned merges: [('l', 'o'), ('lo', 'w</w>'), ...]
        self.merges: List[Tuple[str, str]] = []
        # Priority mapping for fast lookup during encoding: {('l', 'o'): 0, ...}
        self.merge_ranks: Dict[Tuple[str, str], int] = {}
        # Complete vocabulary of subwords + special tokens
        self.vocab: Set[str] = set()
        self.word_tokenizer = WordTokenizer(lowercase=self.lowercase)

    def _get_stats(self, word_freqs: Dict[Tuple[str, ...], int]) -> Counter:
        """
        Counts adjacent symbol pair frequencies across the dictionary of words.
        """
        pairs: Counter = Counter()
        for symbols, freq in word_freqs.items():
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                pairs[pair] += freq
        return pairs

    def _merge_vocab(
        self,
        pair: Tuple[str, str],
        word_freqs: Dict[Tuple[str, ...], int]
    ) -> Dict[Tuple[str, ...], int]:
        """
        Replaces all occurrences of `pair` with the merged symbol in the corpus words.
        """
        merged_freqs: Dict[Tuple[str, ...], int] = {}
        bigram = pair
        replacement = pair[0] + pair[1]

        for symbols, freq in word_freqs.items():
            new_symbols = []
            i = 0
            while i < len(symbols):
                if i < len(symbols) - 1 and symbols[i] == bigram[0] and symbols[i + 1] == bigram[1]:
                    new_symbols.append(replacement)
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            merged_freqs[tuple(new_symbols)] = freq
        return merged_freqs

    def train(
        self,
        corpus: List[str],
        max_vocab_size: int = 500,
        num_merges: Optional[int] = None
    ) -> None:
        """
        Trains BPE merge rules on a list of document strings.

        Parameters:
        -----------
        corpus: List[str]
            Raw text documents/log entries.
        max_vocab_size: int
            Maximum number of subword tokens in the final vocabulary.
        num_merges: Optional[int]
            Explicit limit on number of merge iterations. If None, runs until
            max_vocab_size is reached or no more valid pairs exist.
        """
        self.merges = []
        self.merge_ranks = {}
        self.vocab = set()

        if not corpus:
            return

        # 1. Build initial word counts from corpus
        raw_word_counts: Counter = Counter()
        for doc in corpus:
            words = self.word_tokenizer.tokenize(doc)
            for w in words:
                # Do not break down special tags like <IP>, <NUM>
                if w.startswith("<") and w.endswith(">"):
                    self.vocab.add(w)
                    continue
                raw_word_counts[w] += 1

        # 2. Represent each word as a tuple of characters + end-of-word marker
        word_freqs: Dict[Tuple[str, ...], int] = {}
        for word, count in raw_word_counts.items():
            chars = list(word) + [self.END_OF_WORD]
            word_freqs[tuple(chars)] = count
            for c in chars:
                self.vocab.add(c)

        # Determine merge budget
        if num_merges is None:
            num_merges = max(0, max_vocab_size - len(self.vocab))

        # 3. Iteratively find most frequent pair and merge
        for step in range(num_merges):
            if len(self.vocab) >= max_vocab_size:
                break

            pairs = self._get_stats(word_freqs)
            if not pairs:
                break

            # Select pair with highest frequency (deterministic tie-breaking by alphabetical order)
            best_pair = max(pairs.items(), key=lambda item: (item[1], -len("".join(item[0])), item[0]))[0]

            if pairs[best_pair] < 1:
                break

            word_freqs = self._merge_vocab(best_pair, word_freqs)
            self.merges.append(best_pair)
            self.merge_ranks[best_pair] = len(self.merges) - 1
            merged_symbol = best_pair[0] + best_pair[1]
            self.vocab.add(merged_symbol)

    def encode_word(self, word: str) -> List[str]:
        """
        Encodes a single word into learned BPE subwords.
        """
        if not word:
            return []
        if word.startswith("<") and word.endswith(">"):
            return [word]

        if self.lowercase:
            word = word.lower()

        # Initial character sequence + end marker
        symbols = list(word) + [self.END_OF_WORD]

        if len(symbols) <= 1 or not self.merges:
            return symbols

        while True:
            # Find all adjacent pairs present in the current symbols
            pairs = [(symbols[i], symbols[i + 1]) for i in range(len(symbols) - 1)]
            # Find the pair that was learned earliest (lowest rank in merge_ranks)
            valid_pairs = [p for p in pairs if p in self.merge_ranks]
            if not valid_pairs:
                break

            best_pair = min(valid_pairs, key=lambda p: self.merge_ranks[p])

            # Apply merge to symbols
            new_symbols = []
            i = 0
            while i < len(symbols):
                if i < len(symbols) - 1 and symbols[i] == best_pair[0] and symbols[i + 1] == best_pair[1]:
                    new_symbols.append(best_pair[0] + best_pair[1])
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols
            if len(symbols) == 1:
                break

        return symbols

    def tokenize(self, text: Any) -> List[str]:
        """
        Tokenizes arbitrary text into subwords using the fitted BPE model.
        """
        if text is None:
            return []
        if not isinstance(text, str):
            text = str(text)
        if not text.strip():
            return []

        words = self.word_tokenizer.tokenize(text)
        tokens: List[str] = []
        for w in words:
            if w.startswith("<") and w.endswith(">"):
                tokens.append(w)
            else:
                tokens.extend(self.encode_word(w))
        return tokens

    def decode(self, tokens: List[str]) -> str:
        """
        Reconstructs text from BPE subwords by concatenating subwords and removing </w>.
        """
        if not tokens:
            return ""

        text = ""
        for t in tokens:
            if t.endswith(self.END_OF_WORD):
                text += t[:-len(self.END_OF_WORD)] + " "
            elif t.startswith("<") and t.endswith(">"):
                text += t + " "
            else:
                text += t
        return text.strip()
