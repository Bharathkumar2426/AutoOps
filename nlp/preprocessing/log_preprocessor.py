"""log_preprocessor.py - Integrated NLP Preprocessing Pipeline for Software Logs.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.1)

Combines text normalization, entity masking, tokenization, operational stop-word
management, and optional morphological reduction (stemming/lemmatization) into a
deterministic, CPU-friendly pipeline.

Returns structured ProcessedLog dataclass instances that retain access to the
original raw message alongside normalized, masked, and tokenized representations.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
import re

from .text_cleaner import TextCleaner
from .stop_words import filter_stop_words, OPERATIONAL_STOP_WORDS, GENERAL_ENGLISH_STOP_WORDS
from .stem_lemmatize import StemLemmatizeProcessor, WordNetCorpusUnavailableError


@dataclass
class ProcessedLog:
    """
    Structured container for a preprocessed software log entry.
    """
    raw_message: str
    cleaned_message: str
    masked_message: str
    tokens: List[str]
    entities_found: Dict[str, List[str]] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def token_count(self) -> int:
        return len(self.tokens)


class LogPreprocessor:
    """
    Integrated preprocessing pipeline for operational software logs.
    """

    # Token pattern that extracts either entity tags (<IP>, <PATH>, etc.) or alphanumeric words
    TOKEN_REGEX = re.compile(r'<[A-Z_]+>|[a-zA-Z0-9_\.]+')

    def __init__(
        self,
        lowercase: bool = True,
        mask_entities: bool = True,
        remove_stop_words: bool = False,
        preserve_operational_tokens: bool = True,
        stem: bool = False,
        lemmatize: bool = False,
        fallback_to_stemmer: bool = True
    ):
        self.lowercase = lowercase
        self.mask_entities_flag = mask_entities
        self.remove_stop_words = remove_stop_words
        self.preserve_operational_tokens = preserve_operational_tokens
        self.stem = stem
        self.lemmatize = lemmatize
        self.fallback_to_stemmer = fallback_to_stemmer

        self.cleaner = TextCleaner(lowercase=self.lowercase)
        self.stem_lemma_processor = StemLemmatizeProcessor(
            fallback_to_stemmer=self.fallback_to_stemmer
        )

    def tokenize(self, text: str) -> List[str]:
        """
        Tokenizes text into word-level tokens, protecting entity tags such as <IP>, <PATH>.
        """
        if not text:
            return []
        tokens = self.TOKEN_REGEX.findall(text)
        # Strip trailing dots from punctuation splitting, but preserve <TAG>
        cleaned_tokens = []
        for t in tokens:
            if t.startswith("<") and t.endswith(">"):
                cleaned_tokens.append(t)
            else:
                # Strip leading/trailing dots unless it's a version/float
                stripped = t.strip(".")
                if stripped:
                    cleaned_tokens.append(stripped)
        return cleaned_tokens

    def preprocess(self, message: Any) -> ProcessedLog:
        """
        Processes a single raw log message through the pipeline.
        Safe against None, non-string, empty, and malformed inputs.
        """
        raw_str = "" if message is None else str(message)

        # 1. Normalization
        cleaned = self.cleaner.normalize(raw_str)

        # 2. Entity Masking
        if self.mask_entities_flag:
            masked, entities = self.cleaner.mask_entities(cleaned)
        else:
            masked = cleaned
            entities = {}

        # 3. Tokenization
        tokens = self.tokenize(masked)

        # 4. Stop-word filtering
        if self.remove_stop_words:
            tokens = filter_stop_words(
                tokens,
                preserve_operational=self.preserve_operational_tokens
            )

        # 5. Morphological reduction (Lemmatization or Stemming)
        reduction_meta = {"method": "none"}
        if self.lemmatize:
            try:
                tokens, is_fallback = self.stem_lemma_processor.lemmatize_tokens(tokens)
                reduction_meta = {
                    "method": "lemmatize_fallback_stem" if is_fallback else "lemmatize",
                    "wordnet_fallback": is_fallback
                }
            except WordNetCorpusUnavailableError:
                raise
        elif self.stem:
            tokens = self.stem_lemma_processor.stem_tokens(tokens)
            reduction_meta = {"method": "stem"}

        metadata = {
            "lowercase": self.lowercase,
            "masked": self.mask_entities_flag,
            "removed_stop_words": self.remove_stop_words,
            "preserved_operational_tokens": self.preserve_operational_tokens,
            "reduction": reduction_meta
        }

        return ProcessedLog(
            raw_message=raw_str,
            cleaned_message=cleaned,
            masked_message=masked,
            tokens=tokens,
            entities_found=entities,
            metadata=metadata
        )

    def preprocess_batch(self, messages: List[Any]) -> List[ProcessedLog]:
        """
        Processes a batch of raw log messages.
        """
        if not messages:
            return []
        return [self.preprocess(m) for m in messages]
