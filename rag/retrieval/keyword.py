"""keyword.py - Technical Keyword and Code-Symbol Retriever.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.3)

Provides:
- KeywordRetriever: BM25-style lexical matching optimized for software engineering text,
  preserving code identifiers, camelCase terms, snake_case symbols, exception types,
  filenames, and error strings with non-destructive tokenization.
"""

from typing import List, Dict, Any, Optional, Tuple, Set
import re
import math
from collections import Counter

from rag.vector_store.base import BaseVectorStore, VectorRecord
from rag.retrieval.base import BaseRetriever
from rag.retrieval.models import RetrievalResult, RetrievalStrategy
from rag.retrieval.filters import MetadataFilter


# Common non-technical English stopwords to down-weight in lexical search
# Technical terms (e.g., error, test, file, get, set, run) are intentionally preserved
ENGLISH_STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can't", "cannot", "could", "couldn't",
    "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during",
    "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't",
    "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i",
    "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's",
    "its", "itself", "let's", "me", "more", "most", "mustn't", "my", "myself",
    "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought",
    "our", "ours", "ourselves", "out", "over", "own", "same", "shan't", "she",
    "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves",
    "then", "there", "there's", "these", "they", "they'd", "they'll", "they're",
    "they've", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were",
    "weren't", "what", "what's", "when", "when's", "where", "where's", "which",
    "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would",
    "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves"
}


def tokenize_technical_text(text: str) -> List[str]:
    """
    Extracts technical tokens while preserving identifiers, snake_case,
    CamelCase, dot-notation methods, and error terms.
    
    Example:
    'ConnectionRefusedError: redis://127.0.0.1:6379 failed in runner.py' ->
    ['connectionrefusederror', 'connection', 'refused', 'error', 'redis',
     '127.0.0.1', '6379', 'failed', 'runner.py', 'runner', 'py']
    """
    if not text:
        return []

    tokens: List[str] = []
    # Primary regex splitting preserving compound terms and symbols
    raw_words = re.findall(r"[A-Za-z0-9_.\-:/]+|[A-Za-z]+", text)

    for word in raw_words:
        clean_word = word.strip(".,;:()[]{}\"'`").lower()
        if not clean_word:
            continue

        tokens.append(clean_word)

        # Decompose snake_case (e.g. test_runner_error -> test, runner, error)
        if "_" in clean_word:
            parts = clean_word.split("_")
            for p in parts:
                if p and len(p) > 1:
                    tokens.append(p)

        # Decompose dotted filenames or methods (e.g. runner.py -> runner, py)
        if "." in clean_word and not re.match(r"^\d+\.\d+", clean_word):
            parts = clean_word.split(".")
            for p in parts:
                if p and len(p) > 1:
                    tokens.append(p)

        # Decompose CamelCase (e.g. ConnectionRefusedError -> connection, refused, error)
        camel_parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\d|\W|$)|\d+", word)
        if len(camel_parts) > 1:
            for cp in camel_parts:
                cp_lower = cp.lower()
                if cp_lower and len(cp_lower) > 1:
                    tokens.append(cp_lower)

    return tokens


class KeywordRetriever(BaseRetriever):
    """
    Lexical BM25-based keyword retriever for technical code and log text.
    """

    def __init__(
        self,
        vector_store: BaseVectorStore,
        k1: float = 1.5,
        b: float = 0.75,
        exact_match_boost: float = 2.0,
    ) -> None:
        self.vector_store = vector_store
        self.k1 = k1
        self.b = b
        self.exact_match_boost = exact_match_boost

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        min_score: Optional[float] = None,
    ) -> List[RetrievalResult]:
        """
        Executes BM25 keyword matching for query against stored chunks.
        """
        clean_query = self._validate_query(query, top_k)

        if self.vector_store.count() == 0:
            return []

        MetadataFilter.validate_filters(filters)

        all_records = self.vector_store.list_records()
        # Filter records according to metadata constraints
        records: List[VectorRecord] = [
            r for r in all_records
            if MetadataFilter.matches(
                metadata=r.metadata,
                filters=filters,
                document_id=r.document_id,
                source_path=r.metadata.get("source_path"),
            )
        ]

        if not records:
            return []

        # Tokenize query
        query_tokens = [
            t for t in tokenize_technical_text(clean_query)
            if t not in ENGLISH_STOPWORDS or len(t) > 3
        ]

        if not query_tokens:
            # Fallback if query only had stop words
            query_tokens = tokenize_technical_text(clean_query)

        if not query_tokens:
            return []

        query_counts = Counter(query_tokens)
        query_lower = clean_query.lower()

        # Tokenize corpus and compute document lengths
        doc_tokens_list: List[List[str]] = []
        doc_counters: List[Counter] = []
        doc_lengths: List[int] = []
        term_doc_counts: Counter = Counter()

        for rec in records:
            dtoks = tokenize_technical_text(rec.text)
            doc_tokens_list.append(dtoks)
            c = Counter(dtoks)
            doc_counters.append(c)
            doc_lengths.append(len(dtoks))
            for unique_t in c.keys():
                term_doc_counts[unique_t] += 1

        num_docs = len(records)
        avg_doc_len = sum(doc_lengths) / max(1, num_docs)

        scored_candidates: List[Tuple[float, VectorRecord]] = []

        for idx, rec in enumerate(records):
            doc_len = doc_lengths[idx]
            doc_counter = doc_counters[idx]
            bm25_score = 0.0

            for q_term, q_tf in query_counts.items():
                df = term_doc_counts.get(q_term, 0)
                if df == 0:
                    continue

                # Standard Robertson-Spärck Jones IDF
                idf = math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5)) + 1.0

                tf = doc_counter.get(q_term, 0)
                if tf > 0:
                    # BM25 term saturation
                    denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / max(1e-6, avg_doc_len)))
                    term_score = idf * ((tf * (self.k1 + 1.0)) / denom)
                    bm25_score += term_score

            # Boost exact substring matches of full query phrase or technical identifier
            rec_text_lower = rec.text.lower()
            if query_lower in rec_text_lower:
                bm25_score *= self.exact_match_boost

            if bm25_score > 0.0:
                if min_score is not None and bm25_score < min_score:
                    continue
                scored_candidates.append((bm25_score, rec))

        # Deterministic sort: descending by score, ascending by chunk_id
        scored_candidates.sort(key=lambda item: (-item[0], item[1].chunk_id))

        top_candidates = scored_candidates[:top_k]
        results: List[RetrievalResult] = []

        for rank_idx, (kw_score, rec) in enumerate(top_candidates, start=1):
            source_path = rec.metadata.get("source_path", "")
            results.append(
                RetrievalResult(
                    chunk_id=rec.chunk_id,
                    document_id=rec.document_id,
                    text=rec.text,
                    source_path=source_path,
                    metadata=rec.metadata,
                    strategy=RetrievalStrategy.KEYWORD,
                    score=kw_score,
                    keyword_score=kw_score,
                    rank=rank_idx,
                )
            )

        return results
