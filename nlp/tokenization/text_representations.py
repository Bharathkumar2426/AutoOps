"""text_representations.py - Classical Numerical Representations (BoW, N-grams, TF-IDF).

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.2)

Provides pure mathematical implementations of classical NLP feature extractors:
1. Bag of Words (BoW):
   - Builds term frequency count vectors across a deterministic vocabulary.
2. N-Gram Vectorizer:
   - Extracts contiguous sequences of n items (unigrams, bigrams, trigrams).
   - Configurable ngram_range=(min_n, max_n) with deterministic feature sorting.
3. TF-IDF Vectorizer from Scratch:
   - Custom, mathematically rigorous implementation without relying on third-party fitters.
   - Exact mathematical formulation (matching Scikit-learn's default convention):
       smooth_idf=True:
           idf(t) = ln((1 + N) / (1 + df(t))) + 1
       tf-idf(t, d) = tf(t, d) * idf(t)
       l2_norm: v / sqrt(sum(v_i^2))
   - Handles empty documents, unseen terms, and zero-frequency edge cases safely.
"""

from typing import List, Dict, Tuple, Set, Optional, Any, Union
from collections import Counter
import math
import numpy as np


def extract_ngrams(tokens: List[str], n: int) -> List[str]:
    """
    Extracts contiguous n-grams from a list of tokens.
    Returns strings joined by spaces: e.g. ['database', 'connection'] for n=2 -> ['database connection']
    """
    if len(tokens) < n or n <= 0:
        return []
    return [" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


class BagOfWords:
    """
    Bag-of-Words (BoW) count vectorizer.
    Transforms tokenized documents into integer frequency vectors.
    """

    def __init__(self, max_features: Optional[int] = None):
        self.max_features = max_features
        self.vocabulary: Dict[str, int] = {}
        self.feature_names_: List[str] = []

    def fit(self, documents: List[List[str]]) -> "BagOfWords":
        """
        Builds vocabulary from an iterable of token lists.
        Sorts features alphabetically for deterministic column alignment.
        """
        term_counts: Counter = Counter()
        for doc in documents:
            for term in doc:
                term_counts[term] += 1

        # Sort alphabetically and optionally by frequency
        sorted_terms = sorted(term_counts.keys())
        if self.max_features is not None:
            # Select top max_features by frequency, break ties alphabetically
            sorted_terms = sorted(sorted_terms, key=lambda t: (-term_counts[t], t))[:self.max_features]
            sorted_terms = sorted(sorted_terms)

        self.vocabulary = {term: idx for idx, term in enumerate(sorted_terms)}
        self.feature_names_ = sorted_terms
        return self

    def transform(self, documents: List[List[str]]) -> np.ndarray:
        """
        Transforms documents into 2D NumPy integer count array of shape (len(docs), len(vocab)).
        Unseen terms are safely ignored.
        """
        if not self.vocabulary:
            return np.empty((len(documents), 0), dtype=np.int64)

        matrix = np.zeros((len(documents), len(self.vocabulary)), dtype=np.int64)
        for row_idx, doc in enumerate(documents):
            for term in doc:
                col_idx = self.vocabulary.get(term)
                if col_idx is not None:
                    matrix[row_idx, col_idx] += 1
        return matrix

    def fit_transform(self, documents: List[List[str]]) -> np.ndarray:
        return self.fit(documents).transform(documents)

    def get_feature_names(self) -> List[str]:
        return list(self.feature_names_)


class NGramVectorizer:
    """
    N-gram feature vectorizer supporting multi-order n-gram extraction (e.g. unigrams + bigrams).
    """

    def __init__(
        self,
        ngram_range: Tuple[int, int] = (1, 2),
        max_features: Optional[int] = None
    ):
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.vocabulary: Dict[str, int] = {}
        self.feature_names_: List[str] = []

    def _extract_doc_ngrams(self, tokens: List[str]) -> List[str]:
        all_ngrams: List[str] = []
        min_n, max_n = self.ngram_range
        for n in range(min_n, max_n + 1):
            all_ngrams.extend(extract_ngrams(tokens, n))
        return all_ngrams

    def fit(self, documents: List[List[str]]) -> "NGramVectorizer":
        ngram_counts: Counter = Counter()
        for doc in documents:
            ngrams = self._extract_doc_ngrams(doc)
            for ng in ngrams:
                ngram_counts[ng] += 1

        sorted_ngrams = sorted(ngram_counts.keys())
        if self.max_features is not None:
            sorted_ngrams = sorted(sorted_ngrams, key=lambda ng: (-ngram_counts[ng], ng))[:self.max_features]
            sorted_ngrams = sorted(sorted_ngrams)

        self.vocabulary = {ng: idx for idx, ng in enumerate(sorted_ngrams)}
        self.feature_names_ = sorted_ngrams
        return self

    def transform(self, documents: List[List[str]]) -> np.ndarray:
        if not self.vocabulary:
            return np.empty((len(documents), 0), dtype=np.int64)

        matrix = np.zeros((len(documents), len(self.vocabulary)), dtype=np.int64)
        for row_idx, doc in enumerate(documents):
            doc_ngrams = self._extract_doc_ngrams(doc)
            for ng in doc_ngrams:
                col_idx = self.vocabulary.get(ng)
                if col_idx is not None:
                    matrix[row_idx, col_idx] += 1
        return matrix

    def fit_transform(self, documents: List[List[str]]) -> np.ndarray:
        return self.fit(documents).transform(documents)

    def get_feature_names(self) -> List[str]:
        return list(self.feature_names_)


class TfidfVectorizerScratch:
    """
    Mathematically rigorous TF-IDF vectorizer implemented completely from scratch.

    Formulation:
    ------------
    1. Term Frequency (TF):
       tf(t, d) = count of term t in document d (or sublinear tf: 1 + ln(tf) if sublinear_tf=True).
    2. Inverse Document Frequency (IDF):
       If smooth_idf=True (default):
           idf(t) = ln((1 + N) / (1 + df(t))) + 1
       If smooth_idf=False:
           idf(t) = ln(N / df(t)) + 1
       where N is the total number of training documents and df(t) is document frequency.
    3. TF-IDF:
       tf_idf(t, d) = tf(t, d) * idf(t)
    4. L2 Normalization:
       v_norm = v / sqrt(sum(v_i^2))
    """

    def __init__(
        self,
        ngram_range: Tuple[int, int] = (1, 1),
        smooth_idf: bool = True,
        norm: Optional[str] = "l2",
        sublinear_tf: bool = False,
        max_features: Optional[int] = None
    ):
        self.ngram_range = ngram_range
        self.smooth_idf = smooth_idf
        self.norm = norm
        self.sublinear_tf = sublinear_tf
        self.max_features = max_features

        self.vocabulary: Dict[str, int] = {}
        self.feature_names_: List[str] = []
        self.idf_: np.ndarray = np.array([])
        self.n_samples_: int = 0

    def _extract_doc_features(self, tokens: List[str]) -> List[str]:
        min_n, max_n = self.ngram_range
        features: List[str] = []
        for n in range(min_n, max_n + 1):
            features.extend(extract_ngrams(tokens, n))
        return features

    def fit(self, documents: List[List[str]]) -> "TfidfVectorizerScratch":
        """
        Fits vocabulary and calculates IDF vector on a collection of tokenized documents.
        """
        self.n_samples_ = len(documents)
        if self.n_samples_ == 0:
            self.vocabulary = {}
            self.feature_names_ = []
            self.idf_ = np.array([])
            return self

        # 1. Document frequency (DF): count how many documents contain each term
        df_counts: Counter = Counter()
        term_freqs: Counter = Counter()
        for doc in documents:
            terms = self._extract_doc_features(doc)
            term_freqs.update(terms)
            unique_terms = set(terms)
            for t in unique_terms:
                df_counts[t] += 1

        # 2. Vocabulary selection
        sorted_terms = sorted(df_counts.keys())
        if self.max_features is not None:
            sorted_terms = sorted(sorted_terms, key=lambda t: (-term_freqs[t], t))[:self.max_features]
            sorted_terms = sorted(sorted_terms)

        self.vocabulary = {t: idx for idx, t in enumerate(sorted_terms)}
        self.feature_names_ = sorted_terms

        # 3. Compute IDF vector
        n_features = len(self.feature_names_)
        self.idf_ = np.zeros(n_features, dtype=np.float64)

        N = self.n_samples_
        for idx, term in enumerate(self.feature_names_):
            df = df_counts[term]
            if self.smooth_idf:
                # Scikit-learn smooth_idf: ln((1 + N) / (1 + df)) + 1
                idf_val = math.log((1.0 + N) / (1.0 + df)) + 1.0
            else:
                idf_val = math.log(float(N) / float(df)) + 1.0
            self.idf_[idx] = idf_val

        return self

    def transform(self, documents: List[List[str]]) -> np.ndarray:
        """
        Transforms tokenized documents into normalized TF-IDF feature matrix.
        Shape: (len(documents), len(vocabulary)).
        """
        if not self.vocabulary or len(documents) == 0:
            return np.empty((len(documents), len(self.vocabulary)), dtype=np.float64)

        n_docs = len(documents)
        n_features = len(self.vocabulary)
        matrix = np.zeros((n_docs, n_features), dtype=np.float64)

        # 1. Compute term frequencies for each document
        for doc_idx, doc in enumerate(documents):
            terms = self._extract_doc_features(doc)
            counts = Counter(terms)
            for term, count in counts.items():
                col_idx = self.vocabulary.get(term)
                if col_idx is not None:
                    if self.sublinear_tf:
                        tf = 1.0 + math.log(count) if count > 0 else 0.0
                    else:
                        tf = float(count)
                    matrix[doc_idx, col_idx] = tf

        # 2. Multiply by IDF weights
        matrix = matrix * self.idf_

        # 3. L2 Normalization
        if self.norm == "l2":
            # Compute Euclidean norm per row
            row_norms = np.sqrt(np.sum(matrix ** 2, axis=1, keepdims=True))
            # Safe divide: avoid division by zero for all-zero rows
            row_norms[row_norms == 0.0] = 1.0
            matrix = matrix / row_norms

        return matrix

    def fit_transform(self, documents: List[List[str]]) -> np.ndarray:
        return self.fit(documents).transform(documents)

    def get_feature_names(self) -> List[str]:
        return list(self.feature_names_)
