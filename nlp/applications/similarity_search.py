"""similarity_search.py - Similarity-Based Historical Error Retrieval.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.8)

Provides semantic and lexical similarity search over historical operational errors:
1. Pure-Python TF-IDF cosine similarity using TfidfVectorizerScratch (Subphase 5.2).
2. Subword and token overlap ranking.
3. Configurable top-k retrieval and empirical similarity thresholds.
4. Transparent distinction: High text similarity indicates similar phrasing or entities,
   not necessarily identical root causes.
"""

from typing import List, Dict, Any, Optional, Union
from pathlib import Path
import csv
import numpy as np

from nlp.tokenization.tokenizers import WordTokenizer
from nlp.tokenization.text_representations import TfidfVectorizerScratch


class ErrorSimilaritySearch:
    """
    Retrieves the most semantically and lexically similar historical error logs.
    """

    def __init__(
        self,
        historical_logs: Optional[List[Dict[str, Any]]] = None,
        max_features: int = 1000
    ):
        self.tokenizer = WordTokenizer(lowercase=True)
        self.vectorizer = TfidfVectorizerScratch(
            ngram_range=(1, 2),
            max_features=max_features,
            sublinear_tf=True
        )

        self.historical_records: List[Dict[str, Any]] = []
        self.tfidf_matrix: Optional[np.ndarray] = None

        if historical_logs is not None and len(historical_logs) > 0:
            self.index_records(historical_logs)

    @classmethod
    def from_csv(cls, csv_path: Union[str, Path]) -> "ErrorSimilaritySearch":
        """Instantiates and indexes logs directly from a CSV file."""
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"Historical logs CSV file not found: {path}")

        records = []
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                records.append({
                    "log_id": row.get("log_id", f"LOG-{len(records)+1}"),
                    "raw_message": row.get("raw_message", ""),
                    "category": row.get("category", "Unknown"),
                    "severity": row.get("severity", "INFO"),
                })

        return cls(historical_logs=records)

    def index_records(self, records: List[Dict[str, Any]]):
        """
        Indexes a list of historical log dictionaries.
        """
        if not records:
            self.historical_records = []
            self.tfidf_matrix = None
            return

        self.historical_records = list(records)
        tokenized_docs = [
            self.tokenizer.tokenize(rec.get("raw_message", ""))
            for rec in self.historical_records
        ]
        self.tfidf_matrix = self.vectorizer.fit_transform(tokenized_docs)

    def find_similar(
        self,
        query: str,
        top_k: int = 3,
        min_similarity: float = 0.0,
        category_filter: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Finds top-k most similar historical error logs.

        Parameters:
        -----------
        query: str
            Input error message string.
        top_k: int
            Maximum number of matches to return.
        min_similarity: float
            Minimum cosine similarity threshold (in [0.0, 1.0]).
        category_filter: Optional[str]
            Optional category filter constraint (e.g. "Database").

        Returns:
        --------
        List[Dict[str, Any]]: Ranked list of similar historical logs.
        """
        if not query or not query.strip() or not self.historical_records or self.tfidf_matrix is None:
            return []

        if top_k <= 0:
            return []

        # Vectorize query
        q_tokens = [self.tokenizer.tokenize(query)]
        q_vec = self.vectorizer.transform(q_tokens)  # (1, num_features)

        # L2-normalized TF-IDF dot product equals cosine similarity
        similarities = np.dot(self.tfidf_matrix, q_vec.T).squeeze(-1)  # (N,)

        # Sort indices in descending order
        sorted_indices = np.argsort(-similarities)

        results = []
        rank = 1

        for idx in sorted_indices:
            score = float(similarities[idx])
            if score < min_similarity:
                break

            record = self.historical_records[idx]
            if category_filter and record.get("category", "").lower() != category_filter.lower():
                continue

            results.append({
                "match_rank": rank,
                "similarity_score": round(score, 4),
                "log_id": record.get("log_id", f"LOG-{idx+1}"),
                "message": record.get("raw_message", ""),
                "category": record.get("category", "Unknown"),
                "severity": record.get("severity", "INFO"),
                "notice": "High semantic similarity reflects textual overlap; verify root cause independently."
            })
            rank += 1

            if len(results) >= top_k:
                break

        return results
