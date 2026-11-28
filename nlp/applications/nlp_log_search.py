"""nlp_log_search.py - NLP-Powered Relevance-Ranked Log Search Engine.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.8)

Provides an in-memory, relevance-ranked search engine for software logs:
1. TF-IDF relevance ranking using TfidfVectorizerScratch.
2. Keyword matching and token overlap scoring.
3. Metadata filtering by category and severity.
4. Safe handling of empty queries and empty collections.
"""

from typing import List, Dict, Any, Optional, Union
from pathlib import Path
import csv
import numpy as np

from nlp.tokenization.tokenizers import WordTokenizer
from nlp.tokenization.text_representations import TfidfVectorizerScratch


class NLPLogSearchEngine:
    """
    Search engine for operational logs supporting TF-IDF ranking and metadata filtering.
    """

    def __init__(
        self,
        logs: Optional[List[Dict[str, Any]]] = None,
        max_features: int = 2000
    ):
        self.tokenizer = WordTokenizer(lowercase=True)
        self.vectorizer = TfidfVectorizerScratch(
            ngram_range=(1, 2),
            max_features=max_features,
            sublinear_tf=True
        )

        self.records: List[Dict[str, Any]] = []
        self.tfidf_matrix: Optional[np.ndarray] = None

        if logs:
            self.index_logs(logs)

    @classmethod
    def from_csv(cls, csv_path: Union[str, Path]) -> "NLPLogSearchEngine":
        """Builds search index from a CSV file."""
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {path}")

        records = []
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                records.append({
                    "log_id": row.get("log_id", f"LOG-{len(records)+1}"),
                    "raw_message": row.get("raw_message", ""),
                    "category": row.get("category", "Unknown"),
                    "severity": row.get("severity", "INFO")
                })

        return cls(logs=records)

    def index_logs(self, logs: List[Dict[str, Any]]):
        """Indexes an iterable of log dictionaries."""
        self.records = list(logs)
        tokenized_docs = [
            self.tokenizer.tokenize(rec.get("raw_message", ""))
            for rec in self.records
        ]
        self.tfidf_matrix = self.vectorizer.fit_transform(tokenized_docs)

    def search(
        self,
        query: str,
        category: Optional[str] = None,
        severity: Optional[str] = None,
        limit: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Searches indexed logs using TF-IDF relevance and metadata filters.

        Parameters:
        -----------
        query: str
            Search query string.
        category: Optional[str]
            Optional category filter (e.g. "Security").
        severity: Optional[str]
            Optional severity filter (e.g. "CRITICAL").
        limit: int
            Maximum number of search results to return.

        Returns:
        --------
        List[Dict[str, Any]]: Ranked list of matching log entries with scores.
        """
        if not self.records or limit <= 0:
            return []

        # Filter candidate indices by metadata
        candidate_indices = []
        for i, rec in enumerate(self.records):
            if category and rec.get("category", "").lower() != category.lower():
                continue
            if severity and rec.get("severity", "").upper() != severity.upper():
                continue
            candidate_indices.append(i)

        if not candidate_indices:
            return []

        # If query is empty, return metadata filtered candidates up to limit
        if not query or not query.strip() or self.tfidf_matrix is None:
            results = []
            for idx in candidate_indices[:limit]:
                rec = self.records[idx]
                results.append({
                    "log_id": rec.get("log_id"),
                    "message": rec.get("raw_message"),
                    "category": rec.get("category"),
                    "severity": rec.get("severity"),
                    "relevance_score": 1.0,
                    "search_rank": len(results) + 1
                })
            return results

        # Vectorize query
        q_tokens = [self.tokenizer.tokenize(query)]
        q_vec = self.vectorizer.transform(q_tokens)  # (1, num_features)

        # Compute cosine similarities for candidates
        scores = np.dot(self.tfidf_matrix[candidate_indices], q_vec.T).squeeze(-1)

        # Rank candidates by descending score
        ranked_local_indices = np.argsort(-scores)

        results = []
        rank = 1

        for local_idx in ranked_local_indices:
            score = float(scores[local_idx])
            # Only return results with non-zero relevance score
            if score <= 0.0:
                continue

            orig_idx = candidate_indices[local_idx]
            rec = self.records[orig_idx]
            results.append({
                "log_id": rec.get("log_id"),
                "message": rec.get("raw_message"),
                "category": rec.get("category"),
                "severity": rec.get("severity"),
                "relevance_score": round(score, 4),
                "search_rank": rank
            })
            rank += 1

            if len(results) >= limit:
                break

        return results
