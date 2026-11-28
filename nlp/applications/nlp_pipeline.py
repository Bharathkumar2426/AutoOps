"""nlp_pipeline.py - Unified AutoOps AI NLP Pipeline.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.8)

Provides an integrated, end-to-end operational log analysis pipeline:
    Input Log Message
        -> Preprocessing & Normalization (Subphase 5.1)
        -> Classification (Subphase 5.5 / 5.7 / heuristic)
        -> Diagnostic Error & Evidence Analysis (Subphase 5.8)
        -> Similarity-Based Historical Error Retrieval (Subphase 5.8)
        -> Operational Prioritization & Triage (Subphase 5.8)
        -> Structured Diagnostic Output

Requirements:
- Supports single log, batch processing, and query search.
- Components are modular, interchangeable, and independently accessible.
- Offline, deterministic, CPU-friendly execution.
"""

from typing import Dict, Any, List, Optional, Union
from pathlib import Path
import csv

from nlp.preprocessing.log_preprocessor import LogPreprocessor
from .log_classifier import AdaptiveLogClassifier
from .error_analyzer import ErrorAnalyzer
from .similarity_search import ErrorSimilaritySearch
from .nlp_log_search import NLPLogSearchEngine
from .error_prioritizer import ErrorPrioritizer


class AutoOpsNLPPipeline:
    """
    Unified operational NLP intelligence pipeline for system logs.
    """

    def __init__(
        self,
        historical_dataset_path: Optional[Union[str, Path]] = None,
        classifier_type: str = "heuristic",
        pretrained_model_path: Optional[str] = None
    ):
        # 1. Initialize subcomponents
        self.preprocessor = LogPreprocessor(mask_entities=True, remove_stop_words=False)
        self.classifier = AdaptiveLogClassifier(
            model_type=classifier_type,
            pretrained_path=pretrained_model_path
        )
        self.analyzer = ErrorAnalyzer()
        self.prioritizer = ErrorPrioritizer()

        # 2. Historical corpus indexing
        self.historical_records: List[Dict[str, Any]] = []

        if historical_dataset_path is not None:
            path = Path(historical_dataset_path)
            if path.exists():
                with open(path, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        self.historical_records.append({
                            "log_id": row.get("log_id", f"LOG-{len(self.historical_records)+1}"),
                            "raw_message": row.get("raw_message", ""),
                            "category": row.get("category", "Unknown"),
                            "severity": row.get("severity", "INFO"),
                        })

        self.similarity_search = ErrorSimilaritySearch(historical_logs=self.historical_records)
        self.search_engine = NLPLogSearchEngine(logs=self.historical_records)

    def process_log(
        self,
        message: str,
        severity: Optional[str] = None,
        occurrences: int = 1,
        find_similar: bool = True,
        top_k_similar: int = 3
    ) -> Dict[str, Any]:
        """
        Executes complete end-to-end analysis on a single log message.

        Parameters:
        -----------
        message: str
            Raw operational log string.
        severity: Optional[str]
            Optional log severity (e.g. "CRITICAL", "ERROR").
        occurrences: int
            Recurrence frequency of the event.
        find_similar: bool
            Whether to retrieve similar historical errors.
        top_k_similar: int
            Number of similar historical matches to return.

        Returns:
        --------
        Dict[str, Any]: Complete structured analysis result.
        """
        # Step 1: Preprocess log message
        proc = self.preprocessor.preprocess(message)

        # Step 2: Classify category
        cls_result = self.classifier.predict(message)
        category = cls_result["category"]

        # Step 3: Diagnostic error analysis and evidence extraction
        analysis_result = self.analyzer.analyze(message, category_hint=category)

        # Step 4: Similar historical errors retrieval
        similar_errors = []
        if find_similar and self.similarity_search.historical_records:
            similar_errors = self.similarity_search.find_similar(
                query=message,
                top_k=top_k_similar
            )

        # Step 5: Triage prioritization
        prio_result = self.prioritizer.prioritize(
            message=message,
            severity=severity,
            occurrences=occurrences,
            category=category
        )

        return {
            "original_message": message,
            "preprocessed_message": proc.masked_message,
            "tokens": proc.tokens,
            "classification": cls_result,
            "error_analysis": analysis_result.to_dict(),
            "prioritization": prio_result.to_dict(),
            "similar_historical_errors": similar_errors,
            "operational_metadata": {
                "inferred_severity": severity or "UNKNOWN",
                "occurrences": occurrences,
            }
        }

    def process_batch(
        self,
        logs: List[Union[str, Dict[str, Any]]],
        find_similar: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Processes a batch of logs. Each entry can be a string or a dict with
        'message', 'severity', 'occurrences'.
        """
        results = []
        for item in logs:
            if isinstance(item, str):
                msg = item
                sev = None
                occ = 1
            else:
                msg = item.get("message") or item.get("raw_message", "")
                sev = item.get("severity")
                occ = int(item.get("occurrences", 1))

            results.append(self.process_log(
                message=msg,
                severity=sev,
                occurrences=occ,
                find_similar=find_similar
            ))

        return results

    def search_logs(
        self,
        query: str,
        category: Optional[str] = None,
        severity: Optional[str] = None,
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        """Searches indexed historical logs using TF-IDF ranking."""
        return self.search_engine.search(
            query=query,
            category=category,
            severity=severity,
            limit=limit
        )
