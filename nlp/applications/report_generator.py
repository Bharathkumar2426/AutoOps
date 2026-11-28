"""report_generator.py - Structured Operational NLP Report Generation.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.8)

Generates structured, validated JSON incident analysis reports:
1. Aggregates pipeline outputs into structured sections:
   - Summary statistics (Priority distribution, Category breakdown).
   - Detailed incident findings with observed evidence and possible interpretation.
   - Actionable investigation checklists.
2. Validates JSON formatting and ensures safe file serialization.
3. Explicit educational and heuristic limitation disclaimers.
"""

from typing import Dict, Any, List, Union, Optional
from pathlib import Path
from datetime import datetime, timezone
import json


class NLPReportGenerator:
    """
    Constructs and serializes structured operational log analysis reports.
    """

    @staticmethod
    def build_report(
        analysis_results: List[Dict[str, Any]],
        title: str = "AutoOps AI - Operational NLP Analysis Report",
        model_info: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Builds a structured report dictionary from pipeline analysis outputs.
        """
        now_iso = datetime.now(timezone.utc).isoformat()

        # Priority and category aggregation
        priority_counts: Dict[str, int] = {}
        category_counts: Dict[str, int] = {}
        all_investigations: List[str] = []

        for item in analysis_results:
            prio = item.get("prioritization", {}).get("priority", "UNKNOWN")
            priority_counts[prio] = priority_counts.get(prio, 0) + 1

            cat = item.get("classification", {}).get("category", "UNKNOWN")
            category_counts[cat] = category_counts.get(cat, 0) + 1

            steps = item.get("error_analysis", {}).get("suggested_investigation_steps", [])
            for s in steps:
                if s not in all_investigations:
                    all_investigations.append(s)

        report = {
            "metadata": {
                "report_title": title,
                "timestamp_utc": now_iso,
                "autoops_version": "AutoOps AI Phase 5.8",
                "total_logs_analyzed": len(analysis_results),
                "model_configuration": model_info or {"classifier": "adaptive_pipeline"}
            },
            "executive_summary": {
                "priority_breakdown": priority_counts,
                "category_breakdown": category_counts,
                "highest_priority_detected": min(
                    priority_counts.keys(),
                    default="P4_LOW",
                    key=lambda p: {"P1_CRITICAL": 1, "P2_HIGH": 2, "P3_MEDIUM": 3, "P4_LOW": 4}.get(p, 5)
                ) if priority_counts else "P4_LOW"
            },
            "actionable_investigation_items": all_investigations,
            "detailed_incident_analyses": analysis_results,
            "limitations_and_disclaimer": (
                "This report was generated using educational heuristic, statistical, "
                "and deep learning components trained on synthetic log data. "
                "Priorities and error analyses represent triage recommendations based on "
                "observed textual evidence and do NOT constitute certified business impact "
                "ratings or verified root-cause determinations."
            )
        }

        return report

    @staticmethod
    def save_json(
        report_data: Dict[str, Any],
        output_path: Union[str, Path],
        overwrite: bool = True
    ) -> Path:
        """
        Safely serializes report dictionary to disk as formatted JSON.
        """
        path = Path(output_path)
        if path.exists() and not overwrite:
            raise FileExistsError(f"Target file already exists and overwrite=False: {path}")

        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w", encoding="utf-8") as f:
            json.dump(report_data, f, indent=2)

        return path.resolve()
