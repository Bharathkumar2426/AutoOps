"""demo_applications.py - End-to-End Practical NLP Demonstration for AutoOps.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.8)

Demonstrates the integrated AutoOps NLP pipeline across 6 representative incident scenarios:
1. Database: Connection pool exhaustion and deadlock.
2. Authentication / Security: Invalid token signature and sandbox violation.
3. Application: Unhandled NullPointerException and timeout.
4. Resource: Out of Memory and CPU core saturation.
5. Network: Upstream gateway connection refused.
6. Informational: Routine health check passed.

Outputs full analysis report to nlp/outputs/autoops_nlp_analysis_report.json.
"""

from typing import Dict, Any, List, Optional
from pathlib import Path
import json
import sys

# Ensure repository root in sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nlp.applications.nlp_pipeline import AutoOpsNLPPipeline
from nlp.applications.report_generator import NLPReportGenerator


REPRESENTATIVE_LOGS = [
    {
        "message": "Database connection pool exhausted: 20 of 20 connections in use at 10.0.1.25:5432 after 4120ms",
        "severity": "CRITICAL",
        "occurrences": 12
    },
    {
        "message": "Security sandbox violation: worker attempted prohibited system call execve from IP 192.168.1.100",
        "severity": "CRITICAL",
        "occurrences": 1
    },
    {
        "message": "HTTP 504 Gateway Timeout: upstream server 10.0.3.15:8080 failed to respond within 15000ms",
        "severity": "ERROR",
        "occurrences": 4
    },
    {
        "message": "Out of memory: Kill process 8912 (java) score 850 or sacrifice child in /var/log/syslog at line 410",
        "severity": "CRITICAL",
        "occurrences": 1
    },
    {
        "message": "Unhandled NullPointerException at com.autoops.service.PaymentProcessor.process(PaymentProcessor.java:142)",
        "severity": "ERROR",
        "occurrences": 3
    },
    {
        "message": "Routine health check passed successfully for service auth-service on port 8080",
        "severity": "INFO",
        "occurrences": 1
    }
]


def run_autoops_nlp_demonstration(
    dataset_path: Optional[Path] = None,
    output_path: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Executes the practical NLP application demonstration.
    """
    if dataset_path is None:
        dataset_path = Path(__file__).resolve().parent.parent / "datasets" / "log_nlp_dataset.csv"
    if output_path is None:
        output_path = Path(__file__).resolve().parent.parent / "outputs" / "autoops_nlp_analysis_report.json"

    # Initialize unified pipeline with historical knowledge base
    pipeline = AutoOpsNLPPipeline(historical_dataset_path=dataset_path)

    # 1. Process batch of representative incidents
    analysis_results = pipeline.process_batch(REPRESENTATIVE_LOGS, find_similar=True)

    # 2. Demonstrate NLP-powered search capability
    search_queries = ["database pool exhausted", "gateway timeout 504", "prohibited syscall"]
    search_demonstrations = {}
    for q in search_queries:
        search_demonstrations[q] = pipeline.search_logs(query=q, limit=2)

    # 3. Construct structured executive and diagnostic report
    report = NLPReportGenerator.build_report(
        analysis_results=analysis_results,
        title="AutoOps AI - End-to-End NLP Log Analysis Report",
        model_info={
            "pipeline": "AutoOpsNLPPipeline (Subphase 5.8)",
            "classification_adapter": "AdaptiveLogClassifier",
            "similarity_engine": "TF-IDF Cosine Vectorizer",
            "historical_corpus_size": len(pipeline.historical_records)
        }
    )
    report["search_demonstrations"] = search_demonstrations

    # 4. Save JSON artifact safely
    NLPReportGenerator.save_json(report, output_path=output_path, overwrite=True)

    return report


if __name__ == "__main__":
    rep = run_autoops_nlp_demonstration()
    print("AutoOps NLP Demonstration Completed Successfully:")
    print(f"  Total Logs Analyzed: {rep['metadata']['total_logs_analyzed']}")
    print(f"  Priority Breakdown: {rep['executive_summary']['priority_breakdown']}")
    print(f"  Category Breakdown: {rep['executive_summary']['category_breakdown']}")
    print(f"  Highest Priority: {rep['executive_summary']['highest_priority_detected']}")
    print(f"  Report written to: nlp/outputs/autoops_nlp_analysis_report.json")
