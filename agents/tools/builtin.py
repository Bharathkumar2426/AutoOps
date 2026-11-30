"""builtin.py - Standard Builtin Engineering Tools for AutoOps Agents.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.2)

Provides:
- pytest_failure_analyzer: Analyzes a supplied pytest failure summary or traceback.
- evidence_search: Searches supplied engineering evidence collections by keyword/tag.
- test_failure_summarizer: Summarizes test suite output into structured metrics and priority targets.
- project_metadata_inspector: Inspects safe, structured AutoOps configuration and baseline telemetry.
- create_default_engineering_tools: Factory populating a registry with the standard tools.
"""

from typing import Dict, Any, List, Optional
import re

from .base import AgentTool, ToolParameter
from .registry import AgentToolRegistry


# ==============================================================================
# 1. Tool Implementations
# ==============================================================================

def analyze_pytest_failure(failure_output: str) -> Dict[str, Any]:
    """
    Analyzes a supplied pytest failure traceback and extracts structured diagnostic details.
    """
    if not failure_output or not failure_output.strip():
        return {
            "status": "empty_input",
            "error": "No failure output provided for analysis."
        }

    lines = failure_output.strip().splitlines()
    failed_test = None
    failed_file = None
    exception_type = "UnknownError"
    failure_message = ""
    failing_line_num = None

    for line in lines:
        line_str = line.strip()
        # Match FAILED tests/test_foo.py::test_bar
        failed_match = re.search(r"FAILED\s+([^\s:]+)::([^\s]+)", line_str)
        if failed_match:
            failed_file = failed_match.group(1)
            failed_test = failed_match.group(2)

        # Match exception line, e.g. "AssertionError: expected 1 got 2" or "E   TypeError: ..."
        exc_match = re.search(r"(?:E\s+)?([A-Za-z0-9_]+Error|[A-Za-z0-9_]+Exception):\s*(.*)", line_str)
        if exc_match:
            exception_type = exc_match.group(1)
            failure_message = exc_match.group(2)

        # Match line number in traceback, e.g. "tests/test_foo.py:123: AssertionError"
        line_match = re.search(r":(\d+):\s*(?:in\s+[a-zA-Z0-9_]+|[A-Za-z0-9_]+Error)", line_str)
        if line_match:
            try:
                failing_line_num = int(line_match.group(1))
            except ValueError:
                pass

    if not failed_test and "::" in failure_output:
        parts = failure_output.split("::")
        failed_test = parts[-1].split()[0]

    return {
        "status": "diagnosed",
        "failed_file": failed_file or "unknown_test_file.py",
        "failed_test": failed_test or "unknown_test_case",
        "failing_line": failing_line_num,
        "exception_type": exception_type,
        "failure_message": failure_message or "Failure details extracted from traceback.",
        "suggested_action": f"Inspect {failed_file or 'test file'} at line {failing_line_num or 'traceback'} to resolve {exception_type}.",
    }


def search_evidence(query: str, max_results: int = 5) -> Dict[str, Any]:
    """
    Searches supplied engineering evidence corpus by keyword or concept.
    """
    # Deterministic reference engineering evidence items
    reference_evidence = [
        {
            "id": "pytest_baseline",
            "category": "testing",
            "title": "Full Regression Suite Baseline",
            "snippet": "All 462 tests across Phase 1-8.1 passing green in 9.31s with zero regressions.",
            "tags": ["pytest", "regression", "baseline", "passing"],
        },
        {
            "id": "gemini_model_config",
            "category": "llm",
            "title": "Gemini 2.5 Flash Model Integration",
            "snippet": "Gemini provider configured with gemini-2.5-flash and API version v1beta for structured outputs and developer instructions.",
            "tags": ["gemini", "llm", "model", "v1beta", "config"],
        },
        {
            "id": "rag_embeddings_spec",
            "category": "rag",
            "title": "Local MiniLM Semantic Embeddings",
            "snippet": "Semantic embedding provider with all-MiniLM-L6-v2 vector dimension 64 stored in AutoOps_rag_index.json.",
            "tags": ["rag", "embeddings", "minilm", "vector"],
        },
        {
            "id": "safety_boundary_spec",
            "category": "safety",
            "title": "Phase 8 Agent Safety Boundaries",
            "snippet": "Strictly prohibits arbitrary shell commands, Python exec/eval, and uncontrolled workspace file mutation.",
            "tags": ["safety", "policy", "security", "boundaries"],
        },
    ]

    query_tokens = set(re.findall(r"\w+", query.lower()))
    matches = []

    for item in reference_evidence:
        item_text = (item["title"] + " " + item["snippet"] + " " + " ".join(item["tags"])).lower()
        overlap = sum(1 for tok in query_tokens if tok in item_text)
        if overlap > 0 or not query_tokens:
            matches.append({
                "id": item["id"],
                "category": item["category"],
                "title": item["title"],
                "snippet": item["snippet"],
                "relevance_score": round(overlap / max(len(query_tokens), 1), 2),
            })

    matches.sort(key=lambda m: m["relevance_score"], reverse=True)
    selected = matches[:max_results]

    return {
        "query": query,
        "match_count": len(selected),
        "matches": selected,
    }


def summarize_test_failures(test_report: str) -> Dict[str, Any]:
    """
    Summarizes a test execution report into structured counts and categorized failure targets.
    """
    total_match = re.search(r"collected\s+(\d+)\s+items", test_report)
    passed_match = re.search(r"(\d+)\s+passed", test_report)
    failed_match = re.search(r"(\d+)\s+failed", test_report)

    total_count = int(total_match.group(1)) if total_match else 0
    passed_count = int(passed_match.group(1)) if passed_match else 0
    failed_count = int(failed_match.group(1)) if failed_match else 0

    # Extract all failure lines
    failures = re.findall(r"FAILED\s+([^\s\n]+)", test_report)

    categories = {}
    for f in failures:
        suite = f.split("::")[0] if "::" in f else f
        categories[suite] = categories.get(suite, 0) + 1

    return {
        "total_tests": total_count,
        "passed_tests": passed_count,
        "failed_tests": failed_count,
        "failure_count": len(failures),
        "failing_targets": failures,
        "failures_by_module": categories,
        "priority_target": failures[0] if failures else None,
    }


def inspect_project_metadata(category: str = "all") -> Dict[str, Any]:
    """
    Inspects structured AutoOps metadata, phase baselines, and active limits.
    """
    norm_cat = (category or "all").strip().lower()

    data = {
        "project_name": "AutoOps",
        "description": "Intelligent Software Engineering Assistant",
        "active_phase": "Phase 8.2: Agent Tools, Function Calling & Intelligent Planning",
        "verified_regression_baseline": 462,
        "python_runtime": "3.12.x",
        "supported_llm_providers": ["gemini", "mock", "openai", "anthropic", "ollama"],
        "default_models": {
            "gemini": "gemini-2.5-flash",
            "mock": "autoops-mock-planner-v1",
        },
        "safety_boundaries": [
            "No arbitrary shell execution",
            "No arbitrary python code evaluation",
            "No unapproved filesystem mutations",
            "Read-only bounded tool execution",
        ],
    }

    if norm_cat != "all" and norm_cat in data:
        return {norm_cat: data[norm_cat]}

    return data


# ==============================================================================
# 2. Tool Factory
# ==============================================================================

def create_default_engineering_tools() -> AgentToolRegistry:
    """
    Creates and populates an AgentToolRegistry with default safe AutoOps engineering tools.
    """
    registry = AgentToolRegistry()

    # 1. pytest_failure_analyzer
    registry.register(
        AgentTool(
            name="pytest_failure_analyzer",
            description="Analyzes a supplied pytest failure output or traceback to extract failing file, line, exception type, and diagnostic suggestion.",
            func=analyze_pytest_failure,
            parameters={
                "failure_output": ToolParameter(
                    name="failure_output",
                    type="string",
                    description="Pytest failure console output or traceback string.",
                    required=True,
                )
            },
            category="testing",
        )
    )

    # 2. evidence_search
    registry.register(
        AgentTool(
            name="evidence_search",
            description="Searches supplied engineering evidence corpus by keyword or concept to locate relevant baseline artifacts.",
            func=search_evidence,
            parameters={
                "query": ToolParameter(
                    name="query",
                    type="string",
                    description="Search query string or keywords.",
                    required=True,
                ),
                "max_results": ToolParameter(
                    name="max_results",
                    type="integer",
                    description="Maximum number of evidence matches to return.",
                    required=False,
                    default=5,
                ),
            },
            category="evidence",
        )
    )

    # 3. test_failure_summarizer
    registry.register(
        AgentTool(
            name="test_failure_summarizer",
            description="Summarizes multi-test failure reports into passing/failing counts and prioritized targets.",
            func=summarize_test_failures,
            parameters={
                "test_report": ToolParameter(
                    name="test_report",
                    type="string",
                    description="Pytest execution log or console summary.",
                    required=True,
                )
            },
            category="testing",
        )
    )

    # 4. project_metadata_inspector
    registry.register(
        AgentTool(
            name="project_metadata_inspector",
            description="Inspects structured AutoOps project metadata, verified baselines, and safety constraints.",
            func=inspect_project_metadata,
            parameters={
                "category": ToolParameter(
                    name="category",
                    type="string",
                    description="Metadata category to inspect (e.g. 'all', 'default_models', 'safety_boundaries').",
                    required=False,
                    default="all",
                    enum_values=["all", "supported_llm_providers", "default_models", "safety_boundaries"],
                )
            },
            category="metadata",
        )
    )

    return registry
