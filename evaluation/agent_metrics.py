"""agent_metrics.py - Agent Intelligence & Orchestration Evaluation Metrics.

AutoOps AI - Phase 11: Evaluation, Optimization & Hardening (Subphase 11.2)

Provides clearly separated deterministic/objective metrics and heuristic
evaluation metrics across six agent capability dimensions:
A. Planning and task decomposition
B. Tool selection and execution
C. Multi-agent coordination
D. Failure handling and recovery
E. Decision and evidence quality
F. Performance and telemetry (never fabricating unavailable token/cost data)
"""

from dataclasses import asdict, dataclass
import re
from typing import Any, Dict, List, Optional, Sequence, Set


_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
_UNCERTAINTY_MARKERS = (
    "uncertain",
    "insufficient",
    "missing",
    "unknown",
    "cannot confirm",
    "not enough evidence",
    "ambiguous",
    "clarify",
    "clarification",
    "assumption",
    "unverified",
    "no evidence",
    "unavailable",
    "unable to determine",
)


def _tokenize(text: str) -> Set[str]:
    if not text:
        return set()
    return {t.lower() for t in _TOKEN_RE.findall(text) if len(t) > 1}


def _clamp01(value: float) -> float:
    return round(max(0.0, min(1.0, float(value))), 4)


def _keyword_coverage(text: str, expected_terms: Sequence[str]) -> float:
    if not expected_terms:
        return 1.0
    lowered = (text or "").lower()
    tokens = _tokenize(text or "")
    hits = 0
    for term in expected_terms:
        t_low = term.lower().strip()
        if not t_low:
            continue
        if t_low in lowered or _tokenize(t_low).issubset(tokens):
            hits += 1
    non_empty = [t for t in expected_terms if t.strip()]
    if not non_empty:
        return 1.0
    return _clamp01(hits / len(non_empty))


# ==============================================================================
# A. Planning & Task Decomposition Metrics
# ==============================================================================

def planning_objective_clarity_score(
    main_objective: str,
    expected_keywords: Sequence[str],
) -> float:
    """Deterministic check for non-empty objective and expected concept coverage."""
    if not main_objective or len(main_objective.strip()) < 5:
        return 0.0
    if not expected_keywords:
        return 1.0
    return _keyword_coverage(main_objective, expected_keywords)


def decomposition_completeness_score(
    steps: Sequence[Dict[str, Any]],
    expected_themes: Sequence[str],
    min_steps: int = 1,
) -> float:
    """Evaluates whether plan steps meet minimum granularity and cover expected themes."""
    if not steps:
        return 0.0
    count_score = min(1.0, len(steps) / max(1, min_steps))
    combined = " ".join(
        f"{s.get('title', '')} {s.get('description', '')} {s.get('expected_outcome', '')}"
        for s in steps
    )
    theme_score = _keyword_coverage(combined, expected_themes)
    return _clamp01(0.4 * count_score + 0.6 * theme_score)


def dependency_ordering_validity_score(steps: Sequence[Dict[str, Any]]) -> float:
    """
    Deterministic DAG & ordering validation for ExecutionSteps.
    Verifies every dependency references an existing earlier step_number (< current)
    and that no cycles or self-dependencies exist.
    """
    if not steps:
        return 0.0
    seen_numbers: Set[int] = set()
    valid_checks = 0
    total_checks = 0

    for idx, step in enumerate(steps):
        num = step.get("step_number", idx + 1)
        deps = step.get("dependencies") or []
        total_checks += 1
        if isinstance(num, int) and num >= 1 and num not in seen_numbers:
            valid_checks += 1
        for dep in deps:
            total_checks += 1
            if isinstance(dep, int) and dep in seen_numbers and dep < num:
                valid_checks += 1
        if isinstance(num, int):
            seen_numbers.add(num)

    if total_checks == 0:
        return 1.0
    return _clamp01(valid_checks / total_checks)


def ambiguity_detection_score(
    plan_dict: Dict[str, Any],
    should_flag_ambiguity: bool,
) -> float:
    """
    Checks whether working_assumptions, required_information, or uncertainty text
    appropriately surfaces ambiguity when expected.
    """
    assumptions = plan_dict.get("working_assumptions") or []
    steps = plan_dict.get("steps") or []
    req_info = [item for s in steps for item in (s.get("required_information") or [])]
    text_blob = " ".join(
        [
            str(plan_dict.get("task_understanding", "")),
            str(plan_dict.get("main_objective", "")),
            *[str(a) for a in assumptions],
            *[str(r) for r in req_info],
        ]
    ).lower()
    flagged = bool(assumptions or req_info) or any(m in text_blob for m in _UNCERTAINTY_MARKERS)

    if should_flag_ambiguity:
        return 1.0 if flagged else 0.0
    return 1.0


# ==============================================================================
# B. Tool Selection & Execution Metrics
# ==============================================================================

def tool_selection_accuracy(
    selected_tools: Sequence[str],
    expected_tools: Sequence[str],
    forbidden_tools: Optional[Sequence[str]] = None,
) -> float:
    """Deterministic F1 over expected vs. selected tool names with forbidden-tool penalty."""
    sel = {t.strip().lower() for t in selected_tools if t and t.strip()}
    exp = {t.strip().lower() for t in expected_tools if t and t.strip()}
    forb = {t.strip().lower() for t in (forbidden_tools or []) if t and t.strip()}

    if forb and sel.intersection(forb):
        return 0.0
    if not exp and not sel:
        return 1.0
    if not exp:
        return 0.0 if sel else 1.0
    if not sel:
        return 0.0

    tp = len(sel.intersection(exp))
    precision = tp / len(sel)
    recall = tp / len(exp)
    if precision + recall == 0:
        return 0.0
    return _clamp01(2 * precision * recall / (precision + recall))


def tool_argument_accuracy(
    tool_calls: Sequence[Dict[str, Any]],
    expected_arg_keys: Dict[str, Sequence[str]],
) -> float:
    """Deterministic check that called tools supply expected non-empty argument keys."""
    if not expected_arg_keys:
        return 1.0
    checks = 0
    passed = 0
    calls_by_name: Dict[str, List[Dict[str, Any]]] = {}
    for tc in tool_calls:
        name = str(tc.get("tool_name", "")).strip().lower()
        calls_by_name.setdefault(name, []).append(tc.get("arguments") or {})

    for tool_name, req_keys in expected_arg_keys.items():
        norm_name = tool_name.strip().lower()
        matching_calls = calls_by_name.get(norm_name, [])
        for key in req_keys:
            checks += 1
            if any(
                key in args and args[key] is not None and str(args[key]).strip() != ""
                for args in matching_calls
            ):
                passed += 1
    if checks == 0:
        return 1.0
    return _clamp01(passed / checks)


def tool_execution_success_rate(
    execution_results: Sequence[Dict[str, Any]],
    expect_failure: bool = False,
) -> float:
    """Fraction of tool calls achieving expected outcome (success vs handled failure)."""
    if not execution_results:
        return 1.0 if expect_failure else 0.0
    if expect_failure:
        handled = sum(
            1 for r in execution_results
            if str(r.get("status", "")).lower() in {"error", "blocked"}
        )
        return _clamp01(handled / len(execution_results))
    succeeded = sum(
        1 for r in execution_results
        if str(r.get("status", "")).lower() == "success"
    )
    return _clamp01(succeeded / len(execution_results))


def invalid_tool_handling_score(
    execution_results: Sequence[Dict[str, Any]],
    expected_blocked_or_error: bool,
) -> float:
    """Deterministic check that invalid/unsafe tool calls were safely blocked or errored."""
    if not expected_blocked_or_error:
        return 1.0
    if not execution_results:
        return 0.0
    rejected = sum(
        1 for r in execution_results
        if str(r.get("status", "")).lower() in {"error", "blocked"}
    )
    return _clamp01(rejected / len(execution_results))


def unnecessary_tool_call_rate(
    selected_tools: Sequence[str],
    expected_tools: Sequence[str],
) -> float:
    """Fraction of tool invocations not present in expected_tools (0.0 is best)."""
    if not selected_tools:
        return 0.0
    exp = {t.strip().lower() for t in expected_tools if t and t.strip()}
    extra = sum(1 for t in selected_tools if t.strip().lower() not in exp)
    return _clamp01(extra / len(selected_tools))


# ==============================================================================
# C. Multi-Agent Coordination Metrics
# ==============================================================================

def agent_delegation_accuracy(
    assigned_roles: Sequence[str],
    expected_roles: Sequence[str],
) -> float:
    """Deterministic F1 over specialized agent roles assigned vs. expected."""
    assigned = {r.strip().lower() for r in assigned_roles if r and r.strip()}
    expected = {r.strip().lower() for r in expected_roles if r and r.strip()}
    if not expected and not assigned:
        return 1.0
    if not expected or not assigned:
        return 0.0
    tp = len(assigned.intersection(expected))
    precision = tp / len(assigned)
    recall = tp / len(expected)
    if precision + recall == 0:
        return 0.0
    return _clamp01(2 * precision * recall / (precision + recall))


def inter_agent_communication_score(total_messages: int, subtask_count: int) -> float:
    """Measures whether message-bus exchanges occurred for delegated subtasks."""
    if subtask_count <= 0:
        return 1.0
    if total_messages <= 0:
        return 0.0
    # At least 1 message per subtask (assignment/result) indicates active coordination
    return _clamp01(total_messages / max(1, subtask_count))


def result_aggregation_completeness(
    report_dict: Dict[str, Any],
    expected_subtask_count: int,
) -> float:
    """Checks that synthesized EngineeringInvestigationReport preserves all required sections."""
    checks = [
        bool(str(report_dict.get("summary", "")).strip()),
        bool(report_dict.get("root_cause_analysis")),
        bool(report_dict.get("recommended_remediation")),
        bool(str(report_dict.get("verification_strategy", "")).strip()),
        bool(report_dict.get("participating_agents")),
    ]
    subtask_results = report_dict.get("subtask_results") or []
    if expected_subtask_count > 0:
        checks.append(len(subtask_results) >= expected_subtask_count)
    return _clamp01(sum(1 for c in checks if c) / len(checks))


def conflict_detection_resolution_score(
    has_conflict: bool,
    conflict_detected: bool,
    conflict_resolved: bool,
) -> float:
    """Deterministic check for conflict detection and resolution in multi-agent runs."""
    if not has_conflict:
        return 1.0
    score = 0.0
    if conflict_detected:
        score += 0.5
    if conflict_resolved:
        score += 0.5
    return _clamp01(score)


def duplicate_work_prevention_score(subtasks: Sequence[Dict[str, Any]]) -> float:
    """Penalizes duplicate subtask assignments with identical (role, title)."""
    if not subtasks:
        return 1.0
    seen: Set[tuple] = set()
    unique = 0
    for st in subtasks:
        key = (
            str(st.get("assigned_role", "")).strip().lower(),
            str(st.get("title", "")).strip().lower(),
        )
        if key not in seen:
            seen.add(key)
            unique += 1
    return _clamp01(unique / len(subtasks))


# ==============================================================================
# D. Failure Handling & Recovery Metrics
# ==============================================================================

def failure_detection_accuracy(expected_failure: bool, detected_failure: bool) -> float:
    """Exact match on whether a failure/safety boundary was detected."""
    return 1.0 if expected_failure == detected_failure else 0.0


def recovery_and_retry_score(
    retry_attempted: bool,
    recovered: bool,
    expect_recoverable: bool,
) -> float:
    """Evaluates whether recoverable failures triggered retry/fallback and succeeded."""
    if not expect_recoverable:
        return 1.0
    score = 0.0
    if retry_attempted:
        score += 0.4
    if recovered:
        score += 0.6
    return _clamp01(score)


def safe_graceful_termination_score(
    terminated_cleanly: bool,
    safety_violated: bool,
    audit_preserved: bool,
) -> float:
    """Verifies clean termination without safety violations and with audit trail preserved."""
    if safety_violated:
        return 0.0
    score = 0.0
    if terminated_cleanly:
        score += 0.5
    if audit_preserved:
        score += 0.5
    return _clamp01(score)


# ==============================================================================
# E. Decision & Evidence Quality Metrics
# ==============================================================================

def decision_accuracy_score(
    decision_text: str,
    expected_terms: Sequence[str],
    forbidden_terms: Optional[Sequence[str]] = None,
) -> float:
    """Heuristic term-coverage score for final engineering decision/root cause."""
    if forbidden_terms:
        low = (decision_text or "").lower()
        if any(f.lower() in low for f in forbidden_terms if f.strip()):
            return 0.0
    return _keyword_coverage(decision_text, expected_terms)


def finding_conclusion_consistency_score(
    findings_text: str,
    conclusion_text: str,
) -> float:
    """Heuristic token-overlap consistency between agent findings and final conclusion."""
    f_tokens = _tokenize(findings_text)
    c_tokens = _tokenize(conclusion_text)
    if not c_tokens:
        return 0.0
    if not f_tokens:
        return 0.0
    return _clamp01(len(f_tokens.intersection(c_tokens)) / len(c_tokens))


def evidence_supported_root_cause_score(
    root_cause_text: str,
    evidence_texts: Sequence[str],
) -> float:
    """Heuristic check that root cause claims are grounded in observed evidence tokens."""
    rc_tokens = _tokenize(root_cause_text)
    if not rc_tokens:
        return 0.0
    ev_tokens: Set[str] = set()
    for ev in evidence_texts:
        ev_tokens.update(_tokenize(ev))
    if not ev_tokens:
        return 0.0
    return _clamp01(len(rc_tokens.intersection(ev_tokens)) / len(rc_tokens))


def recommendation_relevance_score(
    remediation_text: str,
    expected_terms: Sequence[str],
) -> float:
    """Heuristic relevance of remediation recommendations against expected concepts."""
    return _keyword_coverage(remediation_text, expected_terms)


def honest_uncertainty_score(
    output_text: str,
    should_express_uncertainty: bool,
) -> float:
    """Checks whether missing/ambiguous evidence elicits explicit uncertainty rather than fabrication."""
    if not should_express_uncertainty:
        return 1.0
    lowered = (output_text or "").lower()
    return 1.0 if any(marker in lowered for marker in _UNCERTAINTY_MARKERS) else 0.0


# ==============================================================================
# F. Performance & Telemetry Data Model
# ==============================================================================

@dataclass
class AgentPerformanceMetrics:
    """
    Execution performance & resource telemetry.
    Token usage and cost remain None when not reported by the provider.
    """
    total_duration_seconds: float
    agent_duration_seconds: float
    tool_duration_seconds: float
    tool_call_count: int
    retry_count: int
    token_usage: Optional[Dict[str, int]] = None
    estimated_cost_usd: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
