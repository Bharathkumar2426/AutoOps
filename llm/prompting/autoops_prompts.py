"""autoops_prompts.py - Practical Prompt Templates for AutoOps AI Assistant.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.1)

Provides 5 production-grade prompt templates tailored for software engineering operations:
1. Application Error Log Explanation (Incident triage, evidence isolation).
2. Test Failure Analysis (Assertion failure, regression isolation, code diff correlation).
3. Debugging Suggestion Generation (Hypothesis-driven non-disruptive triage).
4. Source Code Review Summary (Logic bugs, edge cases, resource leaks, security).
5. Performance Issue Investigation (Latency spikes, bottleneck identification).

SAFETY & INTEGRITY POLICIES:
- Explicitly mandates distinguishing observed facts from speculative assumptions.
- Prohibits inventing root causes without verifiable telemetry evidence.
- NEVER instructs the model to execute unauthorized commands or destructive modifications.
- Preserves technical identifiers (stack traces, ports, addresses, line numbers).
"""

from typing import Dict, Any
from .templates import PromptTemplate


ERROR_LOG_EXPLANATION_TEMPLATE_STR = """You are an Intelligent Software Engineering Assistant specialized in operational incident triage.

Context:
- Service: {service_name}
- Environment: {environment}
- Inferred Severity: {severity}

Log Message:
{log_message}

Stack Trace / Technical Context:
{stack_trace}

Instructions:
1. Extract and list the concrete observed facts (endpoints, exception types, durations, error codes).
2. Clearly separate observed evidence from speculative assumptions. Do NOT invent a root cause if the log lacks conclusive evidence.
3. Formulate the most probable operational hypotheses ranked by likelihood.
4. Provide non-destructive verification steps and diagnostic commands (e.g. log queries, metrics inspection) to confirm the issue.
5. Safety Rule: Never propose destructive commands or unauthorized code modifications."""


TEST_FAILURE_ANALYSIS_TEMPLATE_STR = """You are an Automated Testing and QA Engineering Specialist.

Test Information:
- Test Name: {test_name}
- Test File: {test_file}

Failure Details:
{failure_message}

Assertion Inspection:
{assertion_details}

Recent Code Diff Under Test:
{recent_code_diff}

Instructions:
1. Identify the exact failing assertion, showing expected value vs. actual observed value.
2. Correlate the failure with the recent code changes. Determine whether this is a genuine regression, an environment issue, or a stale test expectation.
3. Propose the minimal, targeted code or test adjustment required to resolve the failure safely.
4. List edge cases that should be verified before merging."""


DEBUGGING_SUGGESTION_TEMPLATE_STR = """You are a Principal Software Debugging and Systems Engineer.

Incident Overview:
- Summary: {incident_summary}
- Observed Symptoms: {observed_symptoms}
- Affected Components: {affected_components}

Reproduction Context:
{reproduction_steps}

Instructions:
1. Formulate 3 distinct diagnostic hypotheses explaining the observed symptoms.
2. For each hypothesis, define the exact non-disruptive verification action (log filter, thread dump inspection, or harmless probe).
3. Recommend an orderly, minimal-risk debugging path that avoids disrupting production traffic.
4. Constraint: Do not declare a root cause as fact without experimental proof."""


SOURCE_CODE_REVIEW_TEMPLATE_STR = """You are a Principal Code Reviewer and Security Auditor.

Review Context:
- File: {file_path} ({language})
- Change Summary: {change_description}
- Security Context: {security_context}

Code Diff:
```
{code_diff}
```

Instructions:
1. Audit the diff for logical bugs, boundary conditions, off-by-one errors, and null/None pointer risks.
2. Check for resource leaks (unclosed sockets, database connections, dangling file descriptors).
3. Evaluate security risks (injection vulnerabilities, secret leakage, unvalidated inputs).
4. Provide a structured review summary with specific line references and suggested fixes.
5. Safety: Review only; do not attempt automated code execution."""


PERFORMANCE_INVESTIGATION_TEMPLATE_STR = """You are a Performance and Site Reliability Engineer.

Performance Alert:
- Service Name: {service_name}
- Metric Name: {metric_name}
- Threshold Exceeded: {threshold_exceeded}
- Duration of Spike: {duration_of_spike}

Recent Deployments / Changes:
{recent_deployments}

Instructions:
1. Categorize the probable bottleneck: CPU bound, Memory/GC pressure, I/O wait, or Database lock contention.
2. Analyze the temporal correlation between the metric spike and recent deployments.
3. Propose a non-invasive profiling and metrics collection plan to isolate the hot path.
4. Recommend immediate mitigation options (e.g. rate-limiting, cache warming, connection pool scaling)."""


# Instantiated PromptTemplate objects with sensible defaults
ERROR_LOG_TEMPLATE = PromptTemplate(
    template_str=ERROR_LOG_EXPLANATION_TEMPLATE_STR,
    default_variables={
        "environment": "production",
        "severity": "ERROR",
        "stack_trace": "No stack trace provided."
    },
    template_name="error_log_explanation"
)

TEST_FAILURE_TEMPLATE = PromptTemplate(
    template_str=TEST_FAILURE_ANALYSIS_TEMPLATE_STR,
    default_variables={
        "assertion_details": "None specified.",
        "recent_code_diff": "No diff provided."
    },
    template_name="test_failure_analysis"
)

DEBUGGING_SUGGESTION_TEMPLATE = PromptTemplate(
    template_str=DEBUGGING_SUGGESTION_TEMPLATE_STR,
    default_variables={
        "reproduction_steps": "Intermittent failure; automated reproduction steps pending."
    },
    template_name="debugging_suggestions"
)

CODE_REVIEW_TEMPLATE = PromptTemplate(
    template_str=SOURCE_CODE_REVIEW_TEMPLATE_STR,
    default_variables={
        "security_context": "Internal microservice; standard authorization headers required.",
        "language": "python"
    },
    template_name="source_code_review"
)

PERFORMANCE_INVESTIGATION_TEMPLATE = PromptTemplate(
    template_str=PERFORMANCE_INVESTIGATION_TEMPLATE_STR,
    default_variables={
        "recent_deployments": "No deployments logged in the 60 minutes preceding the incident."
    },
    template_name="performance_investigation"
)


AUTOOPS_PROMPT_TEMPLATES: Dict[str, PromptTemplate] = {
    "error_log_explanation": ERROR_LOG_TEMPLATE,
    "test_failure_analysis": TEST_FAILURE_TEMPLATE,
    "debugging_suggestions": DEBUGGING_SUGGESTION_TEMPLATE,
    "source_code_review": CODE_REVIEW_TEMPLATE,
    "performance_investigation": PERFORMANCE_INVESTIGATION_TEMPLATE,
}
