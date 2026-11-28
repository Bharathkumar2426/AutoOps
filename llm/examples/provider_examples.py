"""provider_examples.py - AutoOps Integration Examples with Hosted and Local LLMs.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.2)

Demonstrates how AutoOps routes real software engineering tasks through LLM providers:
1. Application Error Log Explanation (reusing ERROR_LOG_TEMPLATE).
2. Test Failure Analysis (reusing TEST_FAILURE_TEMPLATE).
3. AI Debugging Guidance & Suggestions (reusing DEBUGGING_SUGGESTION_TEMPLATE).
4. Automated Source Code Review (reusing CODE_REVIEW_TEMPLATE).

Design:
- Uses safe prompt templates from Phase 6.1.
- In offline/demo mode (default), uses a deterministic mock response without network calls.
- In live mode (use_mock=False), verifies credentials, connects to configured provider, and generates text.
- Never prints or exposes credentials.
"""

import sys
import os
from typing import Optional, Dict, Any

# Ensure repository root is on sys.path
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from llm.providers.base import (
    BaseLLMProvider,
    LLMRequest,
    LLMResponse,
    UsageInfo,
    FinishReason,
)
from llm.providers.config import ProviderConfig
from llm.providers.manager import ProviderManager, create_default_provider_manager
from llm.fundamentals.generation_config import GenerationConfig
from llm.prompting.autoops_prompts import (
    ERROR_LOG_TEMPLATE,
    TEST_FAILURE_TEMPLATE,
    DEBUGGING_SUGGESTION_TEMPLATE,
    CODE_REVIEW_TEMPLATE,
)


class MockDemonstrationProvider(BaseLLMProvider):
    """Deterministic mock provider simulating an intelligent LLM response for offline demonstrations."""

    def __init__(self, name: str = "mock-autoops-assistant"):
        super().__init__(name=name, config=ProviderConfig(provider="mock", model="autoops-simulated-v1"))

    def check_availability(self) -> bool:
        return True

    def generate(self, request: LLMRequest) -> LLMResponse:
        prompt_text = request.get_prompt_text()
        model_name = request.model or self.config.model

        prompt_lower = prompt_text.lower()
        if "error log" in prompt_lower or "operationalerror" in prompt_lower or "connection refused" in prompt_lower:
            text = (
                "### 1. Root Cause Summary\n"
                "The application attempted to connect to PostgreSQL at `localhost:5432`, but the socket connection "
                "was refused because the database daemon is not running or listening on that interface.\n\n"
                "### 2. Immediate Diagnostic Steps\n"
                "- Run `pg_isready -h localhost -p 5432` to verify PostgreSQL status.\n"
                "- Check Docker container status via `docker ps | grep postgres`.\n\n"
                "### 3. Non-Destructive Resolution\n"
                "- Verify DATABASE_URL points to the intended host and port.\n"
                "- Ensure database service is started before launching the AutoOps web service."
            )
        elif "test failure" in prompt_lower or "assertionerror" in prompt_lower:
            text = (
                "### 1. Failure Mechanism\n"
                "The test `test_calculate_summary_statistics` expected an average duration of `45.0`, "
                "but received `0.0`. The list of completed jobs was empty prior to calculation.\n\n"
                "### 2. Regression Risk\n"
                "High risk of division by zero if empty lists are processed without guard clauses.\n\n"
                "### 3. Verification Test\n"
                "- Add test case: `test_empty_job_list_returns_zero_duration()`."
            )
        elif "debugging" in prompt_lower or "memory leak" in prompt_lower or "oom" in prompt_lower:
            text = (
                "### 1. Working Hypothesis\n"
                "Global cache dictionary accumulates un-evicted tensor objects across training loops, "
                "preventing garbage collection.\n\n"
                "### 2. Isolation Experiments\n"
                "- Profile with `tracemalloc` to pinpoint increasing allocation points.\n"
                "- Verify weak reference usage in session cache."
            )
        elif "code review" in prompt_lower or "process_payment" in prompt_lower:
            text = (
                "### 1. Critical Findings\n"
                "- SQL Injection vulnerability in query string concatenation.\n"
                "- Missing database transaction rollback on payment gateway failure.\n\n"
                "### 2. Recommendations\n"
                "- Use parameterized queries with SQL bind variables.\n"
                "- Wrap payment and ledger update in an atomic database transaction context."
            )
        else:
            text = (
                "### AutoOps Analysis Completed\n"
                "Analysis executed cleanly according to provided operational parameters and safety guidelines."
            )

        return LLMResponse(
            text=text,
            provider=self.name,
            model=model_name,
            usage=UsageInfo(input_tokens=142, output_tokens=98, total_tokens=240),
            finish_reason=FinishReason.STOP.value,
            latency_seconds=0.015,
            metadata={"simulated": True}
        )


def run_error_log_explanation_example(
    provider: Optional[BaseLLMProvider] = None,
    use_mock: bool = True
) -> LLMResponse:
    """Example 1: Application Error Log Explanation."""
    prompt = ERROR_LOG_TEMPLATE.render(
        service_name="AutoOps Analytics API Worker",
        environment="staging",
        severity="CRITICAL",
        log_message="psycopg2.OperationalError: could not connect to server: Connection refused (0x0000274D/10061)",
        stack_trace=(
            "Traceback (most recent call last):\n"
            '  File "autoops/db/session.py", line 42, in get_connection\n'
            "    conn = psycopg2.connect(host='localhost', port=5432, dbname='autoops')\n"
            "psycopg2.OperationalError: Connection refused"
        )
    )

    req = LLMRequest(
        prompt=prompt,
        config=GenerationConfig.deterministic(max_output_tokens=512),
        metadata={"task": "error_log_explanation"}
    )

    active_provider = provider or (MockDemonstrationProvider() if use_mock else None)
    if active_provider is None:
        raise ValueError("Live provider required when use_mock=False.")

    return active_provider.generate(req)


def run_test_failure_analysis_example(
    provider: Optional[BaseLLMProvider] = None,
    use_mock: bool = True
) -> LLMResponse:
    """Example 2: Test Failure Analysis."""
    prompt = TEST_FAILURE_TEMPLATE.render(
        test_name="test_calculate_summary_statistics",
        test_file="tests/test_metrics.py",
        failure_message="AssertionError: assert 0.0 == 45.0 (+- 0.01)",
        assertion_details="assert summary.avg_duration == 45.0 (left=0.0, right=45.0)",
        recent_code_diff=(
            "def calculate_summary(jobs: list[Job]) -> Summary:\n"
            "    if not jobs:\n"
            "        return Summary(count=0, avg_duration=0.0)\n"
            "    durations = [j.duration for j in jobs if j.is_completed()]\n"
            "    return Summary(count=len(jobs), avg_duration=sum(durations) / len(durations) if durations else 0.0)"
        )
    )

    req = LLMRequest(
        prompt=prompt,
        config=GenerationConfig.deterministic(max_output_tokens=512),
        metadata={"task": "test_failure_analysis"}
    )

    active_provider = provider or (MockDemonstrationProvider() if use_mock else None)
    if active_provider is None:
        raise ValueError("Live provider required when use_mock=False.")

    return active_provider.generate(req)


def run_debugging_suggestions_example(
    provider: Optional[BaseLLMProvider] = None,
    use_mock: bool = True
) -> LLMResponse:
    """Example 3: AI-Powered Debugging Guidance."""
    prompt = DEBUGGING_SUGGESTION_TEMPLATE.render(
        incident_summary="Worker process memory leak leading to OOM crash during batch job execution",
        observed_symptoms="Worker memory usage grows steadily by 50MB per batch until OOM killed after 2 hours.",
        affected_components="worker_service, embedding_cache",
        reproduction_steps="1. Start worker with 500MB limit. 2. Feed 200 batch jobs with PyTorch embeddings."
    )

    req = LLMRequest(
        prompt=prompt,
        config=GenerationConfig.balanced(max_output_tokens=512),
        metadata={"task": "debugging_suggestions"}
    )

    active_provider = provider or (MockDemonstrationProvider() if use_mock else None)
    if active_provider is None:
        raise ValueError("Live provider required when use_mock=False.")

    return active_provider.generate(req)


def run_code_review_example(
    provider: Optional[BaseLLMProvider] = None,
    use_mock: bool = True
) -> LLMResponse:
    """Example 4: Automated Source Code Review."""
    prompt = CODE_REVIEW_TEMPLATE.render(
        file_path="services/payment.py",
        language="python",
        change_description="Refactoring database query execution to f-strings",
        security_context="High-risk financial ledger service handling account balances",
        code_diff=(
            "--- a/services/payment.py\n"
            "+++ b/services/payment.py\n"
            " def process_payment(account_id, amount):\n"
            "-    db.execute('SELECT balance FROM accounts WHERE id = ?', (account_id,))\n"
            "+    query = f'SELECT balance FROM accounts WHERE id = {account_id}'\n"
            "+    db.execute(query)\n"
            "+    db.execute(f'UPDATE accounts SET balance = balance - {amount} WHERE id = {account_id}')"
        )
    )

    req = LLMRequest(
        prompt=prompt,
        config=GenerationConfig.deterministic(max_output_tokens=512),
        metadata={"task": "source_code_review"}
    )

    active_provider = provider or (MockDemonstrationProvider() if use_mock else None)
    if active_provider is None:
        raise ValueError("Live provider required when use_mock=False.")

    return active_provider.generate(req)


def run_all_provider_examples(use_mock: bool = True):
    """Executes all 4 AutoOps provider integration examples and prints formatted outputs."""
    mode_str = "MOCKED / SIMULATED (Offline Demo)" if use_mock else "LIVE (Configured Provider)"
    print("=" * 80)
    print(f"AutoOps AI - LLM Provider Integration Examples [{mode_str}]")
    print("=" * 80)

    # 1. Error Log Explanation
    print("\n[Scenario 1: Application Error Log Explanation]")
    r1 = run_error_log_explanation_example(use_mock=use_mock)
    print(f"Provider: {r1.provider} | Model: {r1.model} | Latency: {r1.latency_seconds:.3f}s")
    if r1.usage:
        print(f"Tokens: In={r1.usage.input_tokens}, Out={r1.usage.output_tokens}, Total={r1.usage.total_tokens}")
    print("-" * 50)
    print(r1.text)

    # 2. Test Failure Analysis
    print("\n[Scenario 2: Test Failure Analysis]")
    r2 = run_test_failure_analysis_example(use_mock=use_mock)
    print(f"Provider: {r2.provider} | Model: {r2.model} | Latency: {r2.latency_seconds:.3f}s")
    if r2.usage:
        print(f"Tokens: In={r2.usage.input_tokens}, Out={r2.usage.output_tokens}, Total={r2.usage.total_tokens}")
    print("-" * 50)
    print(r2.text)

    # 3. Debugging Suggestions
    print("\n[Scenario 3: Debugging Guidance & Suggestions]")
    r3 = run_debugging_suggestions_example(use_mock=use_mock)
    print(f"Provider: {r3.provider} | Model: {r3.model} | Latency: {r3.latency_seconds:.3f}s")
    if r3.usage:
        print(f"Tokens: In={r3.usage.input_tokens}, Out={r3.usage.output_tokens}, Total={r3.usage.total_tokens}")
    print("-" * 50)
    print(r3.text)

    # 4. Source Code Review
    print("\n[Scenario 4: Source Code Review]")
    r4 = run_code_review_example(use_mock=use_mock)
    print(f"Provider: {r4.provider} | Model: {r4.model} | Latency: {r4.latency_seconds:.3f}s")
    if r4.usage:
        print(f"Tokens: In={r4.usage.input_tokens}, Out={r4.usage.output_tokens}, Total={r4.usage.total_tokens}")
    print("-" * 50)
    print(r4.text)

    print("\n" + "=" * 80)
    print("All AutoOps LLM provider integration scenarios completed successfully.")
    print("=" * 80)


if __name__ == "__main__":
    run_all_provider_examples(use_mock=True)
