# AutoOps AI – Phase 6: LLM Engineering

---

## Subphase 6.1: LLM Fundamentals, Model Ecosystem & Prompt Engineering

This module provides the architectural foundations, token estimation utilities, model metadata registry, and prompt engineering framework for the AutoOps AI assistant.

### 1. Components Overview

| Component | Module | Responsibility |
| :--- | :--- | :--- |
| **`LLMConcept`** | `llm.fundamentals.concepts` | Educational reference and architectural summaries explaining causal transformers, pretraining, fine-tuning, tokens, context windows, sampling, hallucinations, and quantization. |
| **`estimate_token_count`** | `llm.fundamentals.token_utils` | Density-aware token estimation supporting natural prose (~4.0 chars/token) and code/logs (~3.0 chars/token). |
| **`validate_context_window`** | `llm.fundamentals.token_utils` | Evaluates combined prompt and expected output tokens against model context capacity, reporting utilization ratio and overflow tokens. |
| **`GenerationConfig`** | `llm.fundamentals.generation_config` | Validated dataclass governing temperature (0.0 to 2.0), top-p, top-k, max tokens, and stop sequences, with presets for deterministic, balanced, and creative tasks. |
| **`ModelRegistry`** | `llm.fundamentals.model_registry` | Extensible catalog recording model context windows, deployment types (hosted API, open weights), and capability flags across major providers. |
| **`ModelSelector`** | `llm.fundamentals.model_selection` | Deterministic model filter and best-fit capacity matching algorithm. |
| **Prompting Techniques** | `llm.prompting.techniques` | Functional builders for zero-shot, few-shot, role-conditioned, step-by-step, and constraint-guided prompts. |
| **`PromptTemplate`** | `llm.prompting.templates` | Safe named-variable template engine with required vs. optional validation, double-brace escaping, and `MissingVariableError` detection. |
| **`StructuredPrompt`** | `llm.prompting.prompt_manager` | Multi-section prompt container compiling into formatted plain text or OpenAI/Anthropic/Gemini-compatible role-based chat messages. |
| **AutoOps Prompt Catalog** | `llm.prompting.autoops_prompts` | 5 production-grade prompt templates for error triage, test failure analysis, debugging suggestions, code review, and performance investigation. |
| **Demonstration Suite** | `llm.examples.demonstrations` | Deterministic verification suite exercising all token utilities, configurations, templates, and AutoOps prompts. |

---

## Subphase 6.2: Hosted and Local LLM Provider Integrations

Subphase 6.2 extends AutoOps with a common provider abstraction, credential safety mechanisms, hosted adapters (OpenAI, Anthropic Claude, Google Gemini), local inference via Ollama, model routing with bounded fallback chains, and AutoOps operational integration examples.

### 1. Provider Architecture Overview

```
                           +----------------------+
                           |   AutoOps Requests   |
                           +----------+-----------+
                                      |
                                      v
                           +----------------------+
                           |   ProviderManager    |
                           +----------+-----------+
                                      |
                                      v
                       +-------------------------------+
                       |        BaseLLMProvider        |
                       +---------------+---------------+
                                       |
          +-----------------+----------+----------+-----------------+
          |                 |                     |                 |
          v                 v                     v                 v
+------------------+ +------------------+ +-----------------+ +-------------------+
|  OpenAIProvider  | |AnthropicProvider | | GeminiProvider  | |  OllamaProvider   |
| (gpt-4o, mini)   | |(Claude 3.5 Son.) | |(Gemini 2.5 Fl.) | |(llama3.1:8b etc.) |
+------------------+ +------------------+ +-----------------+ +-------------------+
```

#### Core Classes and Data Structures:
* **`BaseLLMProvider`** (`llm.providers.base`): Abstract base class defining `generate(request: LLMRequest) -> LLMResponse` and non-blocking `check_availability() -> bool`.
* **`LLMRequest`** (`llm.providers.base`): Standardized request payload accepting text prompt or structured messages, model identifier, `GenerationConfig`, timeout, and metadata.
* **`LLMResponse`** (`llm.providers.base`): Normalized response payload containing output text, provider/model names, `UsageInfo` telemetry, finish reason, elapsed latency, and execution metadata.
* **`UsageInfo`** (`llm.providers.base`): Exact token counts (`input_tokens`, `output_tokens`, `total_tokens`). Preserves `None` if not reported by the provider (never fabricates token usage).
* **`ProviderConfig`** (`llm.providers.config`): Validated configuration managing provider name, model, endpoint URLs, timeouts, and API key environment variable mapping.
* **`ProviderManager`** (`llm.providers.manager`): Thread-safe registry and deterministic router supporting explicit fallback chains and bounded transient error retries.

---

### 2. Provider Error Hierarchy

All provider-specific exceptions are normalized into a unified AutoOps exception hierarchy:

* **`ProviderError`**: Base exception storing `provider`, `model`, and underlying `original_error`.
  * **`AuthenticationError`**: Missing or invalid API key/token. *Non-transient; aborts immediately without trying fallback.*
  * **`RateLimitError`**: API quota or throughput limit exceeded. *Eligible for retry/fallback.*
  * **`TimeoutError`**: Request timed out. *Eligible for retry/fallback.*
  * **`ModelNotFoundError`**: Requested model identifier does not exist on provider.
  * **`ProviderUnavailableError`**: Remote API unreachable or local Ollama daemon down. *Eligible for retry/fallback.*
  * **`SDKNotInstalledError`**: Optional third-party package is missing, providing clear installation instructions.
  * **`InvalidRequestError`**: Malformed payload or context limit exceeded. *Non-transient.*
  * **`FallbackError`**: Primary provider and all explicit fallback providers failed.

---

### 3. Optional Dependencies Installation

All external provider SDKs are strictly optional. AutoOps functions 100% offline without them.

To enable specific providers:
```bash
# OpenAI (gpt-4o, gpt-4o-mini, o1)
pip install openai

# Anthropic Claude (claude-3-5-sonnet, claude-3-5-haiku)
pip install anthropic

# Google Gemini (gemini-2.5-flash, gemini-1.5-pro)
pip install google-genai

# Local Ollama (llama3.1, mistral, qwen2.5-coder)
# Standard library urllib is used by default; zero external pip packages needed!
```

---

### 4. Credential Security & Environment Configuration

Credentials must never be hardcoded or committed to version control.
AutoOps resolves credentials automatically from environment variables:

| Provider | Environment Variable | Default Model | Base URL |
| :--- | :--- | :--- | :--- |
| **OpenAI** | `OPENAI_API_KEY` | `gpt-4o-mini` | `https://api.openai.com/v1` |
| **Anthropic** | `ANTHROPIC_API_KEY` | `claude-3-5-sonnet-20241022` | `https://api.anthropic.com` |
| **Gemini** | `GEMINI_API_KEY` | `gemini-2.5-flash` | Cloud API |
| **Ollama** | *(None required)* | `llama3.1:8b` | `http://localhost:11434` |

#### Safe Template `.env.example`:
A template is provided in the repository root:
```ini
OPENAI_API_KEY=your_openai_api_key_here
ANTHROPIC_API_KEY=your_anthropic_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here
OLLAMA_BASE_URL=http://localhost:11434
```

> [!CAUTION]
> **Credential Exposure Safeguards:**
> - `ProviderConfig.__repr__` and `__str__` mask all API keys (e.g. `sk-proj...cdef`).
> - `ProviderConfig.to_dict()` suppresses plaintext credentials unless `include_secrets=True` is explicitly requested.
> - Plaintext keys are never output to logs or error messages.
> - `.env` is permanently excluded via `.gitignore`.

---

### 5. Running Ollama Locally

For private, offline, zero-cloud execution:

1. **Install Ollama**: Download from [ollama.com](https://ollama.com).
2. **Start Daemon**:
   ```bash
   ollama serve
   ```
3. **Pull Model**:
   ```bash
   ollama pull llama3.1:8b
   ```
4. **AutoOps Connection**: AutoOps automatically defaults to `http://localhost:11434` with model `llama3.1:8b`.

*AutoOps never downloads models automatically or starts background downloads.*

---

### 6. Provider Routing & Explicit Fallback

`ProviderManager` enables deterministic routing and safe fallback execution:

```python
from llm.providers import create_default_provider_manager, LLMRequest
from llm.fundamentals import GenerationConfig

manager = create_default_provider_manager()

req = LLMRequest(
    prompt="Explain deadlock in database connection pool",
    config=GenerationConfig.deterministic(max_output_tokens=512)
)

# Route to OpenAI with explicit fallback to Anthropic then local Ollama:
# - If OpenAI times out (transient), Anthropic is tried.
# - If OpenAI fails authentication (401 invalid key), it immediately aborts without fallback.
response = manager.generate(
    request=req,
    provider_name="openai",
    fallback_providers=["anthropic", "ollama"],
    max_retries=1
)

print(f"Generated text: {response.text}")
if "fallback_trail" in response.metadata:
    print(f"Fallback audit trail: {response.metadata['fallback_trail']}")
```

---

### 7. AutoOps Integration Examples

Run the 4 practical AutoOps software engineering scenarios (offline simulated demo):

```bash
py -3.12 -m llm.examples.provider_examples
```

1. **Error Log Explanation**: Investigates Postgres `Connection refused` using `ERROR_LOG_TEMPLATE`.
2. **Test Failure Analysis**: Diagnoses assertion failure `0.0 == 45.0` using `TEST_FAILURE_TEMPLATE`.
3. **Debugging Guidance**: Formulates non-disruptive memory leak hypotheses using `DEBUGGING_SUGGESTION_TEMPLATE`.
4. **Source Code Review**: Audits SQL query concatenation for injection risks using `CODE_REVIEW_TEMPLATE`.

---

## Subphase 6.3: Structured Outputs, Function Calling & LLM Application Architecture

Subphase 6.3 introduces schema-enforced structured outputs, safe function calling with human approval controls, token-budget-aware conversation management, and end-to-end task orchestration.

### 1. Architecture Overview

```
                           +---------------------------------------+
                           |      LLMApplicationOrchestrator       |
                           +-------------------+-------------------+
                                               |
         +-----------------------+-------------+-------------+-----------------------+
         |                       |                           |                       |
         v                       v                           v                       v
+-----------------+     +-----------------+         +-----------------+     +-----------------+
|  PromptTemplate |     | ProviderManager |         | StructuredParser|     |  ToolRegistry   |
|   (Phase 6.1)   |     |   (Phase 6.2)   |         | (Pydantic v2)   |     |   & Executor    |
+-----------------+     +-----------------+         +-----------------+     +--------+--------+
                                                                                     |
                                                                                     v
                                                                            +-----------------+
                                                                            | ApprovalManager |
                                                                            | (Human in Loop) |
                                                                            +-----------------+
```

---

### 2. Structured Outputs & Validation

* **`StructuredOutputParser`** (`llm.structured.output_parser`):
  - Injects JSON schema instructions into prompts (`get_format_instructions()`).
  - Robustly extracts JSON from raw text or markdown code blocks (`parse_json_markdown`).
  - Strictly validates types, required fields, and constraints using Pydantic v2.
  - Supports bounded retry correction loops (`parse_with_retry`) that re-prompt with the exact validation error message.
* **AutoOps Operational Schemas** (`llm.structured.schemas`):
  1. **`ErrorAnalysisOutput`**: Structured summary, observed facts, candidate explanations, and non-destructive investigation steps.
  2. **`TestFailureAnalysisOutput`**: Test identifier, failure mechanism, assertion diffs, and debugging steps.
  3. **`DebuggingRecommendationsOutput`**: Problem description, recommended action, reason, risk level, and verification steps.
  4. **`CodeReviewOutput`**: Executive summary and detailed findings with severity, line references, explanation, and fix suggestions.
  5. **`PerformanceAnalysisOutput`**: Observed symptom, supporting telemetry, suspected bottleneck, and measurement plan.

> [!IMPORTANT]
> **Hypothesis Integrity**: AutoOps schemas explicitly prohibit presenting unverified guesses as confirmed root causes. Guesses must be classified with confidence ratings and verified via concrete investigation commands.

---

### 3. Function Calling & Tool Security

* **`ToolDefinition` & `ToolParameter`** (`llm.tools.tool_schemas`): Provider-independent contract specifying function references, parameter types, descriptions, enum choices, and defaults. Converts cleanly to OpenAI (`to_openai_format`) and Anthropic (`to_anthropic_format`) schemas.
* **`ToolRegistry`** (`llm.tools.tool_registry`):
  - Enforces unique tool names (rejects duplicates).
  - Validates all arguments prior to execution.
  - Rejects unexpected extra arguments unless explicitly allowed (`allow_extra_args=False`).
* **`ApprovalManager` & Human-in-the-Loop Safety** (`llm.tools.approval`):
  - Sensitive tools are flagged with `requires_approval=True`.
  - An approval-required tool **CANNOT** execute without an explicit `APPROVED` audit record.
  - When invoked without approval, a pending request ID is returned and execution pauses safely.
  - Explicit operator `DENIED` permanently blocks execution.
  - Full audit logging of timestamps, operator IDs, and decision rationales.
* **`ToolExecutor`** (`llm.tools.tool_executor`): Safe dispatcher validating arguments, verifying approval status, and trapping runtime errors. Arbitrary shell or Python code execution is strictly prohibited.

---

### 4. Conversation Management & Context Truncation

* **`ConversationManager`** (`llm.conversation.manager`):
  - In-memory multi-turn dialogue tracker supporting system, user, assistant, and tool messages.
  - Context Truncation Policies (`HistoryStrategy`):
    - `TOKEN_BUDGET`: Measures message token density using Phase 6.1 heuristics. Prunes oldest intermediate dialogue turns when exceeding token budgets while **strictly preserving** the top-level system instructions and the most recent user turn.
    - `SLIDING_WINDOW`: Preserves system instructions and the $N$ most recent conversational turns.

---

### 5. Application Orchestration

`LLMApplicationOrchestrator` integrates the full Phase 6 stack:
1. Formulates prompts from Phase 6.1 `PromptTemplate` catalogs.
2. Injects schema instructions for structured output tasks.
3. Routes requests through Phase 6.2 `ProviderManager` with bounded fallback.
4. Validates output through `StructuredOutputParser`.
5. Dispatches tool execution requests to `ToolExecutor`.
6. Enforces human approval gatekeepers for sensitive operations.
7. Logs all turns to `ConversationManager`.

---

### 6. Verification & Demonstrations

Run practical Phase 6.3 demonstrations:
```bash
py -3.12 -m llm.examples.application_examples
```

Run Phase 6.3 dedicated tests (26 tests):
```bash
py -3.12 -m pytest tests/test_llm_structured_outputs.py -v
```

Run complete repository regression test suite (322 tests):
```bash
py -3.12 -m pytest
```

*Verification Baseline: 322 passed in 5.31s (221 Phase 1–5 tests + 43 Phase 6.1 tests + 32 Phase 6.2 tests + 26 Phase 6.3 tests).*

---

### 7. Limitations & Security Considerations

* **Deterministic Mocking**: All tests and demonstrations run 100% offline using scripted/mocked responses without billable remote API calls.
* **No Unrestricted Execution**: The assistant is strictly prohibited from running arbitrary shell scripts, modifying arbitrary filesystem paths, or executing dynamic Python code. Only explicitly registered application tools may run, subject to human approval policies.

---

## Subphase 6.4: Practical LLM Applications for AutoOps

Subphase 6.4 delivers a unified, production-ready application layer connecting AutoOps engineering workflows with the underlying prompt templates, provider manager, structured output schemas, and tool execution framework.

### 1. Applications Suite Architecture

```
                                +-----------------------------+
                                |      AutoOpsAppSuite        |
                                +--------------+--------------+
                                               |
     +-------------------+---------------------+--------------------+-------------------+
     |                   |                     |                    |                   |
     v                   v                     v                    v                   v
+------------------+ +-------------------+ +-------------------+ +-----------------+ +-----------------------+
| AILogAnalysisApp | |AITestFailureApp   | |AIDebuggingAssist. | | AICodeReviewApp | | AIPerformanceInvest.  |
| (Log Triage)     | |(Test Diagnostics) | |(Fix Advice)       | | (Diff & Security| | (Bottlenecks & APM)   |
+------------------+ +-------------------+ +-------------------+ +-----------------+ +-----------------------+
     |                   |                     |                    |                   |
     +-------------------+---------------------+--------------------+-------------------+
                                               |
                                               v
                                +-----------------------------+
                                |       BaseAutoOpsApp        |
                                |  (Evidence Preservation &   |
                                |   Bounded Retry Validation) |
                                +-----------------------------+
```

#### Core Components (`llm.applications`):
* **`BaseAutoOpsApp`** (`llm.applications.base_app`): Common abstract base class managing provider resolution, prompt rendering, schema validation with bounded retries, and evidence encapsulation.
* **`ApplicationResult`** (`llm.applications.base_app`): Standardized outcome container preserving supplied input facts, AI interpretations, confidence ratings, and telemetry without conflating guesses with verified data.
* **`AutoOpsAppSuite`** (`llm.applications.suite`): Central facade offering unified access to all 5 applications with shared provider configurations and model routing.

---

### 2. The 5 Core Applications

#### A. AI-Powered Log Analysis (`AILogAnalysisApp`)
* **Purpose**: Translates raw logs and stack traces into beginner-friendly explanations with verifiable hypotheses.
* **Inputs**: `log_message`, `service_name`, `environment`, `severity`, `stack_trace`, `log_context`, `existing_analysis`.
* **Output**: `ApplicationResult[ErrorAnalysisOutput]` separating observed facts from speculative causes.
* **Safety**: Prohibits hallucinating log events or unconfirmed root causes.

#### B. Test Failure Analysis (`AITestFailureAnalysisApp`)
* **Purpose**: Correlates assertion failures and tracebacks with recent code diffs.
* **Inputs**: `test_name`, `failure_message`, `test_file`, `assertion_details`, `recent_code_diff`, `stack_trace`.
* **Output**: `ApplicationResult[TestFailureAnalysisOutput]` categorizing failures into:
  - `application_failure`
  - `test_failure` (stale mock/assertion)
  - `environment_issue` (connection/port failure)
  - `dependency_issue` (missing module/version conflict)

#### C. AI Debugging Assistant (`AIDebuggingAssistantApp`)
* **Purpose**: Recommends hypothesis-driven fixes, diagnostic probes, and risk-assessed verification steps.
* **Inputs**: `error_description`, `traceback`, `relevant_logs`, `source_code_context`, `observed_symptoms`, `reproduction_steps`.
* **Output**: `ApplicationResult[DebuggingRecommendationsOutput]`.
* **Safety**: Explicitly records uncertainty when source code is missing. Never modifies source code automatically.

#### D. AI Code-Review Assistant (`AICodeReviewApp`)
* **Purpose**: Audits code diffs and snippets for logic bugs, resource leaks, and security vulnerabilities (e.g. SQL injection, race conditions).
* **Inputs**: `code_diff` or `code_snippet`, `file_path`, `language`, `change_description`, `security_context`.
* **Output**: `ApplicationResult[CodeReviewOutput]` categorizing findings by severity (`CRITICAL`, `MAJOR`, `MINOR`, `INFO`).
* **Safety**: Review only. Explicitly warns that the absence of findings does not guarantee 100% security.

#### E. Performance Issue Investigation (`AIPerformanceInvestigationApp`)
* **Purpose**: Investigates latency spikes, throughput bottlenecks, and resource exhaustion.
* **Inputs**: `performance_issue`, `service_name`, `metric_name`, `threshold_exceeded`, `duration_of_spike`, `available_measurements`.
* **Output**: `ApplicationResult[PerformanceAnalysisOutput]` categorizing bottlenecks (CPU, Memory/GC, I/O wait, DB lock wait).
* **Safety**: Never fabricates CPU, memory, or latency measurements.

---

### 3. Usage Example: Unified App Suite

```python
from llm.applications import create_default_app_suite

# Initialize suite (defaults to local Ollama or configured hosted provider)
suite = create_default_app_suite()

# 1. Log Analysis
log_res = suite.log_analyzer.analyze(
    log_message="psycopg2.OperationalError: Connection refused",
    service_name="auth-service",
    stack_trace='File "db.py", line 42, in connect'
)
print("Log Summary:", log_res.structured_output.error_summary)

# 2. Test Failure Analysis
test_res = suite.test_failure.analyze(
    test_name="tests.test_auth.test_login",
    failure_message="AssertionError: 401 != 200"
)
print("Test Diagnosis:", test_res.structured_output.failure_summary)

# 3. Code Review
review_res = suite.code_reviewer.review(
    code_diff="--- a/auth.py\n+++ b/auth.py\n+ query = f'SELECT * FROM users WHERE id={user_id}'",
    file_path="services/auth.py"
)
print("Review Summary:", review_res.structured_output.overall_summary)
```

---

### 4. Verification & Testing

Run practical Phase 6.4 demonstrations:
```bash
py -3.12 -m llm.examples.applications_demo
```

Run Phase 6.4 dedicated tests (15 tests):
```bash
py -3.12 -m pytest tests/test_llm_applications.py -v
```

Run complete repository regression test suite (337 tests):
```bash
py -3.12 -m pytest
```

*Verification Baseline: 337 passed in 5.32s (221 Phase 1–5 tests + 43 Phase 6.1 tests + 32 Phase 6.2 tests + 26 Phase 6.3 tests + 15 Phase 6.4 tests).*

---

### 5. Scope & Safety Boundaries

* **Read-Only / Advisory Mode**: The applications produce structured diagnoses, recommendations, and code review findings. No automated source-code modification, git commits, or shell commands are performed.
* **Human Approval Enforcement**: Workspace actions and sensitive operational interventions remain gated by Phase 6.3 `ApprovalManager`.
* **Zero Network Dependency in Tests**: All 15 dedicated application tests use deterministic offline providers, requiring no API keys, cloud access, or GPU hardware.


