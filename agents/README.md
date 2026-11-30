# AutoOps AI – Phase 8: Autonomous Engineering Agents

## Architectural Overview

AutoOps is an Intelligent Software Engineering Assistant combining software testing, log analysis, machine learning, deep learning, NLP, LLMs, RAG, debugging assistance, and controlled engineering automation.

**Phase 8** makes AutoOps capable of planning, coordinating, and executing real software engineering tasks through autonomous AI agents.

- **Phase 8.1**: Agent Fundamentals, Lifecycle Architecture & Structured Planning.
- **Phase 8.2**: Agent Tools, Function Calling & Intelligent Planning.
- **Phase 8.3**: Multi-Agent Collaboration & Orchestration.
- **Phase 8.4**: Workspace Automation, Safety & End-to-End Engineering Workflows.

```
+--------------------------------------------------------------------------------------------------+
|                                PHASE 8 AGENT & TOOL ARCHITECTURE                                 |
|                                                                                                  |
|  [AgentTask] (Description, Objective, Hard/Soft Constraints, Priority, Context Hints)            |
|       |                                                                                          |
|       v                                                                                          |
|  [AgentContext] <---> [ConversationManager (Phase 6)]                                            |
|  - Demarcated Evidence (<evidence_artifact>)                                                     |
|  - Token Estimation & Pruning                                                                    |
|       |                                                                                          |
|       v                                                                                          |
|  [ToolAwarePlanningAgent / EngineeringPlanningAgent]                                             |
|  - Lifecycle FSM: CREATED -> INITIALIZED -> RUNNING -> COMPLETED / FAILED / CANCELLED            |
|  - Strict Safety Boundaries (Forbidden shell injection, code execution, path traversal)         |
|  - Multi-Turn Tool Loop (Bounded by max_tool_iterations, default: 5)                             |
|       |                                                                                          |
|       +-----------------------------------+                                                      |
|       | Function Calling Request          | Function Calling Response                            |
|       v                                   v                                                      |
|  [LLM ProviderManager]             [ControlledToolExecutor]                                      |
|  - Gemini (gemini-2.5-flash)       - Validates schemas & safety boundaries                       |
|  - Deterministic Mock Provider     - Executes only registered tools                              |
|  - OpenAI, Anthropic, Ollama       - Traps exceptions without crashing                           |
|       |                                   |                                                      |
|       |                                   v                                                      |
|       |                            [AgentToolRegistry]                                           |
|       |                            - pytest_failure_analyzer                                     |
|       |                            - evidence_search                                             |
|       |                            - test_failure_summarizer                                     |
|       |                            - project_metadata_inspector                                  |
|       v                                                                                          |
|  [StructuredOutputParser] (Phase 6)                                                              |
|  - Pydantic Schema Validation (EngineeringPlan, ExecutionStep)                                   |
|  - Facts (Direct Evidence + Tool Results) vs. Working Assumptions Strict Separation              |
|       |                                                                                          |
|       v                                                                                          |
|  [AgentResponse]                                                                                 |
|  - Structured Plan, Ordered Steps, Executed Tools, Unresolved Issues, Telemetry, Markdown        |
+--------------------------------------------------------------------------------------------------+
```

---

## Core Components and Responsibilities

### 1. Agent Identity & Configuration (`agents.core.identity`)
- **`AgentRole`**: Standardized engineering agent roles (`PLANNER`, `GENERAL_ENGINEER`, `LOG_INVESTIGATOR`, `TEST_DEBUGGER`, `CODE_ANALYST`, `COORDINATOR`).
- **`AgentIdentity`**: Unique identifier (`agent_id`), name, role, capabilities list, and creation metadata.
- **`AgentConfig`**: Operational runtime parameters (context token budget, temperature, timeouts, max tool iterations, provider/model targeting).

### 2. Execution Lifecycle State Machine (`agents.core.lifecycle`)
Governed by `AgentLifecycleManager` with strict state transition enforcement and audit logging:
- **`CREATED`**: Agent initialized with identity and configuration.
- **`INITIALIZED`**: Agent prepared and ready to accept tasks.
- **`RUNNING`**: Active task processing, function calling, and plan formulation.
- **`WAITING`**: Idle state waiting for external input or sub-agent responses.
- **`COMPLETED`**: Successfully generated validated structured plan.
- **`FAILED`**: Terminated due to provider error, schema failure, or unrecoverable error.
- **`CANCELLED`**: Programmatically or manually cancelled.
- **Transition Validation**: Illegal transitions raise `InvalidStateTransitionError`.

### 3. Task Representation & Context Management (`agents.core.task`, `agents.core.context`)
- **`AgentTask`**: Captures user instructions, primary objectives, operational constraints (`TaskConstraint`), priority (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`), and context hints.
- **`AgentContext`**: Composes with Phase 6 `ConversationManager` and `token_utils`. Demarcates untrusted repository evidence (`<evidence_artifact>`) to prevent prompt injection.

### 4. Tool Registry & Discovery (`agents.tools.registry`, `agents.tools.base`)
- **`AgentTool`**: Provider-neutral definition of an approved engineering tool with:
  - Canonical identifier name (validated lowercase alphanumeric/underscore syntax).
  - Explicit description explaining tool purpose and parameters.
  - Parameter definitions (`ToolParameter`) with types (`string`, `integer`, `number`, `boolean`, `array`, `object`), defaults, and enum constraints.
  - Schema export via `to_function_declaration()` compatible with Gemini and standard function calling APIs.
- **`AgentToolRegistry`**: Thread-safe central registry managing approved tools:
  - Supports registration, lookup, listing, unregistering, and category grouping.
  - Rejects duplicate tool names with `ToolAlreadyRegisteredError`.
  - Rejects missing or invalid tools with `ToolNotFoundError` or `ToolRegistrationError`.

### 5. Controlled Tool Execution Layer (`agents.tools.execution`)
- **`ControlledToolExecutor`**:
  - Enforces safety boundaries: scans arguments for forbidden patterns (`rm -rf`, `os.system`, `subprocess`, `eval(`, `exec(`) before execution.
  - Validates arguments against parameter schemas before executing callables.
  - Traps exceptions without crashing the agent, capturing error diagnostics in `ToolExecutionResult`.
  - Enforces execution limits (`max_executions_per_run`, default: 10) to prevent infinite loops.
  - Records execution telemetry (tool name, status, duration, arguments, result).

### 6. Standard Builtin Engineering Tools (`agents.tools.builtin`)
1. **`pytest_failure_analyzer`**: Analyzes a supplied pytest failure traceback to extract failed test file, function, exception type, failing line, and suggested diagnostic action.
2. **`evidence_search`**: Searches supplied engineering evidence artifacts by keyword or concept and returns ranked matches.
3. **`test_failure_summarizer`**: Summarizes multi-test reports into total/failed/passed counts and prioritized target failures.
4. **`project_metadata_inspector`**: Inspects structured project metadata, active phases, verified baselines, and safety boundaries.
- **`create_default_engineering_tools()`**: Factory populating the registry with all standard tools.

### 7. LLM Function Calling & Provider Integration (`llm.providers`)
- **Function Calling Abstractions**:
  - `ToolCall`: Standardized tool call representation (`name`, `arguments`, `call_id`).
  - `ChatMessage`: Enhanced to support `tool_calls` and `role="tool"` responses.
  - `LLMRequest`: Accepts `tools` schema declarations.
  - `LLMResponse`: Reports `tool_calls` and `finish_reason="tool_calls"`.
- **Gemini Provider (`GeminiProvider`)**:
  - Supports Google Gemini function calling via `google-genai` and API version `v1beta`.
  - Formats declarations into `GenerateContentConfig(tools=[{"function_declarations": ...}])`.
  - Parses candidate `function_call` parts into normalized `ToolCall` instances.
  - Formats tool results into `function_response` parts for model consumption.
- **Deterministic Mock Provider (`DeterministicAgentMockProvider`)**:
  - Simulates function calling deterministically for offline testing.
  - Turn 1: Emits simulated tool call (`pytest_failure_analyzer`, `evidence_search`, etc.).
  - Turn 2: Ingests tool result and synthesizes terminal structured engineering plan.
  - Truthfully reports `is_simulated = True`.

### 8. Intelligent Tool-Aware Agent (`agents.tools.agent`)
- **`ToolAwarePlanningAgent`**:
  - Multi-turn execution loop bounded by `max_tool_iterations` (default: 5).
  - Emits tool declarations to LLM provider.
  - Executes requested tools via `ControlledToolExecutor`.
  - Ingests tool results as verified evidence, adding tool-derived facts into `known_facts`.
  - Separates verified tool facts from `working_assumptions`.
  - Produces final `AgentResponse` containing structured plan, executed tools list, and unresolved issues.

### 9. Specialized Engineering Agents (`agents.specialized`)
- **`CoordinatorAgent`**: Decomposes high-level engineering tasks into dependency-aware subtasks, assigns roles, and synthesizes findings into the final report.
- **`TestingAgent`**: Analyzes test execution failures, stack traces, assertion differences, and failing code boundaries.
- **`LogAnalysisAgent`**: Ingests runtime logs, calculates error/warning counts, detects anomalies, and reconstructs event timelines.
- **`CodeAnalysisAgent`**: Inspects source code modules, function contracts, argument types, and caller-callee boundaries.
- **`DebuggingAgent`**: Ingests upstream findings from Testing, Log Analysis, and Code Analysis agents, pinpoints the root cause with confidence scoring, and formulates remediation patches.

### 10. Message Protocols & Message Bus (`agents.collaboration.messages`)
- **`AgentMessage`**: Structured, validated communication envelope tracking sender/receiver identities, roles, `MessageType` (`TASK_ASSIGNMENT`, `PROGRESS_UPDATE`, `FINDINGS`, `COMPLETION`, `FAILURE`), and subtask association.
- **`MessageBus`**: Thread-safe in-memory message routing system maintaining an immutable audit log and task-scoped retrieval.

### 11. Shared Collaboration Context & Scoped State (`agents.collaboration.context`)
- **`SubTask`**: Discrete, dependency-tracked subtask with explicit lifecycle status (`PENDING`, `IN_PROGRESS`, `COMPLETED`, `FAILED`, `BLOCKED`, `SKIPPED`).
- **`SharedCollaborationContext`**: Central state repository providing role-scoped context views (`get_scoped_context`), preventing context pollution across subtasks.

### 12. Multi-Agent Orchestrator & Synthesis (`agents.collaboration.orchestrator`, `agents.collaboration.report`)
- **`MultiAgentOrchestrator`**: Coordinates topological execution of subtasks, handles dependency failures gracefully (marking dependent tasks `BLOCKED` without crashing), and aggregates findings.
- **`EngineeringInvestigationReport`**: Standardized Markdown and structured dictionary report consolidating executive summary, subtask results, root cause analysis, remediation plan, and verification strategy.
- **`CollaborationResult`**: Complete output containing report, audit log, context snapshot, status, duration, and telemetry.

### 13. Workspace Automation & Security Container (`agents.workspace.workspace`)
- **`AuthorizedWorkspace`**: Confines all file operations strictly to authorized workspace roots.
  - Resolves canonical paths (`os.path.realpath`) and prevents path traversal (`..` escapes, symlink redirection).
  - Enforces file size thresholds (`max_file_size_bytes`, default 1 MB) and directory traversal depth bounds (`max_depth`, default 6).
  - Automatically redacts API keys, passwords, and authorization tokens.

### 14. Controlled Command Execution (`agents.workspace.command_runner`)
- **`ControlledCommandRunner`**: Bounded process execution runner.
  - Strict binary allowlist: `pytest`, `python`, `py`, `git`.
  - Disallows shell interpretation (`shell=False`) and rejects shell metacharacters (`;`, `&&`, `|`, `>`, `<`, `$`).
  - Restricts `git` strictly to read-only queries (`status`, `diff`, `log`, `branch`). Destructive commands (`commit`, `push`, `reset`) are rejected.
  - Enforces configurable execution timeouts and output buffer truncation.

### 15. Human Approval & Permission System (`agents.safety.approvals`)
- **`HumanApprovalManager`**: Explicit human authorization gate before sensitive actions.
  - Governs `ActionType` (`FILE_WRITE`, `FILE_DELETE`, `PATCH_APPLY`, `COMMAND_EXECUTE`, `GIT_OPERATION`, `DEPLOYMENT`).
  - Tracks lifecycle states (`PENDING`, `APPROVED`, `REJECTED`, `EXPIRED`, `CANCELLED`).
  - Records operator identity, decision reasons, timestamps, and risk assessments (`RiskLevel`).
  - Invariant: Never treats agent recommendations as approval; never auto-approves sensitive actions.

### 16. Safe Code Patching & Rollback Engine (`agents.workspace.patcher`)
- **`SafePatcher`**: Controlled file modifier.
  - Generates unified diffs (`difflib.unified_diff`) for reviewable human inspection.
  - Enforces valid approval (`ApprovalRequest.is_approved`) before writing to disk.
  - Creates automatic pre-mutation backups (`BackupRecord`).
  - Supports instant, deterministic rollback (`rollback()`) restoring exact original contents.

### 17. End-to-End Engineering Workflow (`agents.workflows.engineering_workflow`)
- **`EndToEndEngineeringWorkflow`**: Unifies all Phase 7 and Phase 8 capabilities into a complete cycle:
  `Inspection` -> `Diagnostic Run` -> `Multi-Agent Analysis` -> `Patch Proposal` -> `Approval Gate` -> `Patch Application` -> `Verification Run` -> `Rollback (on failure)` -> `Report & Audit Synthesis`.
- **`WorkflowStatus`**: Distinguishes `RECOMMENDATION_GENERATED`, `APPROVAL_REQUESTED`, `APPROVAL_REJECTED`, `MODIFICATION_APPLIED`, `VERIFICATION_PASSED`, and `VERIFICATION_FAILED`.

### 18. Safety Boundaries & Security Invariants
- ❌ No arbitrary shell or terminal execution (`shell=False` strictly enforced).
- ❌ No arbitrary Python script execution (`eval`, `exec`, `python -c`).
- ❌ No unrestricted filesystem modifications outside authorized workspace root.
- ❌ No automated Git commits or pushes.
- ❌ No deployment or network socket binding.
- ❌ No automated approval of sensitive operations.
- ✅ Bounded, registered tools executing in memory or read-only scope.
- ✅ Untrusted model-generated tool arguments validated before execution.
- ✅ Automated pre-patch backups and instant rollback.

---

## Practical Demonstrations

### 1. Phase 8.4 End-to-End Workspace Workflow Demo (`agent_workspace_workflow_demo.py`)
Demonstrates an end-to-end engineering workflow in an isolated sandbox workspace:
> *"Diagnose test failure in tests/test_service.py, inspect caller-callee boundaries in src/service.py, generate a backwards-compatible fix, request human approval, apply the patch, and verify with pytest."*

```powershell
# Offline deterministic mock demonstration (default):
py -3.12 agents/examples/agent_workspace_workflow_demo.py

# Interactive human approval prompt (operator review):
py -3.12 agents/examples/agent_workspace_workflow_demo.py --interactive

# Live Google Gemini demonstration (reads GEMINI_API_KEY from environment):
py -3.12 agents/examples/agent_workspace_workflow_demo.py --provider gemini

# Output as structured JSON:
py -3.12 agents/examples/agent_workspace_workflow_demo.py --json
```

### 2. Phase 8.3 Multi-Agent Collaboration Demo (`agent_collaboration_demo.py`)
```powershell
# Offline deterministic mock demonstration:
py -3.12 agents/examples/agent_collaboration_demo.py
```

### 3. Phase 8.2 Tool Use & Function Calling Demo (`agent_tool_use_demo.py`)
```powershell
# Offline deterministic mock demonstration:
py -3.12 agents/examples/agent_tool_use_demo.py
```

### 4. Phase 8.1 Planning Demo (`agent_planning_demo.py`)
```powershell
# Offline deterministic planning demonstration:
py -3.12 agents/examples/agent_planning_demo.py
```

---

## Test Verification

Run dedicated Phase 8 agent test suites (74 tests):
```powershell
py -3.12 -m pytest tests/test_agents_core.py tests/test_agents_planning.py tests/test_agents_tools.py tests/test_agents_collaboration.py tests/test_agents_workspace_automation.py -v
```

Run complete repository regression test suite (513 tests):
```powershell
py -3.12 -m pytest tests/
```
