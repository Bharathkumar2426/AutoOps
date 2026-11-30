"""factory.py - Convenient Construction and Configuration of AutoOps Agents.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphases 8.1 - 8.4)

Provides:
- create_planning_agent: Factory constructing fully configured EngineeringPlanningAgent instances.
- create_tool_planning_agent: Factory constructing ToolAwarePlanningAgent with function calling.
- create_orchestrator: Factory constructing MultiAgentOrchestrator with specialized agents.
- create_engineering_workflow: Factory constructing EndToEndEngineeringWorkflow with safety & workspace bounds.
"""

from typing import Optional, Dict, Any
import os

from llm.providers.manager import ProviderManager, create_default_provider_manager
from .core.identity import AgentIdentity, AgentConfig, AgentRole
from .planning.planner import EngineeringPlanningAgent
from .mock_provider import DeterministicAgentMockProvider
from .tools.registry import AgentToolRegistry
from .tools.builtin import create_default_engineering_tools
from .tools.agent import ToolAwarePlanningAgent
from .collaboration.orchestrator import MultiAgentOrchestrator
from .collaboration.messages import MessageBus
from .specialized.coordinator import CoordinatorAgent
from .specialized.testing import TestingAgent
from .specialized.log_analysis import LogAnalysisAgent
from .specialized.code_analysis import CodeAnalysisAgent
from .specialized.debugging import DebuggingAgent
from .workspace.workspace import AuthorizedWorkspace
from .workspace.command_runner import ControlledCommandRunner
from .workspace.patcher import SafePatcher
from .safety.approvals import HumanApprovalManager
from .safety.audit import AuditLogger
from .workflows.engineering_workflow import EndToEndEngineeringWorkflow


def create_planning_agent(
    provider_name: Optional[str] = None,
    model_name: Optional[str] = None,
    temperature: float = 0.2,
    timeout_seconds: float = 60.0,
    allow_simulated_fallback: bool = False,
    provider_manager: Optional[ProviderManager] = None,
    name: str = "AutoOpsEngineeringPlanner",
) -> EngineeringPlanningAgent:
    """
    Factory creating an initialized EngineeringPlanningAgent configured for either
    offline mock execution or genuine LLM execution (Gemini, OpenAI, Ollama).
    """
    pm = provider_manager or create_default_provider_manager()

    if "mock" not in pm.list_providers():
        pm.register_provider("mock", DeterministicAgentMockProvider(), is_default=False)

    selected_provider = (
        provider_name
        or os.environ.get("AUTOOPS_LLM_PROVIDER")
        or "mock"
    ).strip().lower()

    selected_model = model_name
    if not selected_model and selected_provider == "gemini":
        selected_model = "gemini-2.5-flash"

    config = AgentConfig(
        provider_name=selected_provider,
        model_name=selected_model,
        temperature=temperature,
        timeout_seconds=timeout_seconds,
        allow_simulated_fallback=allow_simulated_fallback,
    )

    identity = AgentIdentity(
        name=name,
        role=AgentRole.PLANNER,
        description="Autonomous engineering planning agent for AutoOps Intelligent Software Engineering Assistant.",
        capabilities=[
            "task_decomposition",
            "dependency_ordering",
            "fact_hypothesis_separation",
            "verification_strategy",
            "safety_boundary_compliance",
        ],
    )

    agent = EngineeringPlanningAgent(
        identity=identity,
        config=config,
        provider_manager=pm,
    )
    agent.initialize()
    return agent


def create_tool_planning_agent(
    provider_name: Optional[str] = None,
    model_name: Optional[str] = None,
    tool_registry: Optional[AgentToolRegistry] = None,
    temperature: float = 0.2,
    timeout_seconds: float = 60.0,
    max_tool_iterations: int = 5,
    allow_simulated_fallback: bool = False,
    provider_manager: Optional[ProviderManager] = None,
    name: str = "AutoOpsToolAwarePlanner",
) -> ToolAwarePlanningAgent:
    """
    Factory creating an initialized ToolAwarePlanningAgent equipped with function calling
    and registered engineering tools.
    """
    pm = provider_manager or create_default_provider_manager()

    if "mock" not in pm.list_providers():
        pm.register_provider("mock", DeterministicAgentMockProvider(), is_default=False)

    selected_provider = (
        provider_name
        or os.environ.get("AUTOOPS_LLM_PROVIDER")
        or "mock"
    ).strip().lower()

    selected_model = model_name
    if not selected_model and selected_provider == "gemini":
        selected_model = "gemini-2.5-flash"

    config = AgentConfig(
        provider_name=selected_provider,
        model_name=selected_model,
        temperature=temperature,
        timeout_seconds=timeout_seconds,
        allow_simulated_fallback=allow_simulated_fallback,
    )

    identity = AgentIdentity(
        name=name,
        role=AgentRole.PLANNER,
        description="Tool-aware autonomous engineering agent capable of planning, function calling, and safe execution.",
        capabilities=[
            "task_decomposition",
            "function_calling",
            "controlled_tool_execution",
            "tool_evidence_incorporation",
            "fact_assumption_separation",
            "verification_strategy",
        ],
    )

    registry = tool_registry if tool_registry is not None else create_default_engineering_tools()

    agent = ToolAwarePlanningAgent(
        identity=identity,
        config=config,
        provider_manager=pm,
        tool_registry=registry,
        max_tool_iterations=max_tool_iterations,
    )
    agent.initialize()
    return agent


def create_orchestrator(
    provider_name: Optional[str] = None,
    model_name: Optional[str] = None,
    tool_registry: Optional[AgentToolRegistry] = None,
    temperature: float = 0.2,
    timeout_seconds: float = 60.0,
    allow_simulated_fallback: bool = False,
    provider_manager: Optional[ProviderManager] = None,
    message_bus: Optional[MessageBus] = None,
) -> MultiAgentOrchestrator:
    """
    Factory creating a fully configured MultiAgentOrchestrator pre-populated with:
    - CoordinatorAgent (lead orchestrator & result synthesizer)
    - TestingAgent (test failure & stack trace specialist)
    - LogAnalysisAgent (log parser & event timeline specialist)
    - CodeAnalysisAgent (source code & interface contract specialist)
    - DebuggingAgent (root cause isolation & remediation specialist)
    """
    pm = provider_manager or create_default_provider_manager()

    if "mock" not in pm.list_providers():
        pm.register_provider("mock", DeterministicAgentMockProvider(), is_default=False)

    selected_provider = (
        provider_name
        or os.environ.get("AUTOOPS_LLM_PROVIDER")
        or "mock"
    ).strip().lower()

    selected_model = model_name
    if not selected_model and selected_provider == "gemini":
        selected_model = "gemini-2.5-flash"

    config = AgentConfig(
        provider_name=selected_provider,
        model_name=selected_model,
        temperature=temperature,
        timeout_seconds=timeout_seconds,
        allow_simulated_fallback=allow_simulated_fallback,
    )

    registry = tool_registry if tool_registry is not None else create_default_engineering_tools()
    bus = message_bus or MessageBus()

    coordinator = CoordinatorAgent(
        config=config,
        provider_manager=pm,
        tool_registry=registry,
    )
    coordinator.initialize()

    testing_agent = TestingAgent(
        config=config,
        provider_manager=pm,
        tool_registry=registry,
    )
    testing_agent.initialize()

    log_agent = LogAnalysisAgent(
        config=config,
        provider_manager=pm,
        tool_registry=registry,
    )
    log_agent.initialize()

    code_agent = CodeAnalysisAgent(
        config=config,
        provider_manager=pm,
        tool_registry=registry,
    )
    code_agent.initialize()

    debugging_agent = DebuggingAgent(
        config=config,
        provider_manager=pm,
        tool_registry=registry,
    )
    debugging_agent.initialize()

    orchestrator = MultiAgentOrchestrator(
        coordinator=coordinator,
        message_bus=bus,
    )
    orchestrator.register_agent(testing_agent)
    orchestrator.register_agent(log_agent)
    orchestrator.register_agent(code_agent)
    orchestrator.register_agent(debugging_agent)

    return orchestrator


def create_engineering_workflow(
    workspace_root: str,
    provider_name: Optional[str] = None,
    model_name: Optional[str] = None,
    tool_registry: Optional[AgentToolRegistry] = None,
    audit_logger: Optional[AuditLogger] = None,
    approval_manager: Optional[HumanApprovalManager] = None,
    provider_manager: Optional[ProviderManager] = None,
) -> EndToEndEngineeringWorkflow:
    """
    Factory creating a fully integrated EndToEndEngineeringWorkflow with:
    - AuthorizedWorkspace restricted to workspace_root
    - AuditLogger preserving security audit history
    - ControlledCommandRunner with strict execution allowlist
    - HumanApprovalManager governing sensitive operations
    - SafePatcher providing backup and rollback capabilities
    - MultiAgentOrchestrator coordinating specialized engineering agents
    """
    logger_instance = audit_logger or AuditLogger()
    ws = AuthorizedWorkspace(root_path=workspace_root, audit_logger=logger_instance)
    approvals = approval_manager or HumanApprovalManager()
    runner = ControlledCommandRunner(workspace=ws, audit_logger=logger_instance)
    patcher = SafePatcher(workspace=ws, approval_manager=approvals, audit_logger=logger_instance)

    orch = create_orchestrator(
        provider_name=provider_name,
        model_name=model_name,
        tool_registry=tool_registry,
        provider_manager=provider_manager,
    )

    return EndToEndEngineeringWorkflow(
        workspace=ws,
        orchestrator=orch,
        command_runner=runner,
        patcher=patcher,
        approval_manager=approvals,
        audit_logger=logger_instance,
    )
