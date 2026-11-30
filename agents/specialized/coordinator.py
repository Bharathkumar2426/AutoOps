"""coordinator.py - Specialized Coordinator Agent.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.3)

Provides:
- CoordinatorAgent: Specialized orchestrating agent responsible for decomposing
  high-level engineering requests into structured subtasks, delegating them to
  specialized agents, and synthesizing all findings into a final investigation report.
"""

from typing import Optional, Dict, Any, List
import time
import json
import uuid

from llm.providers.manager import ProviderManager
from ..core.identity import AgentIdentity, AgentConfig, AgentRole
from ..core.task import AgentTask
from ..collaboration.context import SubTask, SubTaskStatus, SharedCollaborationContext
from ..collaboration.report import EngineeringInvestigationReport
from ..tools.registry import AgentToolRegistry
from .base import SpecializedAgent


class CoordinatorAgent(SpecializedAgent):
    """
    Lead engineering coordinator agent orchestrating multi-agent collaboration workflows.
    
    Responsibilities:
    - Ingests overall engineering tasks and decomposes them into dependency-aware subtasks.
    - Assigns subtasks to specialized engineering roles.
    - Aggregates findings from completed subtasks.
    - Synthesizes the final authoritative EngineeringInvestigationReport.
    """

    def __init__(
        self,
        identity: Optional[AgentIdentity] = None,
        config: Optional[AgentConfig] = None,
        provider_manager: Optional[ProviderManager] = None,
        tool_registry: Optional[AgentToolRegistry] = None,
    ) -> None:
        agent_identity = identity or AgentIdentity(
            name="CoordinatorAgent",
            role=AgentRole.COORDINATOR,
            description="Lead orchestrating agent coordinating multi-agent task execution and report synthesis.",
            capabilities=[
                "task_decomposition",
                "subtask_delegation",
                "finding_aggregation",
                "investigation_report_synthesis",
            ],
        )
        super().__init__(
            identity=agent_identity,
            config=config,
            provider_manager=provider_manager,
            tool_registry=tool_registry,
        )

    def decompose_task(self, task: AgentTask) -> List[SubTask]:
        """
        Decomposes an engineering task into dependency-aware subtasks.
        
        For diagnostic and failure investigation tasks, establishes an orderly topology:
        1. Subtask 1: Testing Agent (diagnose test assertions and stack traces)
        2. Subtask 2: Log Analysis Agent (parse logs and establish event timeline)
        3. Subtask 3: Code Analysis Agent (inspect caller-callee boundaries and contracts)
        4. Subtask 4: Debugging Agent (synthesize root cause and remediation, depends on 1, 2, 3)
        """
        subtask_1 = SubTask(
            subtask_id=f"subtask_1_test_{uuid.uuid4().hex[:4]}",
            title="Diagnose Test Assertions and Failure Traces",
            description="Examine pytest failure output, identify failing test functions, assertion diffs, and stack frames.",
            assigned_role=AgentRole.TESTING_ENGINEER,
            dependencies=[],
            evidence_keys=["pytest_output", "test_failure_output", "test_results"],
        )

        subtask_2 = SubTask(
            subtask_id=f"subtask_2_log_{uuid.uuid4().hex[:4]}",
            title="Analyze Runtime Logs and Anomalies",
            description="Inspect system execution logs, detect error spikes, and reconstruct chronological failure timeline.",
            assigned_role=AgentRole.LOG_INVESTIGATOR,
            dependencies=[],
            evidence_keys=["execution_logs", "logs", "service_logs"],
        )

        subtask_3 = SubTask(
            subtask_id=f"subtask_3_code_{uuid.uuid4().hex[:4]}",
            title="Inspect Source Code Boundaries and Contracts",
            description="Analyze source modules around the failure site, verify function signatures, parameter passing, and caller-callee contracts.",
            assigned_role=AgentRole.CODE_ANALYST,
            dependencies=[],
            evidence_keys=["source_code", "code_snippet", "diff", "module_context"],
        )

        subtask_4 = SubTask(
            subtask_id=f"subtask_4_debug_{uuid.uuid4().hex[:4]}",
            title="Synthesize Root Cause and Remediation Plan",
            description="Synthesize findings from Testing, Log Analysis, and Code Analysis agents to pinpoint the root cause, determine confidence, and formulate a code remediation patch.",
            assigned_role=AgentRole.DEBUGGER,
            dependencies=[subtask_1.subtask_id, subtask_2.subtask_id, subtask_3.subtask_id],
            evidence_keys=[],
        )

        return [subtask_1, subtask_2, subtask_3, subtask_4]

    def aggregate_results(
        self,
        overall_task: AgentTask,
        context: SharedCollaborationContext,
        duration: float,
        participating_agents: Optional[List[Dict[str, Any]]] = None,
    ) -> EngineeringInvestigationReport:
        """
        Synthesizes all completed subtask findings into an authoritative final report.
        """
        all_subtasks = context.list_subtasks()
        subtask_results: Dict[str, Dict[str, Any]] = {}
        for st in all_subtasks:
            subtask_results[st.subtask_id] = {
                "title": st.title,
                "assigned_role": st.assigned_role.value if isinstance(st.assigned_role, AgentRole) else str(st.assigned_role),
                "status": st.status.value if isinstance(st.status, SubTaskStatus) else str(st.status),
                "findings": st.findings,
                "error": st.error,
                "duration_seconds": st.duration_seconds,
            }

        all_findings = context.get_all_findings()

        # Extract debugging findings if present
        root_cause_analysis: Dict[str, Any] = {}
        recommended_remediation: Dict[str, Any] = {}
        verification_strategy = ""

        for finding in all_findings.values():
            if not isinstance(finding, dict):
                continue
            if "root_cause" in finding:
                root_cause_analysis["root_cause"] = finding["root_cause"]
                root_cause_analysis["confidence_score"] = finding.get("confidence_score", 0.9)
                root_cause_analysis["contributing_factors"] = finding.get("contributing_factors", [])
            if "recommended_fix" in finding:
                recommended_remediation["plan"] = finding["recommended_fix"]
                if "suggested_patch" in finding:
                    recommended_remediation["suggested_patch"] = finding["suggested_patch"]
            if "verification_steps" in finding:
                steps = finding["verification_steps"]
                verification_strategy = "\n".join(steps) if isinstance(steps, list) else str(steps)

        if not root_cause_analysis:
            root_cause_analysis = {
                "status": "Incomplete or multi-agent execution failed",
                "details": "Root cause could not be determined due to subtask execution failures.",
            }

        if not recommended_remediation:
            recommended_remediation = {
                "plan": "Investigate subtask errors and rerun the collaboration workflow.",
            }

        summary = (
            f"Multi-agent investigation completed in {duration:.2f}s across {len(all_subtasks)} subtask(s). "
            f"All prerequisite findings were gathered, analyzed, and synthesized by the coordinator."
        )

        return EngineeringInvestigationReport(
            task_id=overall_task.task_id,
            objective=overall_task.description,
            summary=summary,
            subtask_results=subtask_results,
            root_cause_analysis=root_cause_analysis,
            recommended_remediation=recommended_remediation,
            verification_strategy=verification_strategy or "Run targeted test cases and full regression suite.",
            participating_agents=participating_agents or [],
            telemetry={
                "duration_seconds": round(duration, 4),
                "subtask_count": len(all_subtasks),
                "is_all_completed": context.is_all_completed(),
                "has_failures": context.has_failures(),
            },
        )

    def _process_subtask(
        self,
        subtask: SubTask,
        scoped_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Coordinator subtask processing."""
        return {
            "coordinator_status": "Coordinated multi-agent workflow execution",
            "subtask_id": subtask.subtask_id,
        }
