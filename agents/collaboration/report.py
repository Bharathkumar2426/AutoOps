"""report.py - Multi-Agent Investigation Report and Synthesis Models.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.3)

Provides:
- EngineeringInvestigationReport: Structured artifact consolidating findings,
  root-cause analysis, and remediation recommendations from all collaborating agents.
- CollaborationResult: Comprehensive output from MultiAgentOrchestrator including
  execution telemetry, audit log, and full collaboration context.
"""

from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
import time


@dataclass
class EngineeringInvestigationReport:
    """
    Synthesized final report of a multi-agent engineering investigation.
    
    Contains:
    - Overall objective and executive summary.
    - Aggregated findings from individual specialized agents.
    - Deep root cause analysis.
    - Actionable remediation plan and regression verification strategy.
    """
    task_id: str
    objective: str
    summary: str
    subtask_results: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    root_cause_analysis: Dict[str, Any] = field(default_factory=dict)
    recommended_remediation: Dict[str, Any] = field(default_factory=dict)
    verification_strategy: str = ""
    participating_agents: List[Dict[str, Any]] = field(default_factory=list)
    telemetry: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes investigation report to dictionary."""
        return {
            "task_id": self.task_id,
            "objective": self.objective,
            "summary": self.summary,
            "subtask_results": self.subtask_results,
            "root_cause_analysis": self.root_cause_analysis,
            "recommended_remediation": self.recommended_remediation,
            "verification_strategy": self.verification_strategy,
            "participating_agents": self.participating_agents,
            "telemetry": self.telemetry,
            "created_at": self.created_at,
        }

    def to_markdown(self) -> str:
        """Renders report as a formatted Markdown engineering document."""
        lines = [
            f"# AutoOps Engineering Investigation Report",
            f"**Task ID:** `{self.task_id}`  ",
            f"**Objective:** {self.objective}  ",
            f"**Generated:** {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.created_at))}  ",
            "",
            "## 1. Executive Summary",
            self.summary.strip() or "No summary provided.",
            "",
            "## 2. Participating Agents",
        ]

        if self.participating_agents:
            for ag in self.participating_agents:
                lines.append(f"- **{ag.get('name', 'Agent')}** (`{ag.get('role', 'unknown')}`): {ag.get('status', 'active')}")
        else:
            lines.append("No participating agent metadata recorded.")

        lines.extend([
            "",
            "## 3. Subtask Investigation Findings",
        ])

        if self.subtask_results:
            for subtask_id, res in self.subtask_results.items():
                title = res.get("title", subtask_id)
                status = res.get("status", "unknown")
                lines.append(f"### Subtask `{subtask_id}`: {title} [{status.upper()}]")
                lines.append(f"**Assigned Role:** `{res.get('assigned_role', 'unknown')}`")
                findings = res.get("findings")
                if findings:
                    if isinstance(findings, dict):
                        for k, v in findings.items():
                            lines.append(f"- **{k}:** {v}")
                    else:
                        lines.append(f"- {findings}")
                if res.get("error"):
                    lines.append(f"- **Error:** {res['error']}")
                lines.append("")
        else:
            lines.append("No subtask findings recorded.\n")

        lines.extend([
            "## 4. Root Cause Analysis",
        ])
        if self.root_cause_analysis:
            for k, v in self.root_cause_analysis.items():
                lines.append(f"- **{k}:** {v}")
        else:
            lines.append("No root cause analysis recorded.")

        lines.extend([
            "",
            "## 5. Recommended Remediation & Action Plan",
        ])
        if self.recommended_remediation:
            for k, v in self.recommended_remediation.items():
                lines.append(f"- **{k}:** {v}")
        else:
            lines.append("No remediation plan recorded.")

        lines.extend([
            "",
            "## 6. Verification Strategy",
            self.verification_strategy.strip() or "No verification strategy specified.",
            "",
            "## 7. Execution Telemetry",
        ])
        if self.telemetry:
            for k, v in self.telemetry.items():
                lines.append(f"- **{k}:** {v}")
        else:
            lines.append("No telemetry recorded.")

        return "\n".join(lines)


@dataclass
class CollaborationResult:
    """
    Complete result returned by MultiAgentOrchestrator.
    """
    task_id: str
    status: str
    report: EngineeringInvestigationReport
    context: Dict[str, Any]
    audit_log: List[Dict[str, Any]]
    duration_seconds: float
    total_messages: int
    is_simulated: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes collaboration result to dictionary."""
        return {
            "task_id": self.task_id,
            "status": self.status,
            "report": self.report.to_dict(),
            "context": self.context,
            "audit_log": self.audit_log,
            "duration_seconds": round(self.duration_seconds, 4),
            "total_messages": self.total_messages,
            "is_simulated": self.is_simulated,
            "metadata": self.metadata,
        }
