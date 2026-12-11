"""workflow.py - Phase 9.4 Engineering Workflow Pydantic Schemas.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.4)
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


# ============================================================================
# Projects & Workspaces
# ============================================================================

class ProjectCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=255)
    description: Optional[str] = Field(default=None, max_length=4000)
    repository_url: Optional[str] = Field(default=None, max_length=1024)


class ProjectUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Optional[str] = Field(default=None, min_length=1, max_length=255)
    description: Optional[str] = Field(default=None, max_length=4000)
    repository_url: Optional[str] = Field(default=None, max_length=1024)
    status: Optional[str] = Field(default=None, min_length=1, max_length=50)


class ProjectResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    description: Optional[str] = None
    repository_url: Optional[str] = None
    owner_user_id: str
    status: str
    created_at: datetime
    updated_at: datetime


class WorkspaceCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=255)
    description: Optional[str] = Field(default=None, max_length=4000)
    configuration: Dict[str, Any] = Field(default_factory=dict)


class WorkspaceResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: str
    name: str
    description: Optional[str] = None
    configuration: Dict[str, Any]
    created_at: datetime
    updated_at: datetime


# ============================================================================
# Engineering Tasks & Agent Runs
# ============================================================================

class TaskCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(..., min_length=1, max_length=255)
    description: Optional[str] = Field(default=None, max_length=8000)
    task_type: str = Field(..., min_length=1, max_length=100)
    workspace_id: Optional[str] = Field(default=None, max_length=36)
    priority: str = Field(default="medium", max_length=50)


class TaskUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: Optional[str] = Field(default=None, min_length=1, max_length=255)
    description: Optional[str] = Field(default=None, max_length=8000)
    priority: Optional[str] = Field(default=None, max_length=50)
    status: Optional[str] = Field(default=None, max_length=50)


class TaskResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: str
    workspace_id: Optional[str] = None
    title: str
    description: Optional[str] = None
    task_type: str
    priority: str
    status: str
    created_at: datetime
    updated_at: datetime


class ProposedPatchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requested_action: str = Field(default="patch_apply")
    file_path: str = Field(..., min_length=1, max_length=512)
    modified_content: str
    summary: str = Field(..., min_length=1, max_length=2000)
    explanation: Optional[str] = Field(default=None, max_length=2000)
    expected_impact: Optional[str] = Field(default=None, max_length=2000)


class InvestigateTaskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    proposed_patch: Optional[ProposedPatchInput] = None
    simulate_failure: bool = Field(default=False)


class AgentRunResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    task_id: str
    project_id: str
    agent_name: str
    execution_status: str
    provider_info: Dict[str, Any]
    input_summary: Optional[str] = None
    output_summary: Optional[str] = None
    execution_metadata: Dict[str, Any]
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    error_info: Optional[str] = None
    created_at: datetime


class AgentEvaluationDatasetSummaryResponse(BaseModel):
    dataset_id: str
    version: str
    description: str
    total_scenarios: int
    categories: Dict[str, int]


class AgentEvaluationRunCreateRequest(BaseModel):
    dataset_id: str = Field(default="autoops-agent-benchmark-v1", min_length=1, max_length=128)
    execution_mode: str = Field(default="mock", pattern="^(mock|simulated|live_provider)$")
    provider_name: Optional[str] = Field(default=None, max_length=64)
    model_name: Optional[str] = Field(default=None, max_length=128)
    max_tool_executions_per_run: int = Field(default=10, ge=1, le=50)
    max_retries: int = Field(default=2, ge=0, le=5)
    thresholds: Optional[Dict[str, float]] = None
    updated_at: datetime


# ============================================================================
# Investigation Reports
# ============================================================================

class InvestigationReportResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: str
    task_id: str
    agent_run_id: Optional[str] = None
    report_type: str
    title: str
    summary: str
    findings: List[Any]
    evidence_references: List[Any]
    recommendations: List[Any]
    confidence_score: Optional[float] = None
    report_metadata: Dict[str, Any]
    created_at: datetime


# ============================================================================
# Human Approvals
# ============================================================================

class ApprovalDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: str = Field(..., pattern="^(approved|rejected)$")


class ApprovalResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    task_id: str
    agent_run_id: Optional[str] = None
    requested_action: str
    proposed_changes_summary: str
    approval_status: str
    requested_at: datetime
    reviewed_at: Optional[datetime] = None
    reviewer_reference: Optional[str] = None
    action_payload: Dict[str, Any]
    execution_result: Optional[Dict[str, Any]] = None
    consumed_at: Optional[datetime] = None


# ============================================================================
# Audit Events
# ============================================================================

class AuditEventResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: Optional[str] = None
    task_id: Optional[str] = None
    actor_reference: str
    action: str
    resource_type: str
    resource_id: str
    event_details: Dict[str, Any]
    timestamp: datetime


# ============================================================================
# AI & RAG Evaluation (Phase 11.1)
# ============================================================================

class EvaluationDatasetSummaryResponse(BaseModel):
    dataset_id: str
    version: str
    name: str
    description: str
    document_count: int
    case_count: int


class EvaluationRunCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(default="autoops-benchmark-v1", min_length=1, max_length=120)
    strategy: str = Field(default="hybrid", pattern="^(hybrid|semantic|keyword)$")
    top_k: int = Field(default=3, ge=1, le=20)
    execution_mode: str = Field(default="mock", pattern="^(mock|simulated|live_provider)$")
    provider: str = Field(default="mock", min_length=1, max_length=100)
    model: Optional[str] = Field(default=None, max_length=150)
    thresholds: Optional[Dict[str, float]] = None


class EvaluationRunResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: str
    created_by_user_id: str
    dataset_id: str
    dataset_version: str
    execution_mode: str
    is_simulated: bool
    provider_name: str
    model_name: str
    status: str
    passed: bool
    config_json: Dict[str, Any]
    aggregate_metrics: Dict[str, Any]
    report_json: Dict[str, Any]
    error_info: Optional[str] = None
    created_at: datetime


class AgentEvaluationDatasetSummaryResponse(BaseModel):
    dataset_id: str
    version: str
    description: str
    total_scenarios: int
    categories: Dict[str, int]


class AgentEvaluationRunCreateRequest(BaseModel):
    dataset_id: str = Field(default="autoops-agent-benchmark-v1", min_length=1, max_length=128)
    execution_mode: str = Field(default="mock", pattern="^(mock|simulated|live_provider)$")
    provider_name: Optional[str] = Field(default=None, max_length=64)
    model_name: Optional[str] = Field(default=None, max_length=128)
    max_tool_executions_per_run: int = Field(default=10, ge=1, le=50)
    max_retries: int = Field(default=2, ge=0, le=5)
    thresholds: Optional[Dict[str, float]] = None
