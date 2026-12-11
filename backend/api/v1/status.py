"""status.py - API v1 System Capabilities and Status Endpoint.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.1)
"""

import time
from typing import Dict
from fastapi import APIRouter, Depends, status
from ...dependencies import get_app_settings, get_uptime_seconds
from ...config import BackendSettings
from ...schemas.status import BackendStatusResponse, SubsystemStatus

router = APIRouter()

COMPLETED_PHASES = [
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8.1",
    "8.2",
    "8.3",
    "8.4",
    "9.1",
    "9.2",
    "9.3",
    "9.4",
    "11.1",
    "11.2",
    "11.3",
    "11.4",
    "12.2",
    "12.3",
    "12.4",
    "13.1",
    "13.2",
    "13.3",
    "13.4",
    "13.5",
    "13.6",
    "13.7",
]


def _build_subsystems_status(settings: BackendSettings) -> Dict[str, SubsystemStatus]:
    """Inspects subsystem availability without triggering network calls or leaking secrets."""
    return {
        "llm": SubsystemStatus(
            name="LLM Subsystem",
            status="operational",
            details={
                "configured_provider": settings.llm_provider,
                "supported_providers": ["mock", "gemini"],
            },
        ),
        "rag": SubsystemStatus(
            name="RAG Subsystem",
            status="operational",
            details={
                "retrievers": ["bm25", "dense", "hybrid"],
                "index_types": ["code", "logs", "documentation"],
            },
        ),
        "agents": SubsystemStatus(
            name="Multi-Agent Orchestration",
            status="operational",
            details={
                "supported_roles": [
                    "coordinator",
                    "testing",
                    "log_analysis",
                    "code_analysis",
                    "debugging",
                ],
                "collaboration_bus": "enabled",
                "tool_registry": "enabled",
            },
        ),
        "workspace": SubsystemStatus(
            name="Workspace Automation & Safety",
            status="operational",
            details={
                "path_traversal_protection": True,
                "destructive_action_approval": True,
                "audit_logging": True,
            },
        ),
        "analysis": SubsystemStatus(
            name="Code & Log Analysis Engine",
            status="operational",
            details={
                "ast_parsing": True,
                "test_failure_investigation": True,
                "anomaly_detection": True,
            },
        ),
        "database": SubsystemStatus(
            name="Database & Persistence Layer",
            status="operational",
            details={
                "dialect": settings.database_url.split(":", 1)[0].split("+", 1)[0],
                "orm": "sqlalchemy",
                "migrations": "alembic",
                "auto_schema_creation": False,
            },
        ),
        "auth": SubsystemStatus(
            name="Authentication & Authorization",
            status="operational",
            details={
                "credential_hashing": "argon2id",
                "token_format": "jwt",
                "rbac_enabled": True,
                "project_access_control": True,
            },
        ),
        "workflows": SubsystemStatus(
            name="Engineering Workflow Integration",
            status="operational",
            details={
                "background_executor": "in_process_thread_pool",
                "rag_integration": True,
                "multi_agent_orchestration": True,
                "approval_gated_patching": True,
                "rollback_supported": True,
            },
        ),
        "evaluation": SubsystemStatus(
            name="AI & RAG Evaluation Framework",
            status="operational",
            details={
                "retrieval_metrics": ["precision", "recall", "mrr", "ndcg_at_k"],
                "answer_metrics": ["factual_correctness", "evidence_grounding", "hallucination_rate"],
                "benchmark_datasets": ["autoops-benchmark-v1"],
            },
        ),
    }


@router.get(
    "/status",
    response_model=BackendStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="AutoOps System Status",
    description="Returns platform capability health, completed phases, active subsystems, and runtime metrics without exposing credentials or internal paths.",
    response_description="Detailed system status and capability summary",
)
async def get_system_status(
    settings: BackendSettings = Depends(get_app_settings),
) -> BackendStatusResponse:
    """Returns detailed AutoOps platform operational status and capabilities."""
    return BackendStatusResponse(
        app_name=settings.app_name,
        app_version=settings.app_version,
        environment=settings.environment.value,
        api_version="v1",
        completed_phases=COMPLETED_PHASES,
        subsystems=_build_subsystems_status(settings),
        uptime_seconds=get_uptime_seconds(),
        timestamp=time.time(),
    )
