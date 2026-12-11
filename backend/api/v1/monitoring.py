"""monitoring.py - Project-Aware Continuous Monitoring & Observability API Endpoints.

AutoOps AI - Phase 13: Product & Feature Expansion (Subphase 13.3)
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, ConfigDict
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from ...config import BackendSettings
from ...db.models import MonitoringIncident, MonitoringSnapshot, User
from ...db.services.auth_service import AuthorizationService
from ...dependencies import get_app_settings, get_db
from ...monitoring.collector import MetricsCollector, collect_system_resources
from ...monitoring.monitor import ContinuousMonitorService
from ...security.dependencies import get_current_user
from ...security.exceptions import AuthorizationError
from ...security.rbac import Permission

router = APIRouter()


class MonitoringIncidentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: Optional[str] = None
    component: str
    metric_name: str
    severity: str
    status: str
    title: str
    description: str
    observed_value: Optional[float] = None
    threshold_value: Optional[float] = None
    occurrence_count: int
    first_seen_at: datetime
    last_seen_at: datetime
    resolved_at: Optional[datetime] = None


class MonitoringSnapshotResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    recorded_at: datetime
    overall_status: str
    request_count: int
    error_rate: float
    p95_latency_ms: float
    db_ok: bool
    db_latency_ms: Optional[float] = None
    active_runs: int
    cpu_percent: Optional[float] = None
    memory_percent: Optional[float] = None


def _get_collector(request: Request, settings: BackendSettings) -> MetricsCollector:
    collector = getattr(request.app.state, "metrics_collector", None)
    if collector is None:
        return MetricsCollector(slow_request_ms=settings.monitoring_slow_request_ms)
    return collector


@router.get(
    "/projects/{project_id}/monitoring/overview",
    status_code=status.HTTP_200_OK,
    summary="Get Project-Aware Monitoring & Observability Overview",
)
def get_project_monitoring_overview(
    project_id: str,
    request: Request,
    history_limit: int = Query(default=20, ge=1, le=120),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: BackendSettings = Depends(get_app_settings),
) -> Dict[str, Any]:
    try:
        AuthorizationService(db).verify_project_access(current_user, project_id, Permission.PROJECT_READ)
    except AuthorizationError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    collector = _get_collector(request, settings)
    svc = ContinuousMonitorService(
        session=db,
        settings=settings,
        collector=collector,
        app_state=request.app.state,
    )
    deps = svc.check_dependencies()
    api_metrics = collector.snapshot()
    resources = collect_system_resources()
    activity = svc.get_executor_activity(project_id=project_id)

    incidents = list(
        db.scalars(
            select(MonitoringIncident)
            .where(or_(MonitoringIncident.project_id == project_id, MonitoringIncident.project_id.is_(None)))
            .order_by(MonitoringIncident.last_seen_at.desc())
            .limit(20)
        ).all()
    )
    snapshots = list(
        db.scalars(
            select(MonitoringSnapshot)
            .order_by(MonitoringSnapshot.recorded_at.desc())
            .limit(history_limit)
        ).all()
    )
    snapshots.reverse()

    open_count = sum(1 for i in incidents if i.status == "open")
    overall_status = "unhealthy" if not deps["database_ok"] else ("degraded" if open_count > 0 else "healthy")

    return {
        "project_id": project_id,
        "overall_status": overall_status,
        "monitoring_enabled": settings.monitoring_enabled,
        "monitoring_interval_seconds": settings.monitoring_interval_seconds,
        "dependencies": deps,
        "api_metrics": api_metrics,
        "resources": {
            "cpu_percent": resources.cpu_percent,
            "memory_percent": resources.memory_percent,
            "process_memory_mb": resources.process_memory_mb,
            "source": resources.source,
        },
        "executor_activity": activity,
        "open_incidents_count": open_count,
        "incidents": [MonitoringIncidentResponse.model_validate(i).model_dump(mode="json") for i in incidents],
        "snapshots": [MonitoringSnapshotResponse.model_validate(s).model_dump(mode="json") for s in snapshots],
    }


@router.get(
    "/projects/{project_id}/monitoring/incidents",
    response_model=List[MonitoringIncidentResponse],
    status_code=status.HTTP_200_OK,
    summary="List Project & Platform Monitoring Incidents",
)
def list_project_monitoring_incidents(
    project_id: str,
    status_filter: Optional[str] = Query(default=None, alias="status", pattern="^(open|resolved)$"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> List[MonitoringIncidentResponse]:
    try:
        AuthorizationService(db).verify_project_access(current_user, project_id, Permission.PROJECT_READ)
    except AuthorizationError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    stmt = select(MonitoringIncident).where(
        or_(MonitoringIncident.project_id == project_id, MonitoringIncident.project_id.is_(None))
    )
    if status_filter:
        stmt = stmt.where(MonitoringIncident.status == status_filter)
    rows = list(db.scalars(stmt.order_by(MonitoringIncident.last_seen_at.desc()).limit(50)).all())
    return [MonitoringIncidentResponse.model_validate(r) for r in rows]


@router.post(
    "/projects/{project_id}/monitoring/evaluate",
    status_code=status.HTTP_200_OK,
    summary="Trigger On-Demand Health & Threshold Evaluation",
)
def trigger_monitoring_evaluation(
    project_id: str,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: BackendSettings = Depends(get_app_settings),
) -> Dict[str, Any]:
    try:
        AuthorizationService(db).verify_project_access(current_user, project_id, Permission.WORKSPACE_MANAGE)
    except AuthorizationError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    collector = _get_collector(request, settings)
    svc = ContinuousMonitorService(
        session=db,
        settings=settings,
        collector=collector,
        app_state=request.app.state,
    )
    result = svc.evaluate_once(persist_snapshot=True)
    return {"evaluated": True, **result}
