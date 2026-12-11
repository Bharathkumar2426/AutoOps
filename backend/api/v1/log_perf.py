"""log_perf.py - Log Intelligence, Performance Analysis & Authorized Performance Testing API.

AutoOps AI - Phase 13: Product & Feature Expansion (Subphase 13.4)
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from ...config import BackendSettings
from ...db.exceptions import EntityNotFoundError, PersistenceValidationError
from ...db.models import User
from ...dependencies import get_app_settings, get_db
from ...monitoring.collector import MetricsCollector
from ...security.dependencies import get_current_user
from ...security.exceptions import AuthorizationError
from ...workflows.log_intelligence_service import LogIntelligenceService
from ...workflows.performance_service import PerformanceAnalysisService, PerformanceTestingExecutor

router = APIRouter()


class IngestLogsRequest(BaseModel):
    source_name: str = Field(default="application", min_length=1, max_length=255)
    source_type: str = Field(default="application", min_length=1, max_length=64)
    entries: List[Any] = Field(..., min_length=1, max_length=2000)


class LogEntryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: str
    source_name: str
    source_type: str
    occurred_at: datetime
    ingested_at: datetime
    severity: str
    service_name: str
    request_id: Optional[str] = None
    category: str
    signature_hash: str
    normalized_signature: str
    message: str
    exception_type: Optional[str] = None
    stack_trace_excerpt: Optional[str] = None
    confidence: float


class StartPerformanceTestRequest(BaseModel):
    target_type: str = Field(default="registered_website", pattern="^(registered_website|internal_health)$")
    website_id: Optional[str] = None
    total_requests: int = Field(default=10, ge=1, le=200)
    concurrency: int = Field(default=2, ge=1, le=10)
    timeout_seconds: float = Field(default=5.0, gt=0.0, le=30.0)
    max_duration_seconds: float = Field(default=15.0, gt=0.0, le=60.0)


class PerformanceTestRunResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: str
    website_id: Optional[str] = None
    target_url: str
    target_type: str
    status: str
    total_requests: int
    concurrency: int
    timeout_seconds: float
    max_duration_seconds: float
    completed_requests: int
    failed_requests: int
    error_rate: float
    throughput_rps: float
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    findings: List[Dict[str, Any]]
    error_message: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    created_at: datetime


def _handle_exc(exc: Exception) -> HTTPException:
    if isinstance(exc, AuthorizationError):
        return HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))
    if isinstance(exc, EntityNotFoundError):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    if isinstance(exc, PersistenceValidationError):
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    return HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Log/performance operation failed.")


def _get_perf_executor(request: Request) -> PerformanceTestingExecutor:
    ex = getattr(request.app.state, "perf_executor", None)
    if ex is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Performance executor not initialized.")
    return ex


def _get_collector(request: Request, settings: BackendSettings) -> MetricsCollector:
    return getattr(request.app.state, "metrics_collector", None) or MetricsCollector(
        slow_request_ms=settings.monitoring_slow_request_ms
    )


@router.post("/projects/{project_id}/logs/ingest", status_code=status.HTTP_201_CREATED, summary="Ingest & Normalize Project Logs")
def ingest_project_logs(
    project_id: str,
    payload: IngestLogsRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: BackendSettings = Depends(get_app_settings),
) -> Dict[str, Any]:
    try:
        return LogIntelligenceService(db, settings).ingest_logs(
            user=current_user,
            project_id=project_id,
            entries=payload.entries,
            source_name=payload.source_name,
            source_type=payload.source_type,
        )
    except Exception as exc:
        raise _handle_exc(exc) from exc


@router.get("/projects/{project_id}/logs", status_code=status.HTTP_200_OK, summary="Search & Filter Project Logs")
def search_project_logs(
    project_id: str,
    severity: Optional[str] = Query(default=None),
    category: Optional[str] = Query(default=None),
    service_name: Optional[str] = Query(default=None),
    request_id: Optional[str] = Query(default=None),
    query: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: BackendSettings = Depends(get_app_settings),
) -> Dict[str, Any]:
    try:
        rows, total = LogIntelligenceService(db, settings).search_logs(
            user=current_user,
            project_id=project_id,
            severity=severity,
            category=category,
            service_name=service_name,
            request_id=request_id,
            query=query,
            limit=limit,
            offset=offset,
        )
        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "items": [LogEntryResponse.model_validate(r).model_dump(mode="json") for r in rows],
        }
    except Exception as exc:
        raise _handle_exc(exc) from exc


@router.get("/projects/{project_id}/logs/error-groups", status_code=status.HTTP_200_OK, summary="Get Grouped & Classified Log Errors")
def get_project_error_groups(
    project_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: BackendSettings = Depends(get_app_settings),
) -> List[Dict[str, Any]]:
    try:
        return LogIntelligenceService(db, settings).get_error_groups(current_user, project_id)
    except Exception as exc:
        raise _handle_exc(exc) from exc


@router.get("/projects/{project_id}/logs/anomalies", status_code=status.HTTP_200_OK, summary="Detect Log Anomalies & Error Spikes")
def get_project_log_anomalies(
    project_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: BackendSettings = Depends(get_app_settings),
) -> Dict[str, Any]:
    try:
        return LogIntelligenceService(db, settings).detect_anomalies(current_user, project_id)
    except Exception as exc:
        raise _handle_exc(exc) from exc


@router.get("/projects/{project_id}/performance/analysis", status_code=status.HTTP_200_OK, summary="Analyze API, DB & Task Performance")
def get_project_performance_analysis(
    project_id: str,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: BackendSettings = Depends(get_app_settings),
) -> Dict[str, Any]:
    try:
        return PerformanceAnalysisService(
            session=db,
            settings=settings,
            collector=_get_collector(request, settings),
            app_state=request.app.state,
        ).analyze_performance(current_user, project_id)
    except Exception as exc:
        raise _handle_exc(exc) from exc


@router.post("/projects/{project_id}/performance/tests", response_model=PerformanceTestRunResponse, status_code=status.HTTP_202_ACCEPTED, summary="Start Authorized Performance Test")
def start_project_performance_test(
    project_id: str,
    payload: StartPerformanceTestRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: BackendSettings = Depends(get_app_settings),
    executor: PerformanceTestingExecutor = Depends(_get_perf_executor),
) -> PerformanceTestRunResponse:
    try:
        run = PerformanceAnalysisService(
            session=db,
            settings=settings,
            collector=_get_collector(request, settings),
            app_state=request.app.state,
        ).start_performance_test(
            user=current_user,
            project_id=project_id,
            executor=executor,
            db_manager=request.app.state.db_manager,
            target_type=payload.target_type,
            website_id=payload.website_id,
            total_requests=payload.total_requests,
            concurrency=payload.concurrency,
            timeout_seconds=payload.timeout_seconds,
            max_duration_seconds=payload.max_duration_seconds,
        )
        return PerformanceTestRunResponse.model_validate(run)
    except Exception as exc:
        raise _handle_exc(exc) from exc


@router.get("/projects/{project_id}/performance/tests", response_model=List[PerformanceTestRunResponse], status_code=status.HTTP_200_OK, summary="List Performance Test Runs")
def list_project_performance_tests(
    project_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: BackendSettings = Depends(get_app_settings),
) -> List[PerformanceTestRunResponse]:
    try:
        runs = PerformanceAnalysisService(db, settings).list_performance_tests(current_user, project_id)
        return [PerformanceTestRunResponse.model_validate(r) for r in runs]
    except Exception as exc:
        raise _handle_exc(exc) from exc


@router.get("/projects/{project_id}/performance/tests/{test_id}", response_model=PerformanceTestRunResponse, status_code=status.HTTP_200_OK, summary="Get Performance Test Result")
def get_project_performance_test(
    project_id: str,
    test_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: BackendSettings = Depends(get_app_settings),
) -> PerformanceTestRunResponse:
    try:
        run = PerformanceAnalysisService(db, settings).get_performance_test(current_user, project_id, test_id)
        return PerformanceTestRunResponse.model_validate(run)
    except Exception as exc:
        raise _handle_exc(exc) from exc


@router.get("/projects/{project_id}/diagnostics/correlated", status_code=status.HTTP_200_OK, summary="Get Correlated Logs, Incidents & Performance Diagnostics")
def get_correlated_project_diagnostics(
    project_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: BackendSettings = Depends(get_app_settings),
) -> Dict[str, Any]:
    try:
        return LogIntelligenceService(db, settings).get_correlated_diagnostics(current_user, project_id)
    except Exception as exc:
        raise _handle_exc(exc) from exc
