"""intelligence.py - Operational ML, DL, NLP & Model Lifecycle Endpoints.

AutoOps AI - Phase 12: Product Integration & Hardening (Subphases 12.2 & 12.3)
"""

from typing import Any, Dict, List, Literal, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ...db.exceptions import EntityNotFoundError
from ...db.models import User
from ...db.repositories import EvaluationRunRepository
from ...db.services.auth_service import AuthorizationService
from ...dependencies import get_db
from ...schemas.workflow import EvaluationRunResponse
from ...security.dependencies import (
    get_authorization_service,
    get_current_user,
    require_platform_permission,
)
from ...security.exceptions import AuthorizationError
from ...security.rbac import Permission
from ...workflows.intelligence_service import (
    OperationalIntelligenceService,
    get_shared_intelligence_service,
)
from ...workflows.mlops_service import (
    MLOpsQualityThresholds,
    compare_model_evaluations,
    run_and_persist_model_evaluation,
)

router = APIRouter()


class LogIntelligenceRequest(BaseModel):
    log_lines: List[str] = Field(..., min_length=1, max_length=200)
    classifier_model: Literal["naive_bayes", "mlp", "lstm"] = Field(default="naive_bayes")
    include_anomaly_detection: bool = Field(default=True)
    confidence_threshold: float = Field(default=0.45, ge=0.0, le=1.0)


class ModelReloadRequest(BaseModel):
    version: Optional[str] = Field(default=None, min_length=1, max_length=64)


class ModelEvaluationCase(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    expected_label: Optional[str] = Field(default=None, max_length=64)


class ModelEvaluationRequest(BaseModel):
    dataset_ref: str = Field(default="custom-evaluation-set", min_length=1, max_length=128)
    confidence_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    cases: List[ModelEvaluationCase] = Field(..., min_length=1, max_length=500)


@router.get(
    "/intelligence/models/health",
    status_code=status.HTTP_200_OK,
    summary="ML/DL Model Readiness Check",
    description="Reports availability of registered ML/DL log classification and anomaly detection artifacts.",
)
def get_intelligence_models_health(
    _current_user: User = Depends(get_current_user),
    service: OperationalIntelligenceService = Depends(get_shared_intelligence_service),
) -> Dict[str, Any]:
    return service.get_models_health()


@router.get(
    "/intelligence/models",
    status_code=status.HTTP_200_OK,
    summary="List Registered Models & Lifecycle State",
)
def list_registered_models(
    _current_user: User = Depends(get_current_user),
    service: OperationalIntelligenceService = Depends(get_shared_intelligence_service),
) -> List[Dict[str, Any]]:
    return service.list_models()


@router.get(
    "/intelligence/models/{model_id}",
    status_code=status.HTTP_200_OK,
    summary="Get Registered Model Lifecycle Detail",
)
def get_registered_model_detail(
    model_id: str,
    _current_user: User = Depends(get_current_user),
    service: OperationalIntelligenceService = Depends(get_shared_intelligence_service),
) -> Dict[str, Any]:
    try:
        return service.get_model_detail(model_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/intelligence/models/{model_id}/versions",
    status_code=status.HTTP_200_OK,
    summary="List Registered Model Versions & History",
)
def get_registered_model_versions(
    model_id: str,
    _current_user: User = Depends(get_current_user),
    service: OperationalIntelligenceService = Depends(get_shared_intelligence_service),
) -> Dict[str, Any]:
    try:
        return service.get_model_versions(model_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/intelligence/models/{model_id}/evaluation",
    status_code=status.HTTP_200_OK,
    summary="Get Model Evaluation Metadata",
)
def get_registered_model_evaluation(
    model_id: str,
    _current_user: User = Depends(get_current_user),
    service: OperationalIntelligenceService = Depends(get_shared_intelligence_service),
) -> Dict[str, Any]:
    try:
        return service.get_model_evaluation(model_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post(
    "/intelligence/models/{model_id}/reload",
    status_code=status.HTTP_200_OK,
    summary="Controlled Model Reload / Version Activation",
)
def reload_registered_model(
    model_id: str,
    payload: Optional[ModelReloadRequest] = None,
    current_user: User = Depends(require_platform_permission(Permission.MANAGE_SETTINGS)),
    service: OperationalIntelligenceService = Depends(get_shared_intelligence_service),
) -> Dict[str, Any]:
    try:
        version = payload.version if payload is not None else None
        return service.reload_model(model_id=model_id, version=version, actor=current_user.id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model reload failed safely; existing active model preserved: {type(exc).__name__}",
        ) from exc


@router.post(
    "/intelligence/models/{model_id}/unload",
    status_code=status.HTTP_200_OK,
    summary="Unload Cached Model From Memory",
)
def unload_registered_model(
    model_id: str,
    current_user: User = Depends(require_platform_permission(Permission.MANAGE_SETTINGS)),
    service: OperationalIntelligenceService = Depends(get_shared_intelligence_service),
) -> Dict[str, Any]:
    try:
        return service.unload_model(model_id=model_id, actor=current_user.id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/intelligence/models/{model_id}/metrics",
    status_code=status.HTTP_200_OK,
    summary="Get Bounded Runtime Inference Metrics",
)
def get_registered_model_metrics(
    model_id: str,
    _current_user: User = Depends(get_current_user),
    service: OperationalIntelligenceService = Depends(get_shared_intelligence_service),
) -> Dict[str, Any]:
    try:
        return service.get_model_metrics(model_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/intelligence/models/{model_id}/quality",
    status_code=status.HTTP_200_OK,
    summary="Assess Model Operational Quality & Degradation",
)
def get_registered_model_quality(
    model_id: str,
    project_id: Optional[str] = Query(default=None),
    max_failure_rate: float = Query(default=0.10, ge=0.0, le=1.0),
    max_low_confidence_rate: float = Query(default=0.50, ge=0.0, le=1.0),
    max_p95_latency_ms: float = Query(default=500.0, ge=1.0),
    max_evaluation_metric_drop: float = Query(default=0.05, ge=0.0, le=1.0),
    current_user: User = Depends(get_current_user),
    authz: AuthorizationService = Depends(get_authorization_service),
    db: Session = Depends(get_db),
    service: OperationalIntelligenceService = Depends(get_shared_intelligence_service),
) -> Dict[str, Any]:
    history: Optional[List[Dict[str, Any]]] = None
    if project_id:
        try:
            authz.verify_project_access(current_user, project_id, Permission.REPORT_VIEW)
        except AuthorizationError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        except EntityNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        runs = EvaluationRunRepository(db).list_by_project(
            project_id=project_id,
            dataset_id=f"model-eval:{model_id.strip().lower()}",
            limit=10,
        )
        history = [EvaluationRunResponse.model_validate(r).model_dump() for r in runs]

    thresholds = MLOpsQualityThresholds(
        max_failure_rate=max_failure_rate,
        max_low_confidence_rate=max_low_confidence_rate,
        max_p95_latency_ms=max_p95_latency_ms,
        max_evaluation_metric_drop=max_evaluation_metric_drop,
    )
    try:
        return service.get_model_quality(model_id=model_id, evaluation_history=history, thresholds=thresholds)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post(
    "/projects/{project_id}/intelligence/models/{model_id}/evaluate",
    status_code=status.HTTP_201_CREATED,
    summary="Evaluate & Persist Model Quality Run",
)
def evaluate_project_model(
    project_id: str,
    model_id: str,
    payload: ModelEvaluationRequest,
    current_user: User = Depends(get_current_user),
    authz: AuthorizationService = Depends(get_authorization_service),
    db: Session = Depends(get_db),
    service: OperationalIntelligenceService = Depends(get_shared_intelligence_service),
) -> Dict[str, Any]:
    try:
        authz.verify_project_access(current_user, project_id, Permission.AGENT_RUN_EXECUTE)
    except AuthorizationError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except EntityNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    try:
        return run_and_persist_model_evaluation(
            db=db,
            intelligence_service=service,
            project_id=project_id,
            user_id=current_user.id,
            model_id=model_id,
            cases=[c.model_dump() for c in payload.cases],
            dataset_ref=payload.dataset_ref,
            confidence_threshold=payload.confidence_threshold,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@router.get(
    "/projects/{project_id}/intelligence/models/{model_id}/evaluations",
    response_model=List[EvaluationRunResponse],
    status_code=status.HTTP_200_OK,
    summary="List Persisted Model Evaluation History",
)
def list_project_model_evaluations(
    project_id: str,
    model_id: str,
    limit: int = Query(default=25, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    authz: AuthorizationService = Depends(get_authorization_service),
    db: Session = Depends(get_db),
) -> List[EvaluationRunResponse]:
    try:
        authz.verify_project_access(current_user, project_id, Permission.REPORT_VIEW)
    except AuthorizationError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except EntityNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    runs = EvaluationRunRepository(db).list_by_project(
        project_id=project_id,
        dataset_id=f"model-eval:{model_id.strip().lower()}",
        limit=limit,
        offset=offset,
    )
    return [EvaluationRunResponse.model_validate(r) for r in runs]


@router.get(
    "/projects/{project_id}/intelligence/models/{model_id}/evaluations/compare",
    status_code=status.HTTP_200_OK,
    summary="Compare Two Persisted Model Evaluations",
)
def compare_project_model_evaluations(
    project_id: str,
    model_id: str,
    baseline_id: str = Query(...),
    candidate_id: str = Query(...),
    current_user: User = Depends(get_current_user),
    authz: AuthorizationService = Depends(get_authorization_service),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    try:
        authz.verify_project_access(current_user, project_id, Permission.REPORT_VIEW)
    except AuthorizationError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except EntityNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    repo = EvaluationRunRepository(db)
    base = repo.get_by_id(baseline_id)
    cand = repo.get_by_id(candidate_id)
    if (
        base is None
        or cand is None
        or base.project_id != project_id
        or cand.project_id != project_id
        or base.dataset_id != f"model-eval:{model_id.strip().lower()}"
        or cand.dataset_id != f"model-eval:{model_id.strip().lower()}"
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="One or both model evaluation runs were not found in this project.",
        )

    return compare_model_evaluations(
        EvaluationRunResponse.model_validate(base).model_dump(),
        EvaluationRunResponse.model_validate(cand).model_dump(),
    )


@router.post(
    "/projects/{project_id}/intelligence/analyze-logs",
    status_code=status.HTTP_200_OK,
    summary="Analyze Operational Logs via ML/DL/NLP",
    description=(
        "Parses log lines, applies deterministic rule-based NLP triage, runs ML/DL "
        "classification (Naive Bayes, MLP, or LSTM), and optionally computes "
        "Autoencoder anomaly scores for an authorized project."
    ),
)
def analyze_project_logs(
    project_id: str,
    payload: LogIntelligenceRequest,
    current_user: User = Depends(get_current_user),
    authz: AuthorizationService = Depends(get_authorization_service),
    service: OperationalIntelligenceService = Depends(get_shared_intelligence_service),
) -> Dict[str, Any]:
    try:
        authz.verify_project_access(current_user, project_id, Permission.PROJECT_READ)
    except AuthorizationError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except EntityNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    cleaned_lines = [line for line in payload.log_lines if isinstance(line, str) and line.strip()]
    if not cleaned_lines:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one non-empty log line is required.",
        )

    try:
        return service.analyze_logs(
            log_lines=cleaned_lines,
            classifier_model=payload.classifier_model,
            include_anomaly_detection=payload.include_anomaly_detection,
            confidence_threshold=payload.confidence_threshold,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
