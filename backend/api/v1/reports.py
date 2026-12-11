"""reports.py - Investigation Reports & Evidence Retrieval Endpoints.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.4)
"""

from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from ...db.exceptions import EntityNotFoundError
from ...db.models import InvestigationReport, User
from ...db.services.auth_service import AuthorizationService
from ...db.services.platform_service import EngineeringPersistenceService
from ...dependencies import get_db, get_persistence_service
from ...schemas.workflow import InvestigationReportResponse
from ...security.dependencies import get_authorization_service, get_current_user
from ...security.exceptions import AuthorizationError
from ...security.rbac import Permission
from ...workflows.autonomous_rca_service import AutonomousRCAService

router = APIRouter()


@router.get(
    "/projects/{project_id}/investigations/autonomous-summary",
    status_code=status.HTTP_200_OK,
    summary="Get Project Autonomous RCA & Latest Investigation Summary",
)
def get_project_autonomous_rca_summary(
    project_id: str,
    current_user: User = Depends(get_current_user),
    authz: AuthorizationService = Depends(get_authorization_service),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    try:
        authz.verify_project_access(current_user, project_id, Permission.REPORT_VIEW)
        latest_report = db.scalars(
            select(InvestigationReport)
            .where(InvestigationReport.project_id == project_id)
            .order_by(InvestigationReport.created_at.desc())
            .limit(1)
        ).first()
        rca = AutonomousRCAService(db).analyze(
            project_id=project_id,
            task_title="Project-wide autonomous diagnostic scan",
            task_description="Correlating logs, monitoring incidents, performance runs, and indexed evidence.",
            rag_evidence=[],
            limitations=[],
        )
        return {
            "project_id": project_id,
            "latest_report_id": latest_report.id if latest_report else None,
            "latest_report_title": latest_report.title if latest_report else None,
            "autonomous_rca": rca,
        }
    except AuthorizationError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc


@router.get(
    "/projects/{project_id}/reports",
    response_model=List[InvestigationReportResponse],
    status_code=status.HTTP_200_OK,
    summary="List Project Investigation Reports",
)
def list_project_reports(
    project_id: str,
    report_type: Optional[str] = Query(default=None),
    task_id: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    authz: AuthorizationService = Depends(get_authorization_service),
    db: Session = Depends(get_db),
) -> List[InvestigationReportResponse]:
    try:
        authz.verify_project_access(current_user, project_id, Permission.REPORT_VIEW)
        stmt = select(InvestigationReport).where(InvestigationReport.project_id == project_id)
        if report_type is not None:
            stmt = stmt.where(InvestigationReport.report_type == report_type)
        if task_id is not None:
            stmt = stmt.where(InvestigationReport.task_id == task_id)
        stmt = stmt.order_by(InvestigationReport.created_at.desc()).offset(offset).limit(limit)
        reports = list(db.scalars(stmt).all())
        return [InvestigationReportResponse.model_validate(r) for r in reports]
    except AuthorizationError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except EntityNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/tasks/{task_id}/reports",
    response_model=List[InvestigationReportResponse],
    status_code=status.HTTP_200_OK,
    summary="List Task Investigation Reports",
)
def list_task_reports(
    task_id: str,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    authz: AuthorizationService = Depends(get_authorization_service),
    persistence: EngineeringPersistenceService = Depends(get_persistence_service),
) -> List[InvestigationReportResponse]:
    try:
        authz.verify_task_access(current_user, task_id, Permission.REPORT_VIEW)
        reports = persistence.reports.list_by_task(task_id=task_id, limit=limit, offset=offset)
        return [InvestigationReportResponse.model_validate(r) for r in reports]
    except AuthorizationError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc


@router.get(
    "/reports/{report_id}",
    response_model=InvestigationReportResponse,
    status_code=status.HTTP_200_OK,
    summary="Get Investigation Report Details",
)
def get_report(
    report_id: str,
    current_user: User = Depends(get_current_user),
    authz: AuthorizationService = Depends(get_authorization_service),
) -> InvestigationReportResponse:
    try:
        report = authz.verify_report_access(current_user, report_id, Permission.REPORT_VIEW)
        return InvestigationReportResponse.model_validate(report)
    except AuthorizationError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
