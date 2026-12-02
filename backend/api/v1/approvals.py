"""approvals.py - Human Approval & Controlled Action Execution Endpoints.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.4)
"""

from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from agents.workspace.patcher import PatchApplicationError
from agents.workspace.workspace import UnauthorizedWorkspaceAccessError

from ...db.exceptions import EntityNotFoundError, PersistenceValidationError
from ...db.models import ApprovalRequest, EngineeringTask, User
from ...db.services.auth_service import AuthorizationService
from ...dependencies import get_db
from ...schemas.workflow import ApprovalDecisionRequest, ApprovalResponse
from ...security.dependencies import get_authorization_service, get_current_user
from ...security.exceptions import AuthorizationError
from ...security.rbac import Permission
from ...workflows.approval_execution_service import (
    ApprovalConflictError,
    ApprovalExecutionService,
)

router = APIRouter()


def _get_approval_exec_service(db: Session = Depends(get_db)) -> ApprovalExecutionService:
    return ApprovalExecutionService(db)


@router.get(
    "/projects/{project_id}/approvals",
    response_model=List[ApprovalResponse],
    status_code=status.HTTP_200_OK,
    summary="List Project Approval Requests",
)
def list_project_approvals(
    project_id: str,
    approval_status: Optional[str] = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    authz: AuthorizationService = Depends(get_authorization_service),
    db: Session = Depends(get_db),
) -> List[ApprovalResponse]:
    try:
        authz.verify_project_access(current_user, project_id, Permission.PROJECT_READ)
        stmt = (
            select(ApprovalRequest)
            .join(EngineeringTask, ApprovalRequest.task_id == EngineeringTask.id)
            .where(EngineeringTask.project_id == project_id)
        )
        if approval_status is not None:
            stmt = stmt.where(ApprovalRequest.approval_status == approval_status)
        stmt = stmt.order_by(ApprovalRequest.requested_at.desc()).offset(offset).limit(limit)
        approvals = list(db.scalars(stmt).all())
        return [ApprovalResponse.model_validate(a) for a in approvals]
    except AuthorizationError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except EntityNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/approvals/{approval_id}",
    response_model=ApprovalResponse,
    status_code=status.HTTP_200_OK,
    summary="Get Approval Request Details",
)
def get_approval(
    approval_id: str,
    current_user: User = Depends(get_current_user),
    authz: AuthorizationService = Depends(get_authorization_service),
) -> ApprovalResponse:
    try:
        approval = authz.verify_approval_access(current_user, approval_id, Permission.PROJECT_READ)
        return ApprovalResponse.model_validate(approval)
    except AuthorizationError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc


@router.post(
    "/approvals/{approval_id}/decision",
    response_model=ApprovalResponse,
    status_code=status.HTTP_200_OK,
    summary="Approve or Reject Pending Request",
)
def decide_approval(
    approval_id: str,
    payload: ApprovalDecisionRequest,
    current_user: User = Depends(get_current_user),
    service: ApprovalExecutionService = Depends(_get_approval_exec_service),
) -> ApprovalResponse:
    try:
        updated = service.decide_approval(
            user=current_user,
            approval_id=approval_id,
            decision=payload.decision,
        )
        return ApprovalResponse.model_validate(updated)
    except AuthorizationError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except ApprovalConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except PersistenceValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post(
    "/approvals/{approval_id}/execute",
    response_model=ApprovalResponse,
    status_code=status.HTTP_200_OK,
    summary="Execute Approved Workspace Action",
)
def execute_approval(
    approval_id: str,
    current_user: User = Depends(get_current_user),
    service: ApprovalExecutionService = Depends(_get_approval_exec_service),
) -> ApprovalResponse:
    try:
        executed = service.execute_approved_action(user=current_user, approval_id=approval_id)
        return ApprovalResponse.model_validate(executed)
    except AuthorizationError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except UnauthorizedWorkspaceAccessError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except ApprovalConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except (PersistenceValidationError, PatchApplicationError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post(
    "/approvals/{approval_id}/rollback",
    response_model=ApprovalResponse,
    status_code=status.HTTP_200_OK,
    summary="Rollback Executed Workspace Action",
)
def rollback_approval(
    approval_id: str,
    current_user: User = Depends(get_current_user),
    service: ApprovalExecutionService = Depends(_get_approval_exec_service),
) -> ApprovalResponse:
    try:
        rolled_back = service.rollback_executed_action(user=current_user, approval_id=approval_id)
        return ApprovalResponse.model_validate(rolled_back)
    except AuthorizationError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except UnauthorizedWorkspaceAccessError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except ApprovalConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except PersistenceValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
