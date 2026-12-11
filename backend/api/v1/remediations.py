"""remediations.py - Autonomous Code Remediation & Self-Healing API Endpoints.

AutoOps AI - Phase 13: Product & Feature Expansion (Subphase 13.6)
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from ...config import BackendSettings
from ...db.exceptions import EntityNotFoundError, PersistenceValidationError
from ...db.models import User
from ...dependencies import get_app_settings, get_db
from ...security.dependencies import get_current_user
from ...security.exceptions import AuthorizationError
from ...workflows.remediation_service import (
    AutonomousRemediationService,
    RemediationConflictError,
)

router = APIRouter()


class ProposeRemediationRequest(BaseModel):
    report_id: str
    target_file_path: Optional[str] = Field(default=None, max_length=1024)
    proposed_content: Optional[str] = None
    run_validation_tests: bool = True


class RemediationDecisionRequest(BaseModel):
    decision: str = Field(..., pattern="^(approve|reject|cancel)$")
    reason: Optional[str] = Field(default=None, max_length=1000)


class RemediationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: str
    task_id: str
    report_id: str
    approval_request_id: Optional[str] = None
    status: str
    target_file_path: str
    original_file_hash: str
    root_cause_summary: str
    proposed_fix_rationale: str
    expected_outcome: str
    risks_summary: str
    unified_diff: str
    validation_status: str
    validation_results: Dict[str, Any]
    execution_result: Dict[str, Any]
    rollback_result: Dict[str, Any]
    decision_reason: Optional[str] = None
    decided_at: Optional[datetime] = None
    applied_at: Optional[datetime] = None
    rolled_back_at: Optional[datetime] = None
    expires_at: Optional[datetime] = None
    created_at: datetime
    updated_at: datetime


def _handle_exc(exc: Exception) -> HTTPException:
    if isinstance(exc, AuthorizationError):
        return HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))
    if isinstance(exc, EntityNotFoundError):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    if isinstance(exc, RemediationConflictError):
        return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    if isinstance(exc, PersistenceValidationError):
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    return HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Remediation operation failed.")


@router.post(
    "/projects/{project_id}/remediations/propose",
    response_model=RemediationResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Generate & Validate Remediation Proposal from Investigation Report",
)
def propose_remediation(
    project_id: str,
    payload: ProposeRemediationRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: BackendSettings = Depends(get_app_settings),
) -> RemediationResponse:
    try:
        rem = AutonomousRemediationService(db, settings).propose_remediation(
            user=current_user,
            project_id=project_id,
            report_id=payload.report_id,
            target_file_path=payload.target_file_path,
            proposed_content=payload.proposed_content,
            run_validation_tests=payload.run_validation_tests,
        )
        return RemediationResponse.model_validate(rem)
    except Exception as exc:
        raise _handle_exc(exc) from exc


@router.get(
    "/projects/{project_id}/remediations",
    response_model=List[RemediationResponse],
    status_code=status.HTTP_200_OK,
    summary="List Project Remediation Requests",
)
def list_remediations(
    project_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: BackendSettings = Depends(get_app_settings),
) -> List[RemediationResponse]:
    try:
        items = AutonomousRemediationService(db, settings).list_remediations(current_user, project_id)
        return [RemediationResponse.model_validate(i) for i in items]
    except Exception as exc:
        raise _handle_exc(exc) from exc


@router.get(
    "/projects/{project_id}/remediations/{remediation_id}",
    response_model=RemediationResponse,
    status_code=status.HTTP_200_OK,
    summary="Get Remediation Request Details",
)
def get_remediation(
    project_id: str,
    remediation_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: BackendSettings = Depends(get_app_settings),
) -> RemediationResponse:
    try:
        rem = AutonomousRemediationService(db, settings).get_remediation(current_user, project_id, remediation_id)
        return RemediationResponse.model_validate(rem)
    except Exception as exc:
        raise _handle_exc(exc) from exc


@router.post(
    "/projects/{project_id}/remediations/{remediation_id}/decision",
    response_model=RemediationResponse,
    status_code=status.HTTP_200_OK,
    summary="Approve, Reject, or Cancel Remediation Proposal",
)
def decide_remediation(
    project_id: str,
    remediation_id: str,
    payload: RemediationDecisionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: BackendSettings = Depends(get_app_settings),
) -> RemediationResponse:
    try:
        rem = AutonomousRemediationService(db, settings).decide_remediation(
            user=current_user,
            project_id=project_id,
            remediation_id=remediation_id,
            decision=payload.decision,
            reason=payload.reason,
        )
        return RemediationResponse.model_validate(rem)
    except Exception as exc:
        raise _handle_exc(exc) from exc


@router.post(
    "/projects/{project_id}/remediations/{remediation_id}/apply",
    response_model=RemediationResponse,
    status_code=status.HTTP_200_OK,
    summary="Apply Approved Remediation Patch Safely",
)
def apply_remediation(
    project_id: str,
    remediation_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: BackendSettings = Depends(get_app_settings),
) -> RemediationResponse:
    try:
        rem = AutonomousRemediationService(db, settings).apply_remediation(current_user, project_id, remediation_id)
        return RemediationResponse.model_validate(rem)
    except Exception as exc:
        raise _handle_exc(exc) from exc


@router.post(
    "/projects/{project_id}/remediations/{remediation_id}/rollback",
    response_model=RemediationResponse,
    status_code=status.HTTP_200_OK,
    summary="Rollback Applied Remediation Patch",
)
def rollback_remediation(
    project_id: str,
    remediation_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: BackendSettings = Depends(get_app_settings),
) -> RemediationResponse:
    try:
        rem = AutonomousRemediationService(db, settings).rollback_remediation(current_user, project_id, remediation_id)
        return RemediationResponse.model_validate(rem)
    except Exception as exc:
        raise _handle_exc(exc) from exc
