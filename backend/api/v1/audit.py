"""audit.py - Project Audit Trail Endpoints.

AutoOps AI - Phase 9/10 Integration (Read-Only Audit History)
"""

from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from ...db.exceptions import EntityNotFoundError
from ...db.models import AuditEvent, User
from ...db.services.auth_service import AuthorizationService
from ...dependencies import get_db
from ...schemas.workflow import AuditEventResponse
from ...security.dependencies import get_authorization_service, get_current_user
from ...security.exceptions import AuthorizationError
from ...security.rbac import Permission

router = APIRouter()


@router.get(
    "/projects/{project_id}/audit-events",
    response_model=List[AuditEventResponse],
    status_code=status.HTTP_200_OK,
    summary="List Project Audit Events",
    description="Lists persisted audit trail events for an authorized project.",
)
def list_project_audit_events(
    project_id: str,
    action: Optional[str] = Query(default=None),
    resource_type: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    authz: AuthorizationService = Depends(get_authorization_service),
    db: Session = Depends(get_db),
) -> List[AuditEventResponse]:
    try:
        authz.verify_project_access(current_user, project_id, Permission.PROJECT_READ)
        stmt = select(AuditEvent).where(AuditEvent.project_id == project_id)
        if action is not None:
            stmt = stmt.where(AuditEvent.action == action)
        if resource_type is not None:
            stmt = stmt.where(AuditEvent.resource_type == resource_type)
        stmt = stmt.order_by(AuditEvent.timestamp.desc()).offset(offset).limit(limit)
        events = list(db.scalars(stmt).all())
        return [AuditEventResponse.model_validate(e) for e in events]
    except AuthorizationError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except EntityNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
