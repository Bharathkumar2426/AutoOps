"""memberships.py - Project Membership & Access-Control Endpoints.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.3)
"""

from typing import List
from fastapi import APIRouter, Depends, HTTPException, status

from ...db.exceptions import EntityNotFoundError
from ...db.models import User
from ...db.services.auth_service import AuthorizationService
from ...schemas.auth import ProjectMemberAssignRequest, ProjectMemberResponse
from ...security.dependencies import get_authorization_service, get_current_user
from ...security.exceptions import AuthorizationError

router = APIRouter(prefix="/projects")


@router.get(
    "/{project_id}/members",
    response_model=List[ProjectMemberResponse],
    status_code=status.HTTP_200_OK,
    summary="List Project Members",
    description="Lists authorized members and their roles for a project.",
)
def list_project_members(
    project_id: str,
    current_user: User = Depends(get_current_user),
    authz: AuthorizationService = Depends(get_authorization_service),
) -> List[ProjectMemberResponse]:
    try:
        members = authz.list_project_members(actor=current_user, project_id=project_id)
        return [ProjectMemberResponse.model_validate(m) for m in members]
    except AuthorizationError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except EntityNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post(
    "/{project_id}/members",
    response_model=ProjectMemberResponse,
    status_code=status.HTTP_200_OK,
    summary="Assign Project Member",
    description="Adds or updates a user's project-level role (requires Project Owner or Admin).",
)
def assign_project_member(
    project_id: str,
    payload: ProjectMemberAssignRequest,
    current_user: User = Depends(get_current_user),
    authz: AuthorizationService = Depends(get_authorization_service),
) -> ProjectMemberResponse:
    try:
        member = authz.add_or_update_project_member(
            actor=current_user,
            project_id=project_id,
            target_user_id=payload.user_id,
            role=payload.role.value,
        )
        return ProjectMemberResponse.model_validate(member)
    except AuthorizationError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except EntityNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.delete(
    "/{project_id}/members/{user_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Remove Project Member",
    description="Removes a user from a project (requires Project Owner or Admin).",
)
def remove_project_member(
    project_id: str,
    user_id: str,
    current_user: User = Depends(get_current_user),
    authz: AuthorizationService = Depends(get_authorization_service),
) -> None:
    try:
        authz.remove_project_member(
            actor=current_user,
            project_id=project_id,
            target_user_id=user_id,
        )
    except AuthorizationError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except EntityNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
