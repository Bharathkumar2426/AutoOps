"""github.py - Secure GitHub Connection, Discovery & Repository Ingestion Endpoints.

AutoOps AI - Phase 13: Product & Feature Expansion (Subphase 13.1)
"""

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from ...config import BackendSettings
from ...db.exceptions import EntityNotFoundError, PersistenceValidationError
from ...db.models import RepositoryFileIndex, User
from ...dependencies import get_app_settings, get_db
from ...security.dependencies import get_current_user
from ...security.exceptions import AuthorizationError
from ...workflows.github_client import (
    GitHubAuthError,
    GitHubClientError,
    GitHubNotFoundError,
    GitHubPermissionError,
    GitHubRateLimitError,
    GitHubTransientError,
)
from ...workflows.github_ingestion_service import (
    DuplicateIngestionError,
    GitHubRepositoryService,
)

router = APIRouter()


class GitHubConnectRequest(BaseModel):
    access_token: str = Field(..., min_length=10, max_length=512)
    auth_type: Literal["fine_grained_pat", "pat", "oauth"] = Field(default="fine_grained_pat")


class ConnectProjectRepositoryRequest(BaseModel):
    full_name: str = Field(..., min_length=3, max_length=255)
    branch: Optional[str] = Field(default=None, min_length=1, max_length=120)


class IngestRepositoryRequest(BaseModel):
    branch: Optional[str] = Field(default=None, min_length=1, max_length=120)
    force_reindex: bool = Field(default=False)


class ConnectedRepositoryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: str
    connection_id: Optional[str] = None
    github_repo_id: int
    full_name: str
    owner: str
    name: str
    default_branch: str
    selected_branch: str
    is_private: bool
    html_url: Optional[str] = None
    description: Optional[str] = None
    ingestion_status: str
    last_commit_sha: Optional[str] = None
    last_indexed_at: Optional[datetime] = None
    indexed_files_count: int
    indexed_chunks_count: int
    skipped_files_count: int
    total_bytes_indexed: int
    last_error: Optional[str] = None
    repo_metadata: Dict[str, Any]
    created_at: datetime
    updated_at: datetime


class RepositoryFileIndexResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    repository_id: str
    file_path: str
    branch: str
    blob_sha: str
    commit_sha: str
    file_size_bytes: int
    chunk_count: int
    indexed_at: datetime


def _get_github_service(
    db: Session = Depends(get_db),
    settings: BackendSettings = Depends(get_app_settings),
) -> GitHubRepositoryService:
    return GitHubRepositoryService(session=db, settings=settings)


def _handle_github_exc(exc: Exception) -> HTTPException:
    if isinstance(exc, AuthorizationError):
        return HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))
    if isinstance(exc, EntityNotFoundError):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    if isinstance(exc, PersistenceValidationError):
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    if isinstance(exc, DuplicateIngestionError):
        return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    if isinstance(exc, GitHubAuthError):
        return HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc))
    if isinstance(exc, GitHubPermissionError):
        return HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))
    if isinstance(exc, GitHubRateLimitError):
        headers = {"Retry-After": str(exc.retry_after)} if exc.retry_after else None
        return HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc), headers=headers)
    if isinstance(exc, GitHubNotFoundError):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    if isinstance(exc, GitHubTransientError):
        return HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    if isinstance(exc, GitHubClientError):
        return HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc))
    return HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Unexpected GitHub integration error.")


@router.post(
    "/github/connect",
    status_code=status.HTTP_200_OK,
    summary="Connect GitHub Account",
)
def connect_github_account(
    payload: GitHubConnectRequest,
    current_user: User = Depends(get_current_user),
    service: GitHubRepositoryService = Depends(_get_github_service),
) -> Dict[str, Any]:
    try:
        conn = service.connect_github(
            user=current_user,
            access_token=payload.access_token,
            auth_type=payload.auth_type,
        )
        return {
            "connected": True,
            "connection": {
                "id": conn.id,
                "github_user_id": conn.github_user_id,
                "github_login": conn.github_login,
                "auth_type": conn.auth_type,
                "token_hint": conn.token_hint,
                "scopes": conn.scopes,
                "status": conn.status,
                "connected_at": conn.connected_at,
                "last_verified_at": conn.last_verified_at,
            },
        }
    except Exception as exc:
        raise _handle_github_exc(exc) from exc


@router.get(
    "/github/connection",
    status_code=status.HTTP_200_OK,
    summary="Get GitHub Connection Status",
)
def get_github_connection_status(
    current_user: User = Depends(get_current_user),
    service: GitHubRepositoryService = Depends(_get_github_service),
) -> Dict[str, Any]:
    return service.get_connection_status(current_user)


@router.delete(
    "/github/connection",
    status_code=status.HTTP_200_OK,
    summary="Disconnect GitHub Account",
)
def disconnect_github_account(
    current_user: User = Depends(get_current_user),
    service: GitHubRepositoryService = Depends(_get_github_service),
) -> Dict[str, Any]:
    return service.disconnect_github(current_user)


@router.get(
    "/github/repositories",
    status_code=status.HTTP_200_OK,
    summary="List Accessible GitHub Repositories",
)
def list_github_repositories(
    page: int = Query(default=1, ge=1, le=50),
    per_page: int = Query(default=30, ge=1, le=100),
    search: Optional[str] = Query(default=None, max_length=120),
    current_user: User = Depends(get_current_user),
    service: GitHubRepositoryService = Depends(_get_github_service),
) -> List[Dict[str, Any]]:
    try:
        return service.list_accessible_repositories(
            user=current_user,
            page=page,
            per_page=per_page,
            search=search,
        )
    except Exception as exc:
        raise _handle_github_exc(exc) from exc


@router.get(
    "/github/repositories/{owner}/{repo}/branches",
    status_code=status.HTTP_200_OK,
    summary="List GitHub Repository Branches",
)
def list_github_repository_branches(
    owner: str,
    repo: str,
    current_user: User = Depends(get_current_user),
    service: GitHubRepositoryService = Depends(_get_github_service),
) -> List[Dict[str, Any]]:
    try:
        return service.list_repository_branches(user=current_user, owner=owner, repo=repo)
    except Exception as exc:
        raise _handle_github_exc(exc) from exc


@router.post(
    "/projects/{project_id}/repositories",
    response_model=ConnectedRepositoryResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Associate GitHub Repository with Project",
)
def connect_project_repository(
    project_id: str,
    payload: ConnectProjectRepositoryRequest,
    current_user: User = Depends(get_current_user),
    service: GitHubRepositoryService = Depends(_get_github_service),
) -> ConnectedRepositoryResponse:
    try:
        repo_obj = service.connect_repository_to_project(
            user=current_user,
            project_id=project_id,
            full_name=payload.full_name,
            branch=payload.branch,
        )
        return ConnectedRepositoryResponse.model_validate(repo_obj)
    except Exception as exc:
        raise _handle_github_exc(exc) from exc


@router.get(
    "/projects/{project_id}/repositories",
    response_model=List[ConnectedRepositoryResponse],
    status_code=status.HTTP_200_OK,
    summary="List Project Connected Repositories",
)
def list_project_repositories(
    project_id: str,
    current_user: User = Depends(get_current_user),
    service: GitHubRepositoryService = Depends(_get_github_service),
) -> List[ConnectedRepositoryResponse]:
    try:
        repos = service.list_project_repositories(user=current_user, project_id=project_id)
        return [ConnectedRepositoryResponse.model_validate(r) for r in repos]
    except Exception as exc:
        raise _handle_github_exc(exc) from exc


@router.get(
    "/projects/{project_id}/repositories/{repository_id}",
    response_model=ConnectedRepositoryResponse,
    status_code=status.HTTP_200_OK,
    summary="Get Connected Repository Details",
)
def get_project_repository(
    project_id: str,
    repository_id: str,
    current_user: User = Depends(get_current_user),
    service: GitHubRepositoryService = Depends(_get_github_service),
) -> ConnectedRepositoryResponse:
    try:
        repo_obj = service.get_project_repository(
            user=current_user,
            project_id=project_id,
            repository_id=repository_id,
        )
        return ConnectedRepositoryResponse.model_validate(repo_obj)
    except Exception as exc:
        raise _handle_github_exc(exc) from exc


@router.post(
    "/projects/{project_id}/repositories/{repository_id}/ingest",
    response_model=ConnectedRepositoryResponse,
    status_code=status.HTTP_200_OK,
    summary="Ingest & Index Connected GitHub Repository",
)
def ingest_project_repository(
    project_id: str,
    repository_id: str,
    payload: Optional[IngestRepositoryRequest] = None,
    current_user: User = Depends(get_current_user),
    service: GitHubRepositoryService = Depends(_get_github_service),
) -> ConnectedRepositoryResponse:
    try:
        branch = payload.branch if payload is not None else None
        force_reindex = payload.force_reindex if payload is not None else False
        repo_obj = service.ingest_repository(
            user=current_user,
            project_id=project_id,
            repository_id=repository_id,
            branch=branch,
            force_reindex=force_reindex,
        )
        return ConnectedRepositoryResponse.model_validate(repo_obj)
    except Exception as exc:
        raise _handle_github_exc(exc) from exc


@router.get(
    "/projects/{project_id}/repositories/{repository_id}/files",
    response_model=List[RepositoryFileIndexResponse],
    status_code=status.HTTP_200_OK,
    summary="List Indexed Repository Files",
)
def list_indexed_repository_files(
    project_id: str,
    repository_id: str,
    current_user: User = Depends(get_current_user),
    service: GitHubRepositoryService = Depends(_get_github_service),
    db: Session = Depends(get_db),
) -> List[RepositoryFileIndexResponse]:
    try:
        repo_obj = service.get_project_repository(
            user=current_user,
            project_id=project_id,
            repository_id=repository_id,
        )
        rows = list(
            db.scalars(
                select(RepositoryFileIndex)
                .where(RepositoryFileIndex.repository_id == repo_obj.id)
                .order_by(RepositoryFileIndex.file_path.asc())
            ).all()
        )
        return [RepositoryFileIndexResponse.model_validate(r) for r in rows]
    except Exception as exc:
        raise _handle_github_exc(exc) from exc
