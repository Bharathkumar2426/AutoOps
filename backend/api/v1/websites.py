"""websites.py - Project-Scoped Website URL Registration, Discovery & Analysis Endpoints.

AutoOps AI - Phase 13: Product & Feature Expansion (Subphase 13.2)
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
from ...security.dependencies import get_current_user
from ...security.exceptions import AuthorizationError
from ...workflows.website_analysis_service import (
    DuplicateWebsiteAnalysisError,
    WebsiteAnalysisExecutor,
    WebsiteAnalysisService,
)
from ...workflows.website_security import SSRFBlockedError, URLValidationError

router = APIRouter()


class RegisterWebsiteRequest(BaseModel):
    url: str = Field(..., min_length=8, max_length=2048, description="Public HTTP or HTTPS website URL")


class StartWebsiteAnalysisRequest(BaseModel):
    max_pages: Optional[int] = Field(default=None, ge=1, le=100)
    max_depth: Optional[int] = Field(default=None, ge=0, le=5)


class ProjectWebsiteResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: str
    submitted_url: str
    normalized_url: str
    domain: str
    scheme: str
    title: Optional[str] = None
    description: Optional[str] = None
    canonical_url: Optional[str] = None
    analysis_status: str
    last_analysis_id: Optional[str] = None
    last_analyzed_at: Optional[datetime] = None
    discovered_pages_count: int
    indexed_chunks_count: int
    last_error: Optional[str] = None
    website_metadata: Dict[str, Any]
    created_at: datetime
    updated_at: datetime


class WebsiteAnalysisRunResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    website_id: str
    project_id: str
    status: str
    max_pages: int
    max_depth: int
    pages_discovered: int
    pages_failed: int
    total_bytes_fetched: int
    indexed_chunks_count: int
    structured_summary: Dict[str, Any]
    warnings: List[str]
    error_message: Optional[str] = None
    rag_index_ref: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    created_at: datetime
    updated_at: datetime


class WebsitePageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    website_id: str
    analysis_run_id: str
    project_id: str
    url: str
    canonical_url: Optional[str] = None
    status_code: Optional[int] = None
    content_type: Optional[str] = None
    depth: int
    title: Optional[str] = None
    meta_description: Optional[str] = None
    page_category: str
    category_evidence: List[str]
    headings: List[Dict[str, str]]
    internal_links: List[str]
    external_links: List[str]
    navigation_items: List[Dict[str, str]]
    images: List[Dict[str, str]]
    forms: List[Dict[str, Any]]
    technology_indicators: List[Dict[str, str]]
    sanitized_text_excerpt: Optional[str] = None
    chunk_count: int
    fetched_at: datetime


def _get_website_service(
    db: Session = Depends(get_db),
    settings: BackendSettings = Depends(get_app_settings),
) -> WebsiteAnalysisService:
    return WebsiteAnalysisService(session=db, settings=settings)


def _get_website_executor(request: Request) -> WebsiteAnalysisExecutor:
    executor = getattr(request.app.state, "website_executor", None)
    if executor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Website analysis executor is not initialized.",
        )
    return executor


def _handle_website_exc(exc: Exception) -> HTTPException:
    if isinstance(exc, AuthorizationError):
        return HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))
    if isinstance(exc, EntityNotFoundError):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    if isinstance(exc, SSRFBlockedError):
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    if isinstance(exc, (URLValidationError, PersistenceValidationError)):
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    if isinstance(exc, DuplicateWebsiteAnalysisError):
        return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="Website analysis operation failed.",
    )


@router.post(
    "/projects/{project_id}/websites",
    response_model=ProjectWebsiteResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register Website URL for Project",
)
def register_project_website(
    project_id: str,
    payload: RegisterWebsiteRequest,
    current_user: User = Depends(get_current_user),
    service: WebsiteAnalysisService = Depends(_get_website_service),
) -> ProjectWebsiteResponse:
    try:
        site = service.register_website(user=current_user, project_id=project_id, raw_url=payload.url)
        return ProjectWebsiteResponse.model_validate(site)
    except Exception as exc:
        raise _handle_website_exc(exc) from exc


@router.get(
    "/projects/{project_id}/websites",
    response_model=List[ProjectWebsiteResponse],
    status_code=status.HTTP_200_OK,
    summary="List Registered Websites for Project",
)
def list_project_websites(
    project_id: str,
    current_user: User = Depends(get_current_user),
    service: WebsiteAnalysisService = Depends(_get_website_service),
) -> List[ProjectWebsiteResponse]:
    try:
        sites = service.list_project_websites(user=current_user, project_id=project_id)
        return [ProjectWebsiteResponse.model_validate(s) for s in sites]
    except Exception as exc:
        raise _handle_website_exc(exc) from exc


@router.get(
    "/projects/{project_id}/websites/{website_id}",
    response_model=ProjectWebsiteResponse,
    status_code=status.HTTP_200_OK,
    summary="Get Project Website Details",
)
def get_project_website(
    project_id: str,
    website_id: str,
    current_user: User = Depends(get_current_user),
    service: WebsiteAnalysisService = Depends(_get_website_service),
) -> ProjectWebsiteResponse:
    try:
        site = service.get_project_website(user=current_user, project_id=project_id, website_id=website_id)
        return ProjectWebsiteResponse.model_validate(site)
    except Exception as exc:
        raise _handle_website_exc(exc) from exc


@router.delete(
    "/projects/{project_id}/websites/{website_id}",
    status_code=status.HTTP_200_OK,
    summary="Remove Project Website Association",
)
def delete_project_website(
    project_id: str,
    website_id: str,
    current_user: User = Depends(get_current_user),
    service: WebsiteAnalysisService = Depends(_get_website_service),
) -> Dict[str, Any]:
    try:
        service.delete_project_website(user=current_user, project_id=project_id, website_id=website_id)
        return {"deleted": True, "website_id": website_id}
    except Exception as exc:
        raise _handle_website_exc(exc) from exc


@router.post(
    "/projects/{project_id}/websites/{website_id}/analyze",
    response_model=WebsiteAnalysisRunResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start or Re-run Website Discovery & Analysis",
)
def start_website_analysis(
    project_id: str,
    website_id: str,
    request: Request,
    payload: Optional[StartWebsiteAnalysisRequest] = None,
    current_user: User = Depends(get_current_user),
    service: WebsiteAnalysisService = Depends(_get_website_service),
    executor: WebsiteAnalysisExecutor = Depends(_get_website_executor),
) -> WebsiteAnalysisRunResponse:
    try:
        run = service.start_analysis(
            user=current_user,
            project_id=project_id,
            website_id=website_id,
            executor=executor,
            db_manager=request.app.state.db_manager,
            max_pages=payload.max_pages if payload else None,
            max_depth=payload.max_depth if payload else None,
        )
        return WebsiteAnalysisRunResponse.model_validate(run)
    except Exception as exc:
        raise _handle_website_exc(exc) from exc


@router.get(
    "/projects/{project_id}/websites/{website_id}/analyses",
    response_model=List[WebsiteAnalysisRunResponse],
    status_code=status.HTTP_200_OK,
    summary="List Website Analysis History",
)
def list_website_analyses(
    project_id: str,
    website_id: str,
    current_user: User = Depends(get_current_user),
    service: WebsiteAnalysisService = Depends(_get_website_service),
) -> List[WebsiteAnalysisRunResponse]:
    try:
        runs = service.list_analysis_runs(user=current_user, project_id=project_id, website_id=website_id)
        return [WebsiteAnalysisRunResponse.model_validate(r) for r in runs]
    except Exception as exc:
        raise _handle_website_exc(exc) from exc


@router.get(
    "/projects/{project_id}/websites/{website_id}/analyses/{analysis_id}",
    response_model=WebsiteAnalysisRunResponse,
    status_code=status.HTTP_200_OK,
    summary="Get Website Analysis Status & Structured Summary",
)
def get_website_analysis(
    project_id: str,
    website_id: str,
    analysis_id: str,
    current_user: User = Depends(get_current_user),
    service: WebsiteAnalysisService = Depends(_get_website_service),
) -> WebsiteAnalysisRunResponse:
    try:
        run = service.get_analysis_run(
            user=current_user,
            project_id=project_id,
            website_id=website_id,
            analysis_id=analysis_id,
        )
        return WebsiteAnalysisRunResponse.model_validate(run)
    except Exception as exc:
        raise _handle_website_exc(exc) from exc


@router.get(
    "/projects/{project_id}/websites/{website_id}/pages",
    response_model=List[WebsitePageResponse],
    status_code=status.HTTP_200_OK,
    summary="List Discovered Website Pages",
)
def list_website_pages(
    project_id: str,
    website_id: str,
    analysis_run_id: Optional[str] = Query(default=None),
    current_user: User = Depends(get_current_user),
    service: WebsiteAnalysisService = Depends(_get_website_service),
) -> List[WebsitePageResponse]:
    try:
        pages = service.list_discovered_pages(
            user=current_user,
            project_id=project_id,
            website_id=website_id,
            analysis_run_id=analysis_run_id,
        )
        return [WebsitePageResponse.model_validate(p) for p in pages]
    except Exception as exc:
        raise _handle_website_exc(exc) from exc
