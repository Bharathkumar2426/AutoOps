"""tasks.py - Engineering Task & Investigation Execution Endpoints.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.4)
"""

from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy.orm import Session

from ...config import BackendSettings
from ...db.exceptions import CrossProjectBoundaryError, EntityNotFoundError, PersistenceValidationError
from ...db.models import User
from ...db.services.auth_service import AuthorizationService
from ...db.services.platform_service import EngineeringPersistenceService
from ...dependencies import get_app_settings, get_db, get_persistence_service
from ...schemas.workflow import (
    AgentRunResponse,
    InvestigateTaskRequest,
    TaskCreateRequest,
    TaskResponse,
    TaskUpdateRequest,
)
from ...security.dependencies import get_authorization_service, get_current_user
from ...security.exceptions import AuthorizationError
from ...security.rbac import Permission
from ...workflows.executor import DuplicateInvestigationError, InvestigationExecutor

router = APIRouter()


def _get_executor(request: Request) -> InvestigationExecutor:
    return request.app.state.investigation_executor


@router.post(
    "/projects/{project_id}/tasks",
    response_model=TaskResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create Engineering Task",
)
def create_task(
    project_id: str,
    payload: TaskCreateRequest,
    current_user: User = Depends(get_current_user),
    authz: AuthorizationService = Depends(get_authorization_service),
    persistence: EngineeringPersistenceService = Depends(get_persistence_service),
    db: Session = Depends(get_db),
) -> TaskResponse:
    try:
        authz.verify_project_access(current_user, project_id, Permission.TASK_CREATE)
        task = persistence.create_task(
            project_id=project_id,
            workspace_id=payload.workspace_id,
            title=payload.title,
            description=payload.description,
            task_type=payload.task_type,
            priority=payload.priority,
            actor_reference=current_user.id,
        )
        db.commit()
        return TaskResponse.model_validate(task)
    except AuthorizationError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except (CrossProjectBoundaryError, PersistenceValidationError) as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except EntityNotFoundError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/projects/{project_id}/tasks",
    response_model=List[TaskResponse],
    status_code=status.HTTP_200_OK,
    summary="List Project Tasks",
)
def list_project_tasks(
    project_id: str,
    status_filter: Optional[str] = Query(default=None, alias="status"),
    task_type: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    authz: AuthorizationService = Depends(get_authorization_service),
    persistence: EngineeringPersistenceService = Depends(get_persistence_service),
) -> List[TaskResponse]:
    try:
        authz.verify_project_access(current_user, project_id, Permission.PROJECT_READ)
        tasks = persistence.tasks.list_by_project(
            project_id=project_id,
            status=status_filter,
            task_type=task_type,
            limit=limit,
            offset=offset,
        )
        return [TaskResponse.model_validate(t) for t in tasks]
    except AuthorizationError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except EntityNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/tasks/{task_id}",
    response_model=TaskResponse,
    status_code=status.HTTP_200_OK,
    summary="Get Engineering Task Details",
)
def get_task(
    task_id: str,
    current_user: User = Depends(get_current_user),
    authz: AuthorizationService = Depends(get_authorization_service),
) -> TaskResponse:
    try:
        task = authz.verify_task_access(current_user, task_id, Permission.PROJECT_READ)
        return TaskResponse.model_validate(task)
    except AuthorizationError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc


@router.patch(
    "/tasks/{task_id}",
    response_model=TaskResponse,
    status_code=status.HTTP_200_OK,
    summary="Update Engineering Task",
)
def update_task(
    task_id: str,
    payload: TaskUpdateRequest,
    current_user: User = Depends(get_current_user),
    authz: AuthorizationService = Depends(get_authorization_service),
    persistence: EngineeringPersistenceService = Depends(get_persistence_service),
    db: Session = Depends(get_db),
) -> TaskResponse:
    try:
        task = authz.verify_task_access(current_user, task_id, Permission.TASK_UPDATE)
        if payload.title is not None:
            task.title = payload.title
        if payload.description is not None:
            task.description = payload.description
        if payload.priority is not None:
            task.priority = payload.priority
        if payload.status is not None:
            task.status = payload.status
        persistence.tasks.flush()
        persistence.audits.record_event(
            project_id=task.project_id,
            task_id=task.id,
            actor_reference=current_user.id,
            action="task.updated",
            resource_type="engineering_task",
            resource_id=task.id,
            event_details={"status": task.status, "priority": task.priority},
        )
        db.commit()
        return TaskResponse.model_validate(task)
    except AuthorizationError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except PersistenceValidationError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post(
    "/tasks/{task_id}/investigate",
    response_model=AgentRunResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Submit Task for Background Investigation",
    description="Queues a RAG + multi-agent investigation and returns the traceable AgentRun ID immediately.",
)
def investigate_task(
    task_id: str,
    request: Request,
    payload: InvestigateTaskRequest | None = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: BackendSettings = Depends(get_app_settings),
) -> AgentRunResponse:
    executor = _get_executor(request)
    db_manager = request.app.state.db_manager
    patch_dict = payload.proposed_patch.model_dump() if payload and payload.proposed_patch else None
    sim_fail = payload.simulate_failure if payload else False

    try:
        run = executor.submit_investigation(
            session=db,
            db_manager=db_manager,
            user=current_user,
            task_id=task_id,
            settings=settings,
            proposed_patch=patch_dict,
            simulate_failure=sim_fail,
        )
        return AgentRunResponse.model_validate(run)
    except AuthorizationError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except DuplicateInvestigationError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.get(
    "/tasks/{task_id}/runs",
    response_model=List[AgentRunResponse],
    status_code=status.HTTP_200_OK,
    summary="List Task Agent Runs",
)
def list_task_runs(
    task_id: str,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    authz: AuthorizationService = Depends(get_authorization_service),
    persistence: EngineeringPersistenceService = Depends(get_persistence_service),
) -> List[AgentRunResponse]:
    try:
        authz.verify_task_access(current_user, task_id, Permission.AGENT_RUN_VIEW)
        runs = persistence.agent_runs.list_by_task(task_id=task_id, limit=limit, offset=offset)
        return [AgentRunResponse.model_validate(r) for r in runs]
    except AuthorizationError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc


@router.get(
    "/runs/{run_id}",
    response_model=AgentRunResponse,
    status_code=status.HTTP_200_OK,
    summary="Poll Agent Run Status",
)
def get_agent_run(
    run_id: str,
    current_user: User = Depends(get_current_user),
    authz: AuthorizationService = Depends(get_authorization_service),
) -> AgentRunResponse:
    try:
        run = authz.verify_agent_run_access(current_user, run_id, Permission.AGENT_RUN_VIEW)
        return AgentRunResponse.model_validate(run)
    except AuthorizationError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
