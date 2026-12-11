"""executor.py - Background Investigation Execution Manager.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.4)

Provides lightweight in-process background execution via ThreadPoolExecutor
with duplicate-submission prevention, safe per-run DB session lifecycle,
and guaranteed failure status persistence.
"""

from concurrent.futures import Future, ThreadPoolExecutor
import logging
import threading
from typing import Any, Dict, Optional, Set

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import BackendSettings
from ..db.base import utc_now
from ..db.engine import DatabaseManager
from ..db.models import AgentRun, EngineeringTask, User
from ..db.repositories import AgentRunRepository, AuditRepository, TaskRepository
from ..db.services.auth_service import AuthorizationService
from ..security.rbac import Permission
from .investigation_service import InvestigationOrchestrationService

logger = logging.getLogger(__name__)


class DuplicateInvestigationError(Exception):
    """Raised when an investigation is already queued or running for the same task."""


class InvestigationExecutor:
    """
    In-process background executor for engineering task investigations.
    Manages run-state transitions: queued -> running -> completed | failed.
    """

    def __init__(self, max_workers: int = 2) -> None:
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="autoops-inv")
        self._lock = threading.Lock()
        self._active_task_ids: Set[str] = set()
        self._futures: Dict[str, Future] = {}
        self._is_shutdown = False

    @property
    def is_shutdown(self) -> bool:
        return self._is_shutdown

    def submit_investigation(
        self,
        session: Session,
        db_manager: DatabaseManager,
        user: User,
        task_id: str,
        settings: BackendSettings,
        proposed_patch: Optional[Dict[str, Any]] = None,
        simulate_failure: bool = False,
    ) -> AgentRun:
        """
        Validates access, prevents duplicate active runs, persists a 'queued' AgentRun,
        and dispatches execution to the background worker pool.
        """
        authz = AuthorizationService(session)
        task = authz.verify_task_access(user, task_id, Permission.AGENT_RUN_EXECUTE)

        with self._lock:
            if self._is_shutdown:
                raise RuntimeError("InvestigationExecutor is shutting down; new tasks cannot be queued.")
            if task.id in self._active_task_ids:
                raise DuplicateInvestigationError(
                    f"An investigation is already active for task '{task.id}'."
                )

            existing_active = session.scalars(
                select(AgentRun).where(
                    AgentRun.task_id == task.id,
                    AgentRun.execution_status.in_(["queued", "running"]),
                )
            ).first()
            if existing_active is not None:
                raise DuplicateInvestigationError(
                    f"Investigation run '{existing_active.id}' is already {existing_active.execution_status}."
                )

            self._active_task_ids.add(task.id)

        try:
            run_repo = AgentRunRepository(session)
            task_repo = TaskRepository(session)
            audit_repo = AuditRepository(session)

            provider_info = {
                "provider": settings.default_llm_provider,
                "model": settings.default_llm_model or "autoops-mock-rag-v1",
                "simulated": settings.default_llm_provider == "mock",
            }
            run = run_repo.create(
                task_id=task.id,
                project_id=task.project_id,
                agent_name="coordinator_orchestrator",
                execution_status="queued",
                provider_info=provider_info,
                input_summary=f"{task.task_type}: {task.title}",
                execution_metadata={"submitted_by": user.id},
            )
            task_repo.update_status(task.id, "in_progress")
            audit_repo.record_event(
                project_id=task.project_id,
                task_id=task.id,
                actor_reference=user.id,
                action="investigation.queued",
                resource_type="agent_run",
                resource_id=run.id,
                event_details={"task_type": task.task_type},
            )
            session.commit()
        except Exception:
            with self._lock:
                self._active_task_ids.discard(task.id)
            raise

        future = self._pool.submit(
            self._run_worker,
            db_manager,
            run.id,
            task.id,
            user.id,
            settings,
            proposed_patch,
            simulate_failure,
        )
        with self._lock:
            self._futures[run.id] = future
        return run

    def _run_worker(
        self,
        db_manager: DatabaseManager,
        run_id: str,
        task_id: str,
        actor_user_id: str,
        settings: BackendSettings,
        proposed_patch: Optional[Dict[str, Any]],
        simulate_failure: bool,
    ) -> None:
        """Executes the investigation in a background thread with an isolated DB session."""
        session = db_manager.create_session()
        try:
            run_repo = AgentRunRepository(session)
            task_repo = TaskRepository(session)
            audit_repo = AuditRepository(session)

            run = run_repo.mark_running(run_id)
            task = task_repo.get_or_raise(task_id)
            session.commit()

            if simulate_failure:
                raise RuntimeError("Simulated investigation execution failure.")

            service = InvestigationOrchestrationService(session=session, settings=settings)
            report, approval_req = service.execute_investigation(
                task=task,
                agent_run=run,
                actor_reference=actor_user_id,
                proposed_patch=proposed_patch,
            )

            run_repo.mark_completed(
                run_id=run.id,
                output_summary=f"Generated report '{report.id}' (confidence={report.confidence_score}).",
                execution_metadata={
                    **(run.execution_metadata or {}),
                    "report_id": report.id,
                    "approval_request_id": approval_req.id if approval_req else None,
                },
            )
            task_repo.update_status(
                task.id,
                "awaiting_approval" if approval_req else "completed",
            )
            audit_repo.record_event(
                project_id=task.project_id,
                task_id=task.id,
                actor_reference=actor_user_id,
                action="investigation.completed",
                resource_type="agent_run",
                resource_id=run.id,
                event_details={"report_id": report.id},
            )
            session.commit()
        except Exception as exc:
            session.rollback()
            logger.exception("Background investigation run %s failed: %s", run_id, exc)
            try:
                run_repo = AgentRunRepository(session)
                task_repo = TaskRepository(session)
                audit_repo = AuditRepository(session)
                run = run_repo.mark_failed(run_id, error_info=str(exc))
                task = task_repo.get_by_id(task_id)
                if task is not None:
                    task_repo.update_status(task.id, "failed")
                    audit_repo.record_event(
                        project_id=task.project_id,
                        task_id=task.id,
                        actor_reference=actor_user_id,
                        action="investigation.failed",
                        resource_type="agent_run",
                        resource_id=run.id,
                        event_details={"error": str(exc)[:500]},
                    )
                session.commit()
            except Exception as inner_exc:
                session.rollback()
                logger.error("Failed to persist failure state for run %s: %s", run_id, inner_exc)
        finally:
            session.close()
            with self._lock:
                self._active_task_ids.discard(task_id)
                self._futures.pop(run_id, None)

    def wait_for_run(self, run_id: str, timeout: float = 15.0) -> None:
        """Waits for a background run future to complete (useful in tests)."""
        with self._lock:
            fut = self._futures.get(run_id)
        if fut is not None:
            fut.result(timeout=timeout)

    def shutdown(self, wait: bool = True) -> None:
        with self._lock:
            self._is_shutdown = True
        self._pool.shutdown(wait=wait)
