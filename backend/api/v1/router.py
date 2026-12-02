"""router.py - Aggregates API v1 Route Handlers.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.1)
"""

from fastapi import APIRouter
from .approvals import router as approvals_router
from .audit import router as audit_router
from .auth import router as auth_router
from .health import router as health_router
from .memberships import router as memberships_router
from .projects import router as projects_router
from .reports import router as reports_router
from .status import router as status_router
from .tasks import router as tasks_router

api_v1_router = APIRouter(prefix="/v1")

api_v1_router.include_router(health_router, tags=["Health"])
api_v1_router.include_router(status_router, tags=["Status"])
api_v1_router.include_router(auth_router, tags=["Authentication"])
api_v1_router.include_router(memberships_router, tags=["Authorization"])
api_v1_router.include_router(projects_router, tags=["Projects & Workspaces"])
api_v1_router.include_router(tasks_router, tags=["Engineering Tasks & Runs"])
api_v1_router.include_router(reports_router, tags=["Investigation Reports"])
api_v1_router.include_router(approvals_router, tags=["Approvals & Actions"])
api_v1_router.include_router(audit_router, tags=["Audit Trail"])
