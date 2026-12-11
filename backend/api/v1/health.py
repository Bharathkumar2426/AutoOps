"""health.py - API v1 Health Check Endpoint.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.1)
"""

import time
from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import text
from ...dependencies import get_app_settings
from ...config import BackendSettings
from ...schemas.common import VersionedHealthResponse

router = APIRouter()


@router.get(
    "/health",
    response_model=VersionedHealthResponse,
    status_code=status.HTTP_200_OK,
    summary="API v1 Health Check",
    description="Returns the operational health and environment metadata for API version 1.",
    response_description="API v1 health status payload",
)
async def get_v1_health(
    settings: BackendSettings = Depends(get_app_settings),
) -> VersionedHealthResponse:
    """Returns status and environment information for the v1 API."""
    return VersionedHealthResponse(
        status="healthy",
        api_version="v1",
        timestamp=time.time(),
        environment=settings.environment.value,
    )


@router.get(
    "/ready",
    status_code=status.HTTP_200_OK,
    summary="API v1 Readiness Check",
    description="Verifies database connectivity and background executor readiness without exposing secrets.",
)
async def get_v1_ready(request: Request) -> dict:
    """Lightweight readiness probe for database and executor health."""
    db_ok = False
    try:
        db_manager = getattr(request.app.state, "db_manager", None)
        if db_manager is not None:
            with db_manager.session_scope() as session:
                session.execute(text("SELECT 1"))
            db_ok = True
    except Exception:
        db_ok = False

    executor = getattr(request.app.state, "investigation_executor", None)
    executor_ok = executor is not None and not getattr(executor, "is_shutdown", False)

    if not db_ok or not executor_ok:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service dependencies are not ready.",
        )

    return {
        "status": "ready",
        "database": "ok",
        "executor": "ok",
        "timestamp": time.time(),
    }
