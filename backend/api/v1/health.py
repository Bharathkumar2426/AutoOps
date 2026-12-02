"""health.py - API v1 Health Check Endpoint.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.1)
"""

import time
from fastapi import APIRouter, Depends, status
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
