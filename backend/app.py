"""app.py - FastAPI Application Factory for AutoOps Backend.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.1)
"""

from typing import Optional
import time
from fastapi import FastAPI, status
from fastapi.middleware.cors import CORSMiddleware

from .config import BackendSettings, get_settings
from .db.engine import DatabaseManager
from .dependencies import get_app_settings, set_start_time
from .logging import setup_logging
from .middleware.request_id import RequestIdMiddleware
from .errors.handlers import register_exception_handlers
from .schemas.common import HealthResponse
from .api import api_v1_router
from .workflows import InvestigationExecutor

TAGS_METADATA = [
    {
        "name": "Health",
        "description": "Liveness, readiness, and subsystem operational checks.",
    },
    {
        "name": "Status",
        "description": "Platform capability inventory, completed phase tracking, and runtime metrics.",
    },
    {
        "name": "Authentication",
        "description": "User registration, login, JWT access tokens, refresh rotation, and logout.",
    },
    {
        "name": "Authorization",
        "description": "Project-level membership and role-based access control management.",
    },
    {
        "name": "Projects & Workspaces",
        "description": "Project and workspace lifecycle management.",
    },
    {
        "name": "Engineering Tasks & Runs",
        "description": "Engineering task creation, investigation submission, and background run polling.",
    },
    {
        "name": "Investigation Reports",
        "description": "Structured findings, hypotheses, evidence references, and recommendations.",
    },
    {
        "name": "Approvals & Actions",
        "description": "Human-in-the-loop approval decisions, safe patch execution, and rollback.",
    },
]


def create_app(settings: Optional[BackendSettings] = None) -> FastAPI:
    """
    Creates and configures an instance of the AutoOps FastAPI application.

    Supports custom configuration injection (useful for tests and diverse deployment profiles).
    """
    app_settings = settings or get_settings()

    # Configure structured sanitizing logging
    setup_logging(log_level=app_settings.log_level)

    # Record application startup timestamp
    set_start_time(time.time())

    app = FastAPI(
        title=app_settings.app_name,
        version=app_settings.app_version,
        description=(
            "AutoOps AI - Intelligent Software Engineering Assistant backend API. "
            "Provides endpoints for software engineering task orchestration, testing, "
            "log analysis, LLM/RAG integration, and safe workspace automation."
        ),
        docs_url="/docs" if app_settings.docs_enabled else None,
        redoc_url="/redoc" if app_settings.docs_enabled else None,
        openapi_url="/openapi.json" if app_settings.docs_enabled else None,
        openapi_tags=TAGS_METADATA,
    )

    # Store settings and database manager in app state (explicit schema init/migrations only)
    app.state.settings = app_settings
    app.state.db_manager = DatabaseManager(
        database_url=app_settings.database_url,
        echo=app_settings.database_echo,
        pool_size=app_settings.database_pool_size,
        max_overflow=app_settings.database_max_overflow,
    )
    app.state.investigation_executor = InvestigationExecutor()

    # Dependency override if non-default settings supplied
    if settings is not None:
        app.dependency_overrides[get_app_settings] = lambda: app_settings

    # Register Exception Handlers
    register_exception_handlers(app)

    # Register Request Tracking & Diagnostics Middleware
    app.add_middleware(RequestIdMiddleware)

    # Register CORS Middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.cors_origins,
        allow_credentials=app_settings.cors_allow_credentials,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID", "X-Process-Time"],
    )

    # Root Health Check Endpoint
    @app.get(
        "/health",
        response_model=HealthResponse,
        status_code=status.HTTP_200_OK,
        tags=["Health"],
        summary="Root Service Health",
        description="Returns basic health status and application version.",
    )
    async def root_health() -> HealthResponse:
        return HealthResponse(
            status="healthy",
            version=app_settings.app_version,
            timestamp=time.time(),
        )

    # Mount API Routers
    app.include_router(api_v1_router, prefix="/api")

    return app
