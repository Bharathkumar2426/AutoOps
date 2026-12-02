"""test_backend_api.py - Verification Suite for AutoOps Backend Architecture & API Foundation.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.1)
"""

import os
import time
import pytest
from starlette.testclient import TestClient
from fastapi import APIRouter

from backend.config import BackendSettings, EnvironmentType, get_settings
from backend.app import create_app
from backend.logging import SanitizingFormatter
import logging


@pytest.fixture
def test_settings() -> BackendSettings:
    """Fixture providing clean testing configuration."""
    return BackendSettings(
        environment=EnvironmentType.TESTING,
        app_name="AutoOps Test Platform",
        app_version="0.9.1-test",
        host="127.0.0.1",
        port=8888,
        cors_origins=["http://localhost:3000"],
        docs_enabled=True,
        log_level="DEBUG",
    )


@pytest.fixture
def client(test_settings: BackendSettings) -> TestClient:
    """Fixture providing a Starlette TestClient with test configuration."""
    app = create_app(settings=test_settings)
    return TestClient(app, raise_server_exceptions=False)


# ============================================================================
# 1. Configuration & Environment Tests
# ============================================================================

def test_backend_settings_defaults():
    """Verifies sensible defaults for backend settings."""
    settings = BackendSettings()
    assert settings.environment == EnvironmentType.DEVELOPMENT
    assert settings.app_name == "AutoOps AI Backend"
    assert settings.host == "127.0.0.1"
    assert settings.port == 8000
    assert settings.api_prefix == "/api/v1"
    assert settings.docs_enabled is True
    assert "http://localhost:3000" in settings.cors_origins


def test_backend_settings_env_override(monkeypatch):
    """Verifies that environment variables correctly override configuration."""
    monkeypatch.setenv("AUTOOPS_ENV", "production")
    monkeypatch.setenv("AUTOOPS_PORT", "9090")
    monkeypatch.setenv("AUTOOPS_HOST", "0.0.0.0")
    monkeypatch.setenv("AUTOOPS_DOCS_ENABLED", "false")
    monkeypatch.setenv("AUTOOPS_CORS_ORIGINS", "https://autoops.internal,https://app.autoops.internal")

    get_settings.cache_clear()
    settings = get_settings()

    assert settings.environment == EnvironmentType.PRODUCTION
    assert settings.port == 9090
    assert settings.host == "0.0.0.0"
    assert settings.docs_enabled is False
    assert settings.cors_origins == ["https://autoops.internal", "https://app.autoops.internal"]
    get_settings.cache_clear()


# ============================================================================
# 2. Root Health & API v1 Health Endpoints
# ============================================================================

def test_root_health_endpoint(client: TestClient):
    """Verifies root GET /health endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["version"] == "0.9.1-test"
    assert isinstance(data["timestamp"], (int, float))
    assert data["timestamp"] > 0


def test_v1_health_endpoint(client: TestClient):
    """Verifies GET /api/v1/health endpoint with environment and version."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["api_version"] == "v1"
    assert data["environment"] == "testing"
    assert isinstance(data["timestamp"], (int, float))


# ============================================================================
# 3. System Status & Capabilities Endpoint
# ============================================================================

def test_v1_status_endpoint(client: TestClient):
    """Verifies GET /api/v1/status capability inventory, uptime, and phases."""
    response = client.get("/api/v1/status")
    assert response.status_code == 200
    data = response.json()

    assert data["app_name"] == "AutoOps Test Platform"
    assert data["app_version"] == "0.9.1-test"
    assert data["environment"] == "testing"
    assert data["api_version"] == "v1"
    assert data["uptime_seconds"] >= 0.0

    # Verify all completed phases are reflected
    expected_phases = ["1", "2", "3", "4", "5", "6", "7", "8.1", "8.2", "8.3", "8.4", "9.1"]
    for phase in expected_phases:
        assert phase in data["completed_phases"]

    # Verify all major subsystems are documented
    subsystems = data["subsystems"]
    assert "llm" in subsystems
    assert "rag" in subsystems
    assert "agents" in subsystems
    assert "workspace" in subsystems
    assert "analysis" in subsystems

    assert subsystems["llm"]["status"] == "operational"
    assert subsystems["agents"]["details"]["tool_registry"] == "enabled"
    assert subsystems["workspace"]["details"]["destructive_action_approval"] is True


def test_status_response_does_not_leak_secrets(client: TestClient):
    """Ensures /api/v1/status does not expose internal paths, passwords, or api keys."""
    response = client.get("/api/v1/status")
    assert response.status_code == 200
    text_content = response.text.lower()

    forbidden_patterns = [
        "password",
        "api_key",
        "secret",
        "private_key",
        "c:\\",
        "/home/",
        "/users/",
    ]
    for pattern in forbidden_patterns:
        assert pattern not in text_content, f"Potentially sensitive pattern '{pattern}' found in status response."


# ============================================================================
# 4. Request Correlation & Process Time Middleware
# ============================================================================

def test_request_id_generated_automatically(client: TestClient):
    """Verifies that an X-Request-ID header is generated if not sent."""
    response = client.get("/health")
    assert response.status_code == 200
    req_id = response.headers.get("x-request-id")
    assert req_id is not None
    assert req_id.startswith("req_")


def test_request_id_preserved_when_provided(client: TestClient):
    """Verifies client-provided X-Request-ID is echoed back."""
    custom_id = "test-correlation-12345"
    response = client.get("/health", headers={"X-Request-ID": custom_id})
    assert response.status_code == 200
    assert response.headers.get("x-request-id") == custom_id


def test_process_time_header_present(client: TestClient):
    """Verifies X-Process-Time is calculated and returned in response headers."""
    response = client.get("/health")
    assert response.status_code == 200
    proc_time_str = response.headers.get("x-process-time")
    assert proc_time_str is not None
    proc_time = float(proc_time_str.replace("s", ""))
    assert proc_time >= 0.0


# ============================================================================
# 5. Error Handling & Sanitization
# ============================================================================

def test_not_found_returns_standard_error_envelope(client: TestClient):
    """Verifies 404 Not Found returns ErrorResponse envelope with request_id."""
    response = client.get("/non-existent-endpoint", headers={"X-Request-ID": "custom-404-id"})
    assert response.status_code == 404
    data = response.json()

    assert "error" in data
    error = data["error"]
    assert error["code"] == "NOT_FOUND"
    assert "Not Found" in error["message"]
    assert error["request_id"] == "custom-404-id"
    assert isinstance(error["timestamp"], (int, float))


def test_method_not_allowed_returns_standard_envelope(client: TestClient):
    """Verifies 405 returns ErrorResponse envelope."""
    response = client.post("/health")
    assert response.status_code == 405
    data = response.json()

    assert "error" in data
    assert data["error"]["code"] == "METHOD_NOT_ALLOWED"


def test_unhandled_exception_sanitizes_stack_trace():
    """Verifies 500 internal errors do not leak stack traces or internal secrets."""
    settings = BackendSettings(environment=EnvironmentType.TESTING)
    app = create_app(settings=settings)

    # Add a faulty endpoint to test unhandled exception
    faulty_router = APIRouter()

    @faulty_router.get("/trigger-unhandled-error")
    def trigger_error():
        raise RuntimeError("Internal database password secret_123 failed connection")

    app.include_router(faulty_router)

    test_client = TestClient(app, raise_server_exceptions=False)
    response = test_client.get("/trigger-unhandled-error", headers={"X-Request-ID": "err-500-track"})

    assert response.status_code == 500
    data = response.json()
    assert "error" in data
    error = data["error"]
    assert error["code"] == "INTERNAL_SERVER_ERROR"
    # Ensure sensitive runtime message is not leaked
    assert "secret_123" not in error["message"]
    assert "An unexpected server error occurred" in error["message"]
    assert error["request_id"] == "err-500-track"


def test_cors_headers_allowed_origin(client: TestClient):
    """Verifies that CORS headers are returned for allowed origins."""
    response = client.get("/health", headers={"Origin": "http://localhost:3000"})
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:3000"
    assert response.headers.get("access-control-allow-credentials") == "true"


def test_validation_error_returns_standard_envelope():
    """Verifies that RequestValidationError returns a 422 ErrorResponse envelope."""
    from pydantic import BaseModel, Field

    class SampleModel(BaseModel):
        required_int: int = Field(...)

    app = create_app()
    test_router = APIRouter()

    @test_router.post("/test-validation")
    def sample_endpoint(payload: SampleModel):
        return {"status": "ok"}

    app.include_router(test_router)
    tc = TestClient(app, raise_server_exceptions=False)
    res = tc.post("/test-validation", json={"required_int": "not-an-integer"})
    assert res.status_code == 422
    data = res.json()
    assert "error" in data
    assert data["error"]["code"] == "VALIDATION_ERROR"
    assert "validation" in data["error"]["message"].lower()
    assert data["error"]["details"] is not None


# ============================================================================
# 6. Documentation Endpoints
# ============================================================================

def test_openapi_and_docs_available_when_enabled(client: TestClient):
    """Verifies /openapi.json, /docs, and /redoc respond when docs_enabled is True."""
    openapi_res = client.get("/openapi.json")
    assert openapi_res.status_code == 200
    spec = openapi_res.json()
    assert "paths" in spec
    assert "/health" in spec["paths"]
    assert "/api/v1/health" in spec["paths"]
    assert "/api/v1/status" in spec["paths"]

    docs_res = client.get("/docs")
    assert docs_res.status_code == 200

    redoc_res = client.get("/redoc")
    assert redoc_res.status_code == 200


def test_docs_disabled_in_configuration():
    """Verifies docs can be disabled via configuration."""
    disabled_settings = BackendSettings(docs_enabled=False)
    app = create_app(settings=disabled_settings)
    client_disabled = TestClient(app, raise_server_exceptions=False)

    docs_res = client_disabled.get("/docs")
    assert docs_res.status_code == 404

    redoc_res = client_disabled.get("/redoc")
    assert redoc_res.status_code == 404

    openapi_res = client_disabled.get("/openapi.json")
    assert openapi_res.status_code == 404


# ============================================================================
# 7. Log Redaction Formatter
# ============================================================================

def test_sanitizing_log_formatter():
    """Verifies that SanitizingFormatter redacts API keys and sensitive tokens."""
    formatter = SanitizingFormatter("%(levelname)s: %(message)s")
    record = logging.LogRecord(
        name="test_logger",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg='Connecting to Gemini using api_key="AIzaSyD-1234567890abcdef" and password="SuperSecret12345"',
        args=(),
        exc_info=None,
    )
    formatted = formatter.format(record)
    assert "AIzaSyD" not in formatted
    assert "SuperSecret12345" not in formatted
    assert "[REDACTED" in formatted
