"""handlers.py - Centralized Error and Exception Handlers.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.1)

Provides:
- Consistent API error response formatting conforming to ErrorResponse schema.
- Safe message masking preventing internal stack traces or secrets leakage to clients.
- Correlation tracking associating error responses with X-Request-ID.
"""

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import JSONResponse
import logging
import time

from ..schemas.common import ErrorResponse, ErrorDetail

logger = logging.getLogger(__name__)


def _get_request_id(request: Request) -> str:
    """Safely retrieves request_id from request state or fallback header."""
    return getattr(request.state, "request_id", None) or request.headers.get("X-Request-ID") or "unknown_req"


async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    """Handles standard Starlette and FastAPI HTTPExceptions."""
    req_id = _get_request_id(request)
    code_map = {
        status.HTTP_400_BAD_REQUEST: "BAD_REQUEST",
        status.HTTP_401_UNAUTHORIZED: "UNAUTHORIZED",
        status.HTTP_403_FORBIDDEN: "FORBIDDEN",
        status.HTTP_404_NOT_FOUND: "NOT_FOUND",
        status.HTTP_405_METHOD_NOT_ALLOWED: "METHOD_NOT_ALLOWED",
        status.HTTP_409_CONFLICT: "CONFLICT",
        status.HTTP_429_TOO_MANY_REQUESTS: "RATE_LIMITED",
    }
    error_code = code_map.get(exc.status_code, f"HTTP_{exc.status_code}")

    error_payload = ErrorResponse(
        error=ErrorDetail(
            code=error_code,
            message=str(exc.detail),
            details=None,
            request_id=req_id,
            timestamp=time.time(),
        )
    )
    response_headers = dict(exc.headers or {})
    response_headers["X-Request-ID"] = req_id
    return JSONResponse(
        status_code=exc.status_code,
        content=error_payload.model_dump(),
        headers=response_headers,
    )


async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Handles Pydantic request body, query, and path validation errors."""
    req_id = _get_request_id(request)

    # Sanitize and simplify Pydantic validation errors
    clean_errors = []
    for err in exc.errors():
        clean_errors.append({
            "field": ".".join(str(loc) for loc in err.get("loc", []) if loc != "body"),
            "issue": err.get("msg", "Invalid value"),
            "type": err.get("type", "value_error"),
        })

    error_payload = ErrorResponse(
        error=ErrorDetail(
            code="VALIDATION_ERROR",
            message="Request parameters failed validation constraints.",
            details=clean_errors,
            request_id=req_id,
            timestamp=time.time(),
        )
    )
    return JSONResponse(
        status_code=422,
        content=error_payload.model_dump(),
        headers={"X-Request-ID": req_id},
    )


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """
    Catches all unhandled server exceptions:
    - Logs complete traceback safely to server log.
    - Emits a sanitized 500 error to the client with zero stack trace or internal path leakage.
    """
    req_id = _get_request_id(request)
    logger.error(
        "Unhandled exception processing request [id=%s] path=%s: %s",
        req_id,
        request.url.path,
        str(exc),
        exc_info=True,
    )

    error_payload = ErrorResponse(
        error=ErrorDetail(
            code="INTERNAL_SERVER_ERROR",
            message="An unexpected server error occurred while processing your request.",
            details=None,
            request_id=req_id,
            timestamp=time.time(),
        )
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=error_payload.model_dump(),
        headers={"X-Request-ID": req_id},
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Registers the centralized exception handlers on the FastAPI application."""
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)
