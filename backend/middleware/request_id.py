"""request_id.py - Request Tracing and Performance Measurement Middleware.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.1)
"""

from typing import Callable, Awaitable
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response
import uuid
import time

from ..logging import reset_request_id, set_request_id


class RequestIdMiddleware(BaseHTTPMiddleware):
    """
    Middleware establishing request correlation and performance telemetry:
    1. Ingests or generates a unique X-Request-ID for distributed tracing.
    2. Measures request execution duration and sets X-Process-Time header.
    3. Exposes request_id on request.state and logging contextvars.
    4. Records bounded request telemetry into app.state.metrics_collector.
    """

    async def dispatch(self, request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        # Correlation ID from client or generated
        request_id = request.headers.get("X-Request-ID") or f"req_{uuid.uuid4().hex[:12]}"
        request.state.request_id = request_id
        token = set_request_id(request_id)

        start_time = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
        finally:
            duration_ms = (time.perf_counter() - start_time) * 1000.0
            collector = getattr(request.app.state, "metrics_collector", None)
            if collector is not None:
                collector.record_request(
                    method=request.method,
                    path=request.url.path,
                    status_code=status_code,
                    duration_ms=duration_ms,
                    request_id=request_id,
                )
            reset_request_id(token)

        # Attach tracing headers to outbound response
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time"] = f"{duration_ms / 1000.0:.4f}s"

        return response
