"""request_id.py - Request Tracing and Performance Measurement Middleware.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.1)
"""

from typing import Callable, Awaitable
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response
import uuid
import time


class RequestIdMiddleware(BaseHTTPMiddleware):
    """
    Middleware establishing request correlation and performance telemetry:
    1. Ingests or generates a unique X-Request-ID for distributed tracing.
    2. Measures request execution duration and sets X-Process-Time header.
    3. Exposes request_id on request.state for downstream handlers and error logs.
    """

    async def dispatch(self, request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        # Correlation ID from client or generated
        request_id = request.headers.get("X-Request-ID") or f"req_{uuid.uuid4().hex[:12]}"
        request.state.request_id = request_id

        start_time = time.time()
        response = await call_next(request)
        process_time = time.time() - start_time

        # Attach tracing headers to outbound response
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time"] = f"{process_time:.4f}s"

        return response
