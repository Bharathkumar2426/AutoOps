"""security.py - API Security Headers, Request Size Limit & Rate Limiting Middleware.

AutoOps AI - Phase 11: Evaluation, Optimization & Hardening (Subphase 11.3)
"""

import logging
from typing import Callable, Optional
from fastapi import Request, Response, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp

from ..security.rate_limit import SlidingWindowRateLimiter

logger = logging.getLogger(__name__)

_RATE_LIMIT_EXEMPT_PATHS = {"/health", "/api/v1/health", "/api/v1/ready"}


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Injects defensive security headers on every HTTP response."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault(
            "Permissions-Policy",
            "geolocation=(), microphone=(), camera=()",
        )
        response.headers.setdefault("X-XSS-Protection", "0")
        if request.url.path.startswith("/api/v1/auth"):
            response.headers["Cache-Control"] = "no-store"
            response.headers["Pragma"] = "no-cache"
        return response


class RequestSizeAndRateLimitMiddleware(BaseHTTPMiddleware):
    """
    Enforces maximum request payload size (HTTP 413) and sliding-window
    API rate limiting (HTTP 429) without blocking normal engineering workflows.
    """

    def __init__(
        self,
        app: ASGIApp,
        max_body_bytes: int = 2 * 1024 * 1024,
        rate_limit_enabled: bool = True,
        rate_limit_requests: int = 300,
        rate_limit_window_seconds: int = 60,
        limiter: Optional[SlidingWindowRateLimiter] = None,
    ) -> None:
        super().__init__(app)
        self.max_body_bytes = max_body_bytes
        self.rate_limit_enabled = rate_limit_enabled
        self.rate_limit_requests = rate_limit_requests
        self.rate_limit_window_seconds = rate_limit_window_seconds
        self.limiter = limiter or SlidingWindowRateLimiter()

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        # 1. Request size guard via Content-Length header
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                if int(content_length) > self.max_body_bytes:
                    return JSONResponse(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        content={
                            "error": {
                                "code": "PAYLOAD_TOO_LARGE",
                                "message": f"Request body exceeds maximum allowed size of {self.max_body_bytes} bytes.",
                            }
                        },
                    )
            except ValueError:
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={
                        "error": {
                            "code": "INVALID_CONTENT_LENGTH",
                            "message": "Invalid Content-Length header.",
                        }
                    },
                )

        # 2. Sliding-window API rate limit
        if self.rate_limit_enabled and request.url.path not in _RATE_LIMIT_EXEMPT_PATHS:
            client_ip = request.client.host if request.client else "unknown"
            key = f"api:{client_ip}"
            allowed, retry_after = self.limiter.allow(
                key=key,
                max_requests=self.rate_limit_requests,
                window_seconds=self.rate_limit_window_seconds,
            )
            if not allowed:
                logger.warning("API rate limit exceeded for client=%s path=%s", client_ip, request.url.path)
                return JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    headers={"Retry-After": str(retry_after)},
                    content={
                        "error": {
                            "code": "RATE_LIMIT_EXCEEDED",
                            "message": "Too many requests. Please retry later.",
                        }
                    },
                )

        return await call_next(request)
