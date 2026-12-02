"""common.py - Common Standard Response and Error Schemas.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.1)
"""

from typing import Any, Optional, Dict
from pydantic import BaseModel, Field
import time


class HealthResponse(BaseModel):
    """Root application health check payload."""
    status: str = Field(default="healthy", description="Overall service status")
    timestamp: float = Field(default_factory=time.time, description="Unix timestamp of health check")
    version: str = Field(..., description="Service version")


class VersionedHealthResponse(BaseModel):
    """API v1 health check payload."""
    status: str = Field(default="healthy", description="API v1 subsystem health")
    api_version: str = Field(default="v1", description="Active API version")
    timestamp: float = Field(default_factory=time.time, description="Unix timestamp of check")
    environment: str = Field(..., description="Deployment environment (development, testing, production)")


class ErrorDetail(BaseModel):
    """Standardized error object structure."""
    code: str = Field(..., description="Machine-readable error classification code")
    message: str = Field(..., description="Human-readable safe error message")
    details: Optional[Any] = Field(default=None, description="Optional safe context or validation errors")
    request_id: Optional[str] = Field(default=None, description="Correlation identifier for tracing")
    timestamp: float = Field(default_factory=time.time, description="Unix timestamp of occurrence")


class ErrorResponse(BaseModel):
    """Top-level error response envelope returned on all non-2xx responses."""
    error: ErrorDetail
