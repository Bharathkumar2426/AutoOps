"""status.py - Backend Capability and Subsystem Status Schemas.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.1)
"""

from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field
import time


class SubsystemStatus(BaseModel):
    """Status record for a distinct AutoOps platform capability."""
    name: str = Field(..., description="Subsystem identifier")
    status: str = Field(..., description="Operational status: operational, available, simulated")
    details: Optional[Dict[str, Any]] = Field(default=None, description="Non-sensitive operational metrics")


class BackendStatusResponse(BaseModel):
    """
    Comprehensive status endpoint response exposing system capabilities,
    active integrations, completed phases, and health indicators.
    """
    app_name: str = Field(..., description="Backend service name")
    app_version: str = Field(..., description="Application version")
    environment: str = Field(..., description="Active environment (development, testing, production)")
    api_version: str = Field(default="v1", description="Active API version")
    completed_phases: List[str] = Field(..., description="Phases implemented and verified")
    subsystems: Dict[str, SubsystemStatus] = Field(..., description="Platform subsystem operational states")
    uptime_seconds: float = Field(..., description="Seconds since backend initialization")
    timestamp: float = Field(default_factory=time.time, description="Unix timestamp of query")
