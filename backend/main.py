"""main.py - Entrypoint CLI for AutoOps Backend Server.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.1)
"""

import sys
import uvicorn
from backend.config import get_settings
from backend.app import create_app

# Default application instance for ASGI servers (e.g. uvicorn backend.main:app)
app = create_app()


def run_server() -> None:
    """Runs the AutoOps backend application using Uvicorn."""
    settings = get_settings()
    uvicorn.run(
        "backend.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.reload,
        log_level=settings.log_level.lower(),
        proxy_headers=True,
        forwarded_allow_ips=",".join(settings.trusted_proxy_hosts),
    )


if __name__ == "__main__":
    run_server()
