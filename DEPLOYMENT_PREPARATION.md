# AutoOps AI â€” Deployment & Cloud Infrastructure Preparation Guide

**Phase:** 12.5 â€” Cloud Infrastructure & Deployment Preparation

---

## 1. Required Runtime & Infrastructure
- **Backend:** Python 3.12+, FastAPI, Uvicorn, SQLAlchemy 2.x, Alembic (`requirements.txt`).
- **Frontend:** Node.js 20+, Vite build (`dist/`), Nginx static + reverse-proxy server.
- **Database:** SQLite for local development (`sqlite:///./autoops.db`); PostgreSQL 16+ (`postgresql+psycopg2://...`) for containerized or cloud-managed production deployments.
- **Container Runtime:** Docker Engine + Docker Compose v2 (for containerized execution).

## 2. Environment Variable Configuration
Copy `.env.example` to `.env` (never commit `.env` to Git or bake it into images).
Key production variables:
- `AUTOOPS_ENV=production`
- `AUTOOPS_DEBUG=false`
- `AUTOOPS_DOCS_ENABLED=false`
- `AUTOOPS_JWT_SECRET_KEY` (mandatory >= 32 random characters; startup fails if missing or short)
- `AUTOOPS_CORS_ORIGINS` (explicit allowed frontend origins; wildcard `*` is rejected in production)
- `AUTOOPS_TRUSTED_PROXY_HOSTS` (trusted reverse-proxy IPs for `X-Forwarded-*` headers)
- `DATABASE_URL` (PostgreSQL connection string injected via environment/secrets manager)
- `AUTOOPS_LLM_PROVIDER` (`mock` | `gemini` | `openai` | `anthropic` | `ollama`) + corresponding provider API key

## 3. Local Container Startup
```bash
# Supply required secrets in .env or shell environment first
docker compose build
docker compose up -d
```
- Frontend is exposed on port `80` and proxies `/api/` and `/health` to `backend:8000`.
- Backend is bound to `127.0.0.1:8000` with healthcheck on `/api/v1/ready`.
- PostgreSQL (`db`) is internal-only with persistent volume `autoops_pgdata`.

## 4. Production Database & Migration Procedure
- Connection pooling (`pool_size`, `max_overflow`, `pool_timeout`, `pool_recycle`, `pool_pre_ping=True`) is configured in `backend/db/engine.py` for non-SQLite backends.
- Run migrations explicitly prior to traffic cutover:
  ```bash
  alembic upgrade head
  alembic current
  ```
- If a migration fails, inspect logs, restore from pre-migration snapshot, or roll back one step (`alembic downgrade -1`) if safe.

## 5. Secrets Management
- Store `AUTOOPS_JWT_SECRET_KEY`, `DATABASE_URL` credentials, and LLM API keys in your cloud secret manager or CI/CD encrypted secretsâ€”never in source control or container images.
- `.gitignore` and `.dockerignore` exclude `.env`, `.env.*` (preserving `.env.example`), and `*.db`.

## 6. CI Workflow
- Defined in [.github/workflows/ci.yml](.github/workflows/ci.yml):
  - `backend`: installs `requirements.txt`, verifies `alembic upgrade head`, runs `pytest tests/ -q`.
  - `frontend`: runs `npm ci`, `npm run lint`, `npm run typecheck`, `npm run test`, `npm run build`.
  - `container-build`: validates `Dockerfile.backend` and `frontend/Dockerfile` builds without deploying publicly.

## 7. Operational Readiness (Health, Logging, Backup & Recovery)
- **Health & Readiness:** `/health` (liveness), `/api/v1/health` (API version status), `/api/v1/ready` (`SELECT 1` DB + `InvestigationExecutor` readiness).
- **Logging:** Structured sanitizing logging (`backend/logging.py`) configured via `AUTOOPS_LOG_LEVEL`; attach container stdout/stderr to cloud log aggregation with rotation/retention policies.
- **Backup & Restore:**
  - PostgreSQL: schedule automated `pg_dump` / managed snapshots on `autoops_pgdata` before upgrades.
  - Workspaces: back up persistent volume `autoops_workspaces`.
- **Rollback & Recovery:** Roll back container image tag, run `alembic downgrade <prev_rev>` only if schema changes were backward-incompatible, and verify `/api/v1/ready` returns `200 OK`.

## 8. Known Limitations & Multi-Worker Constraints
- **Single-Worker Constraint (`--workers 1`):** Rate limiting (`SlidingWindowRateLimiter`), login brute-force tracking (`LoginAttemptTracker`), revoked access-token `jti` store, `ModelInferenceMonitor`, and `InvestigationExecutor` (`ThreadPoolExecutor`) are currently in-process per worker. Horizontal multi-worker scaling requires external shared state (e.g., Redis) and a distributed task queue.
- **Docker Verification Status:** Docker Desktop with WSL2 was installed and verified locally. Backend and frontend images built successfully; Docker Compose services became healthy; frontend and backend readiness returned HTTP 200; PostgreSQL migration, persistence after restart, and backup/restore into a separate test database were verified. GitHub-hosted CI execution remains pending.

