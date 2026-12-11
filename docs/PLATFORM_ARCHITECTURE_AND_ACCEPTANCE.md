# AutoOps AI – Intelligent Software Engineering Platform

**Final Platform Architecture, Integration & Acceptance Documentation (Phase 13.7)**

## 1. Product Overview & Complete Capabilities

**AutoOps AI – Intelligent Software Engineering Platform** provides an integrated, project-scoped engineering intelligence platform spanning:
- **Project, Workspace & Task Management** (Phases 9–10): Multi-project RBAC, authorized local/repo workspaces, engineering tasks, and background investigation orchestration.
- **RAG, Embeddings & Evaluation** (Phases 7, 11.1–11.2, 12.2–12.4): Hybrid retrieval (BM25 + dense semantic vectors), configurable embedding resolution (`resolve_embedding_model`), ML/DL/NLP log & error intelligence, ModelRegistry lifecycle & MLOps tracking, and reproducible RAG/agent evaluation benchmarks.
- **GitHub Repository Intelligence** (Phase 13.1): Fernet-encrypted GitHub token storage, accessible repository/branch discovery, `.gitignore` + secret-aware source ingestion, and project-scoped RAG indexing.
- **Website URL Analysis & Discovery** (Phase 13.2): SSRF-hardened, IP-pinned HTTP/HTTPS crawling, `robots.txt`/`sitemap.xml` discovery, structured HTML/SPA extraction, and project-scoped RAG indexing.
- **Continuous Monitoring & Observability** (Phase 13.3): Bounded in-process request/latency telemetry (`MetricsCollector`), `[req=...]` log correlation, secret/PAT redaction, periodic health evaluation (`ContinuousMonitorLoop`), and deduplicated incident lifecycle (`MonitoringIncident`, `MonitoringSnapshot`).
- **Log Intelligence & Performance Testing** (Phase 13.4): Normalized log ingestion, error signature grouping, anomaly/spike detection, API/DB/task performance analysis, and bounded authorized load testing (`PerformanceTestingExecutor`).
- **Autonomous Investigation & Root-Cause Analysis** (Phase 13.5): Cross-module evidence correlation (`AutonomousRCAService`), chronological incident timelines, ranked hypotheses with supporting/contradicting evidence, confidence explanations, and safety-classified recommendations.
- **Autonomous Code Remediation & Self-Healing** (Phase 13.6): Evidence-backed patch generation, allowlisted automated validation (`ast.parse`, secret scan, bounded `pytest`), mandatory human approval, stale-file SHA-256 conflict detection, `SafePatcher` application, rollback, and audit trail.

## 2. Technology Stack

- **Backend:** Python 3.12, FastAPI, Pydantic v2, SQLAlchemy 2.0, Alembic, Argon2id (`argon2-cffi`), JWT (`python-jose`), Fernet (`cryptography`), PyTorch / scikit-learn (ML/DL models).
- **Frontend:** React 18+, TypeScript, Vite, Tailwind CSS, React Router, TanStack Query, Axios, Recharts, Lucide React, React Hook Form + Zod.
- **Database & Deployment:** SQLite (local development/testing), PostgreSQL 16 (Docker Compose), Nginx static frontend serving, Docker & Docker Compose.

## 3. Architecture & Module Relationships

- **API Layer (`backend/api/v1/`):** Aggregates `health`, `status`, `auth`, `memberships`, `projects`, `tasks`, `reports`, `approvals`, `audit`, `evaluations`, `intelligence`, `github`, `websites`, `monitoring`, `log_perf`, and `remediations`.
- **Workflows & Services (`backend/workflows/`, `backend/monitoring/`):** `InvestigationExecutor`, `WebsiteAnalysisExecutor`, `PerformanceTestingExecutor`, `ContinuousMonitorLoop`, `GitHubRepositoryService`, `WebsiteAnalysisService`, `LogIntelligenceService`, `PerformanceAnalysisService`, `AutonomousRCAService`, and `AutonomousRemediationService`.
- **Database & Migrations (`backend/db/`):** SQLAlchemy ORM models with `before_flush` cross-project boundary enforcement (`backend/db/models/__init__.py`) and linear Alembic migrations from `03657124bf26` through `a1b2c3d4e5f6`.
- **Frontend (`frontend/src/`):** Unified `ProjectDetailPage.tsx` integrating `GitHubRepositoriesPanel`, `WebsitesPanel`, `MonitoringPanel`, `LogPerfPanel`, `AutonomousRCAPanel`, and `RemediationPanel`, alongside dedicated `/dashboard`, `/projects`, `/tasks`, `/investigations`, `/reports`, `/approvals`, `/evaluations`, and `/audit` views.

## 4. Security & Approval Workflows

- **Authentication & RBAC:** Argon2id password hashing, HS256/384/512 JWTs with issuer/type/revocation validation, refresh-token rotation, login brute-force lockout, and project-scoped roles (`owner`, `maintainer`, `developer`, `viewer`).
- **SSRF & Workspace Safety:** Blocks localhost/private/CGNAT/link-local/cloud-metadata IPs, pins TCP/TLS to resolved IPs, re-validates redirects, restricts ports to 80/443, enforces `AuthorizedWorkspace` path confinement, and blocks protected files (`.env*`, `.git/*`, `alembic.ini`, `docker-compose.*`, `Dockerfile*`, key/cert files).
- **Prompt Injection & Secret Protection:** Neutralizes `</evidence_chunk>` delimiters via `sanitize_untrusted_text()` across repository chunks, website text, and logs; masks passwords, DB URLs, JWTs, GitHub PATs, and API keys in logs (`SanitizingFormatter`) and stored entries.
- **Human-in-the-Loop Remediation:** No patch is ever auto-approved or auto-applied; stale-file SHA-256 checks prevent overwriting concurrent changes; rollback restores original files via `SafePatcher`.

## 5. Docker Deployment & Configuration

- Services in `docker-compose.yml`:
  - `db`: `postgres:16-alpine` with `autoops_pgdata` persistent volume and `pg_isready` healthcheck.
  - `backend`: `Dockerfile.backend` running `alembic upgrade head && uvicorn backend.app:app --host 0.0.0.0 --port 8000`, `autoops_workspaces` persistent volume (`/app/workspaces` + `/app/workspaces/.rag_indexes`), healthcheck on `/api/v1/ready`.
  - `frontend`: `frontend/Dockerfile` serving the production Vite build on port `80`.
- See `.env.example` for all required and optional `AUTOOPS_*` environment variables.

## 6. Local Development & Startup Instructions

```powershell
# Backend (local SQLite)
py -3.12 -m alembic upgrade head
py -3.12 -m uvicorn backend.app:app --reload --port 8000

# Frontend (Vite dev server)
Set-Location frontend
npm install
npm run dev
```

## 7. Known Limitations & External Dependencies

- **Live External Credentials:** Live GitHub API calls require user-supplied GitHub tokens; live hosted LLM inference requires `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY` with `AUTOOPS_LLM_PROVIDER` set accordingly (never silently falling back to mock).
- **Browser Rendering:** Client-only JS SPAs are flagged (`spa_shell` + warning) rather than executed in a headless browser because Playwright/Chromium is not installed in the backend runtime.
- **Per-Query SQL Timing & Host Memory:** SQLAlchemy per-query timings report `unavailable_not_instrumented`; host memory percentage reports `unavailable` when `psutil` is not installed.

## 8. Backup & Recovery Considerations

- Back up PostgreSQL volume `autoops_pgdata` (`pg_dump`) and `autoops_workspaces` (`/app/workspaces/.rag_indexes` + local workspaces) before running `alembic upgrade head` in production.
- All Phase 13 migrations (`a7c9e21b4f08` → `c4d8f912a301` → `d9e4a1b2c3f4` → `e1f2a3b4c5d6` → `f2a3b4c5d6e7` → `a1b2c3d4e5f6`) include reversible `downgrade()` steps.
