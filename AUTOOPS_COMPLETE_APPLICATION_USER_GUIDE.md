# AutoOps AI — Complete Application Navigation, Feature Mapping & User Operation Guide

**Product:** AutoOps AI – Intelligent Software Engineering Platform  
**Repository:** `D:\projects\AutoOps`  
**Target Deployment:** `http://localhost/` (Docker Compose: Frontend Nginx `:80`, Backend FastAPI `:8000`, PostgreSQL 16 `:5432`)

---

## 1. Complete Frontend Navigation & Screen Inventory

**Entry Point & Router:**
- Application Shell: `frontend/src/layouts/AppShellLayout.tsx` (`AppShellLayout`)
- Router Configuration: `frontend/src/routes/AppRouter.tsx` (`AppRouter`)
- Auth Guards: `frontend/src/routes/PublicOnlyRoute.tsx`, `frontend/src/routes/ProtectedRoute.tsx`

### Global Sidebar & Header Navigation (`AppShellLayout`)
- **Sidebar (`NAV_ITEMS`):** Dashboard (`/dashboard`), Projects (`/projects`), Workspaces (`/workspaces`), Tasks (`/tasks`), Investigations (`/investigations`), Reports (`/reports`), Approvals (`/approvals`), Evaluations (`/evaluations`), Audit Trail (`/audit`), Settings (`/settings`).
- **Header:** Page title, dynamic breadcrumb trail, Dark/Light theme toggle, and user profile menu (display name, email, role, Logout).

### Screen-by-Screen Reference

| Screen Name | Route | Access Path from Dashboard | Component & File | Purpose | Actions | Prerequisites | Backend API | Empty State | Success State | Error State |
|---|---|---|---|---|---|---|---|---|---|---|
| **Sign In** | `/login` | Redirected when unauthenticated | `LoginPage` (`frontend/src/pages/LoginPage.tsx`) | Authenticate user & obtain in-memory JWT | Email + password form, `Sign In`, link to `/register` | Registered account | `POST /api/v1/auth/login` | Empty form | Navigates to `/dashboard` | Inline validation or API error banner |
| **Register** | `/register` | Click `Register` on `/login` | `RegisterPage` (`frontend/src/pages/RegisterPage.tsx`) | Create new user account (default `developer` role) | Display name, email, password form, `Create Account` | None | `POST /api/v1/auth/register` | Empty form | Redirects / logs into `/dashboard` | Inline Zod validation or 409/400 banner |
| **Platform Dashboard** | `/dashboard` | Default landing route after login | `DashboardPage` (`frontend/src/pages/DashboardPage.tsx`) | System status, project/workspace/task/report/approval KPIs, Recharts overview | `New Project`, `New Task`, `Investigate` quick action, links to projects/tasks/reports/approvals | Authenticated user | `GET /api/v1/status`, `GET /api/v1/projects`, per-project `workspaces`, `tasks`, `reports`, `approvals` | Zero-count cards & empty prompts | Live KPIs, charts & recent activity | Error card via `normalizeApiError` |
| **Projects** | `/projects` | Sidebar -> `Projects` | `ProjectsPage` (`frontend/src/pages/ProjectsPage.tsx`) | List, search, create projects | Search input, `New Project` (`ProjectFormDialog`), click project name -> `/projects/:projectId` | `CREATE_PROJECT` to create; `PROJECT_READ` to view | `GET /api/v1/projects`, `POST /api/v1/projects` | `"No projects found"` | Project added to list | Inline error banner |
| **Project Workspace (Unified Hub)** | `/projects/:projectId` | `Projects` -> click project | `ProjectDetailPage` (`frontend/src/pages/ProjectDetailPage.tsx`) | Unified engineering hub hosting Workspaces, Tasks, GitHub, Websites, Monitoring, Logs/Perf, Autonomous RCA, Remediation & Ingestion | `Edit Project`, `New Workspace`, `New Task`, `Investigate`, plus all nested panels below | Project membership (`PROJECT_READ`+; `WORKSPACE_MANAGE` / `APPROVAL_REVIEW` for mutations) | `GET /api/v1/projects/{id}`, `PATCH /api/v1/projects/{id}`, `workspaces`, `tasks`, plus all Phase 13 panel APIs | Per-section empty messages | Updates queried panels & status badges | Per-panel error alert |
| **Workspaces** | `/workspaces` | Sidebar -> `Workspaces` | `WorkspacesPage` (`frontend/src/pages/WorkspacesPage.tsx`) | Cross-project workspace listing & creation | Filter/select project, `New Workspace` (`WorkspaceFormDialog`) | `WORKSPACE_MANAGE` to create | `GET /api/v1/projects/{id}/workspaces`, `POST /api/v1/projects/{id}/workspaces` | Empty workspace message | Workspace card displayed | Error banner |
| **Engineering Tasks** | `/tasks` | Sidebar -> `Tasks` | `TasksPage` (`frontend/src/pages/TasksPage.tsx`) | Cross-project task list, filter, create, trigger investigation | Search/status/priority filters, `New Task` (`TaskFormDialog`), `Investigate` | `TASK_CREATE`, `AGENT_RUN_EXECUTE` | `GET /api/v1/projects/{id}/tasks`, `POST /api/v1/projects/{id}/tasks`, `POST /api/v1/tasks/{id}/investigate` | `"No tasks found"` | Task created / investigation queued | Error banner |
| **Engineering Task Detail** | `/tasks/:taskId` | `Tasks` or `ProjectDetailPage` -> click task | `TaskDetailPage` (`frontend/src/pages/TaskDetailPage.tsx`) | Task metadata, edit, run history, report links | `Edit Task`, `Start Investigation`, links to `/investigations/:runId` and `/reports/:reportId` | `PROJECT_READ` / `TASK_UPDATE` | `GET /api/v1/tasks/{id}`, `PATCH /api/v1/tasks/{id}`, `GET /api/v1/tasks/{id}/runs`, `GET /api/v1/tasks/{id}/reports` | No runs/reports yet | Run queued & status polled | Error card |
| **Investigations** | `/investigations` | Sidebar -> `Investigations` | `InvestigationsPage` (`frontend/src/pages/InvestigationsPage.tsx`) | List & filter investigation runs across projects | Status/project filter, click run -> `/investigations/:runId` | `AGENT_RUN_VIEW` | `GET /api/v1/projects/{id}/tasks`, `GET /api/v1/tasks/{id}/runs` | No runs found | Displays run list | Error banner |
| **Investigation Run Details** | `/investigations/:runId` | `Investigations` -> click run | `InvestigationDetailPage` (`frontend/src/pages/InvestigationDetailPage.tsx`) | Live run status polling (`queued`/`running`), agent activity, link to report | Auto-polls while active; link to `/reports/:reportId` | `AGENT_RUN_VIEW` | `GET /api/v1/runs/{runId}` | Run metadata | Stops polling on terminal state (`completed`/`failed`) | Error card |
| **Investigation Reports** | `/reports` | Sidebar -> `Reports` | `ReportsPage` (`frontend/src/pages/ReportsPage.tsx`) | List investigation reports across projects | Filter by project/type, click report -> `/reports/:reportId` | `REPORT_VIEW` | `GET /api/v1/projects/{id}/reports` | No reports found | Displays report list | Error banner |
| **Investigation Report Detail** | `/reports/:reportId` | `Reports` or `AutonomousRCAPanel` -> `Latest Report` | `ReportDetailPage` (`frontend/src/pages/ReportDetailPage.tsx`) | Full RCA (`RootCauseAnalysisPanel` + `EvidenceExplorer`: ranked hypotheses, timeline, evidence snippets, limitations) | Search/filter evidence, `View Agent Run`, `View Task` | `REPORT_VIEW` | `GET /api/v1/reports/{reportId}` | Empty evidence/limitations text | Renders parsed RCA & evidence | Error card |
| **Approval Center** | `/approvals` | Sidebar -> `Approvals` | `ApprovalsPage` (`frontend/src/pages/ApprovalsPage.tsx`) | List, search, and filter `patch_apply` approvals | Filter by status/project, click approval -> `/approvals/:approvalId` | `PROJECT_READ` | `GET /api/v1/projects/{id}/approvals` | No approvals found | Displays approval queue | Error banner |
| **Approval Details** | `/approvals/:approvalId` | `Approvals` -> click approval | `ApprovalDetailPage` (`frontend/src/pages/ApprovalDetailPage.tsx`) | Read-only patch diff, Approve/Reject, Execute Approved Patch, Rollback | `Approve`, `Reject`, `Execute Patch`, `Rollback` (with confirmation) | `APPROVAL_REVIEW` | `GET /api/v1/approvals/{id}`, `POST .../decision`, `POST .../execute`, `POST .../rollback` | N/A | Updates status & shows execution/rollback result | 403/409/400 error banner |
| **AI & Agent Evaluations** | `/evaluations` | Sidebar -> `Evaluations` | `EvaluationsPage` (`frontend/src/pages/EvaluationsPage.tsx`) | RAG & Agent benchmark evaluation runs & comparison charts | Select project/dataset/mode, `Run Evaluation` (with confirmation), click run -> `/evaluations/:evaluationId` | `PROJECT_READ` / `WORKSPACE_MANAGE` | `GET/POST /api/v1/projects/{id}/evaluations/*` | Empty run history | Benchmark metrics & Recharts comparison | Error banner |
| **Evaluation Report** | `/evaluations/:evaluationId` | `Evaluations` -> click run | `EvaluationDetailPage` (`frontend/src/pages/EvaluationDetailPage.tsx`) | Per-query/scenario metrics, pass/fail thresholds | Inspect detailed scores | `PROJECT_READ` | `GET /api/v1/projects/{id}/evaluations/{id}` | Unavailable metric labels | Detailed breakdown | Error card |
| **Audit Trail** | `/audit` | Sidebar -> `Audit Trail` | `AuditTrailPage` (`frontend/src/pages/AuditTrailPage.tsx`) | Project-scoped audit event history | Filter by project/action | `PROJECT_READ` | `GET /api/v1/projects/{id}/audit-events` | No audit events | Displays actor, action, resource, timestamp | Error banner |
| **Settings** | `/settings` | Sidebar -> `Settings` | `SettingsPage` (`frontend/src/pages/SettingsPage.tsx`) | View profile (`GET /api/v1/auth/me`) & toggle Dark/Light theme | `Refresh Profile`, `Switch to Light/Dark` | Authenticated user | `GET /api/v1/auth/me` | N/A | Refreshes profile / toggles theme | N/A |
| **Unauthorized / 404** | `/unauthorized`, `*` | Failed RBAC or unknown path | `UnauthorizedPage`, `NotFoundPage` | Access denied or route not found | Link back to `/dashboard` | Any | None | Static message | Static message | Static message |

---

## 2. Phase-by-Phase UI Location & Feature Mapping

### Phases 1–11.4 & 12
- **Auth & RBAC:** `/login`, `/register`, `/settings`, `ProtectedRoute`, `PublicOnlyRoute` (`frontend/src/context/AuthContext.tsx`).
- **Projects, Workspaces, Tasks, Reports, Approvals, Evaluations, Audit:** Accessible from the left sidebar (`/projects`, `/workspaces`, `/tasks`, `/investigations`, `/reports`, `/approvals`, `/evaluations`, `/audit`).
- **Operational Intelligence (Phase 12.2–12.4):** Backend APIs (`/api/v1/intelligence/*`) are consumed internally by `InvestigationOrchestrationService`; there is no standalone MLOps model-registry page in the sidebar.

### Phase 13.1 — Repository Ingestion & GitHub Integration
- **Location:** `ProjectDetailPage` (`/projects/:projectId`) -> **`GitHubRepositoriesPanel`** (`frontend/src/features/projects/GitHubRepositoriesPanel.tsx`).
- **How it works:**
  1. Paste a GitHub PAT (fine-grained PAT with `Contents: Read-only`, `Metadata: Read-only`) into the token input and click **Connect GitHub** (`POST /api/v1/github/connect`). Tokens are encrypted at rest via Fernet (`AUTOOPS_ENCRYPTION_KEY`) and never returned in responses.
  2. Search accessible repositories (`GET /api/v1/github/repositories`), select a branch, and click **Connect to Project** (`POST /api/v1/projects/{project_id}/repositories`).
  3. Click **Ingest & Index** (`POST /api/v1/projects/{project_id}/repositories/{repo_id}/ingest`) to filter `.env`/binaries/`node_modules`, sanitize chunks, and persist embeddings via `resolve_embedding_model()`.
  4. Status badges (`NOT INDEXED`, `INDEXED`, `FAILED`) and file/chunk counts update automatically; indexed chunks are queried automatically during task investigations.

### Phase 13.2 — Website URL Analysis & Application Discovery
- **Location:** `ProjectDetailPage` (`/projects/:projectId`) -> **`WebsitesPanel`** (`frontend/src/features/projects/WebsitesPanel.tsx`).
- **How it works:**
  1. Enter a public `http://` or `https://` URL and click **Add Website** (`POST /api/v1/projects/{project_id}/websites`). Private/localhost/metadata IPs are blocked by backend SSRF validation.
  2. Click **Analyze** or **Re-analyze** (`POST .../websites/{website_id}/analyze`, `202 Accepted`). UI polls every 2s while `queued`/`running`.
  3. Click a registered website row to inspect **Discovery Details**: technology indicators, discovery warnings (including SPA shell warnings), and discovered pages (`page_category`, HTTP status, headings/links/forms/images counts).
  4. Click the trash icon -> **Confirm Remove** to delete the website association and its RAG index.
  5. Indexed website content is automatically retrieved by `InvestigationOrchestrationService`.

### Phase 13.3 — Continuous Monitoring & Observability
- **Location:** `ProjectDetailPage` (`/projects/:projectId`) -> **`MonitoringPanel`** (`frontend/src/features/projects/MonitoringPanel.tsx`).
- **How it works:**
  - Displays `overall_status` badge (`HEALTHY`, `DEGRADED`, `UNHEALTHY`), API request count & 5xx error rate, Avg/P95 latency, DB readiness latency & active runs, CPU/Memory (or `Unavailable`), a Recharts **P95 Latency Trend** line chart, and **Recent Incidents** (`open`/`resolved`, severity, occurrence count).
  - Click **Run Health Check** (`POST /api/v1/projects/{project_id}/monitoring/evaluate`) to trigger an immediate evaluation.

### Phase 13.4 — Log Intelligence & Performance Testing
- **Location:** `ProjectDetailPage` (`/projects/:projectId`) -> **`LogPerfPanel`** (`frontend/src/features/projects/LogPerfPanel.tsx`).
- **Available in UI:**
  - Paste plaintext or JSON log lines -> **Ingest & Analyze Logs** (`POST .../logs/ingest`).
  - Search & filter normalized logs by severity (`CRITICAL`, `ERROR`, `WARNING`, `INFO`).
  - View **Detected Anomalies** and **Recurring Error & Warning Groups** (category, count, confidence, hypothesis).
  - View API P50/P95/P99 latency, throughput RPS, honest `unavailable_not_instrumented` DB query timing status, and **Run Perf Test** against `internal_health` with configurable request count (`1–50`) and concurrency (`1–5`), plus Recharts P95 bar chart.
- **API-Only in Phase 13.4:**
  - Targeting a `registered_website` in `POST .../performance/tests` (UI hardcodes `target_type: 'internal_health'`).
  - `GET /api/v1/projects/{project_id}/diagnostics/correlated` (used by backend; not called directly by a dedicated UI widget).

### Phase 13.5 — Autonomous Investigation & Root-Cause Analysis
- **Locations:**
  1. `ProjectDetailPage` (`/projects/:projectId`) -> **`AutonomousRCAPanel`** (`frontend/src/features/projects/AutonomousRCAPanel.tsx`) — calls `GET /api/v1/projects/{project_id}/investigations/autonomous-summary`, showing ranked hypotheses, confidence %, prioritized safety-classified recommendations, and a **Latest Report** link.
  2. `ReportDetailPage` (`/reports/:reportId`) -> **`RootCauseAnalysisPanel`** (`frontend/src/features/investigations/RootCauseAnalysisPanel.tsx`) & **`EvidenceExplorer`** — displays executive summary, confidence, confirmed findings, **Ranked Root-Cause Hypotheses** (supporting & contradicting evidence), **Chronological Incident Timeline**, **Limitations & Missing Evidence**, and **Unresolved Questions**.
- **Initiating an Investigation:** From `DashboardPage`, `TasksPage`, `TaskDetailPage`, or `ProjectDetailPage` -> Engineering Tasks table -> click **Investigate** (`POST /api/v1/tasks/{task_id}/investigate`).

### Phase 13.6 — Autonomous Code Remediation & Self-Healing
- **Location:** `ProjectDetailPage` (`/projects/:projectId`) -> **`RemediationPanel`** (`frontend/src/features/projects/RemediationPanel.tsx`).
- **UI Actions Available:**
  - View remediation proposal selector pills (`target_file_path` + status badge).
  - Inspect rationale, expected outcome, risk & impact, validation status (`passed`/`failed`/`partial`/`unavailable`), and read-only **Proposed Diff**.
  - When `pending_approval`: click **Approve Fix** or **Reject** (`POST .../remediations/{id}/decision`). (`Approve Fix` is disabled if `validation_status === 'failed'`).
  - When `approved`: click **Apply Approved Patch** (`POST .../remediations/{id}/apply`).
  - When `applied`: click **Rollback Patch** (`POST .../remediations/{id}/rollback`).
  - Linked `ApprovalRequest`s also appear in `/approvals` and `/approvals/:approvalId`, and lifecycle events appear in `/audit`.
- **CRITICAL UI GAP (API-Only Action):**
  - **Generating/Proposing a Remediation** (`POST /api/v1/projects/{project_id}/remediations/propose`) has a service method (`remediationService.proposeRemediation`), **but no button or form in `RemediationPanel.tsx` or `ReportDetailPage.tsx` invokes it yet**. Proposals must currently be created via the backend API (e.g., Swagger `/docs` when enabled or `curl`/PowerShell `Invoke-RestMethod`), after which they immediately appear in `RemediationPanel` for approval, application, and rollback.
- **Prerequisites for Remediation:**
  1. A completed `InvestigationReport` in the project.
  2. The originating `EngineeringTask` must be linked to a `Workspace` with a valid `configuration.root_path` on the backend host/container.
  3. User must hold `APPROVAL_REVIEW` permission (`admin` or `project_owner` role).
  4. Target file must exist inside `AuthorizedWorkspace` and not be protected (`.env*`, `.git/*`, `alembic.ini`, `docker-compose.*`, `Dockerfile*`, `*.pem`, `*.key`).

### Phase 13.7 — Unified Product Integration
- `ProjectDetailPage` (`/projects/:projectId`) unifies Workspaces, Engineering Tasks, `GitHubRepositoriesPanel`, `WebsitesPanel`, `MonitoringPanel`, `LogPerfPanel`, `AutonomousRCAPanel`, `RemediationPanel`, and `ProjectIngestionPanel` on one project-scoped page. Global sidebar navigation remains unchanged (10 top-level links).

---

## 3. Exact Frontend Navigation Tree

```text
/ (redirects to /dashboard)
├── /login (PublicOnlyRoute -> LoginPage)
├── /register (PublicOnlyRoute -> RegisterPage)
└── ProtectedRoute -> AppShellLayout
    ├── /dashboard (DashboardPage)
    ├── /projects (ProjectsPage)
    │   └── /projects/:projectId (ProjectDetailPage)
    │       ├── Header (Edit Project)
    │       ├── Workspaces (New Workspace)
    │       ├── Engineering Tasks (New Task, Investigate)
    │       ├── GitHubRepositoriesPanel (Phase 13.1)
    │       ├── WebsitesPanel (Phase 13.2)
    │       ├── MonitoringPanel (Phase 13.3)
    │       ├── LogPerfPanel (Phase 13.4)
    │       ├── AutonomousRCAPanel (Phase 13.5 -> link to /reports/:reportId)
    │       ├── RemediationPanel (Phase 13.6)
    │       └── ProjectIngestionPanel (Client-side file validator; no upload API)
    ├── /workspaces (WorkspacesPage)
    ├── /tasks (TasksPage)
    │   └── /tasks/:taskId (TaskDetailPage -> links to /investigations/:runId, /reports/:reportId)
    ├── /investigations (InvestigationsPage)
    │   └── /investigations/:runId (InvestigationDetailPage -> link to /reports/:reportId)
    ├── /reports (ReportsPage)
    │   └── /reports/:reportId (ReportDetailPage: RootCauseAnalysisPanel + EvidenceExplorer)
    ├── /approvals (ApprovalsPage)
    │   └── /approvals/:approvalId (ApprovalDetailPage: Approve/Reject/Execute/Rollback)
    ├── /evaluations (EvaluationsPage)
    │   └── /evaluations/:evaluationId (EvaluationDetailPage)
    ├── /audit (AuditTrailPage)
    ├── /settings (SettingsPage: Profile + Dark/Light Theme)
    └── /unauthorized (UnauthorizedPage)
* (NotFoundPage)
```

---

## 4. Step-by-Step User Operation Guide from `http://localhost/`

1. **Open `http://localhost/`** — Redirects to `http://localhost/login` if unauthenticated.
2. **Register / Log In** — Click **Register** (or use existing credentials), submit email & strong password (`StrongPass123!`). Note: newly registered users receive platform role `developer` by default (see Section 5 for approval permissions).
3. **Inspect Dashboard** — Review total projects, workspaces, tasks, reports, approvals, and backend subsystem status.
4. **Create a Project** — Click **New Project** on `/dashboard` (or go to `/projects` -> **New Project**), enter a name, and submit.
5. **Open Project Detail** — Click the project name to open `/projects/:projectId`.
6. **Configure a Workspace** — In **Workspaces**, click **New Workspace**, provide a name and `root_path` (e.g., `/app/workspaces/demo_repo` inside the backend container) if you plan to run local workspace indexing or remediation.
7. **Connect GitHub (Optional; requires real PAT)** — In **GitHub Repositories**, paste a read-only GitHub PAT -> **Connect GitHub**, select a repo & branch -> **Connect to Project**, then click **Ingest & Index**.
8. **Register & Analyze a Website** — In **Website URL Analysis & Discovery**, enter a public `https://` URL -> **Add Website**, then click **Analyze**. Wait for status `ANALYZED` and click the row to view discovered pages, categories, technologies, and warnings.
9. **Inspect Monitoring** — In **Continuous Monitoring & Observability**, review health badge, API metrics, P95 trend chart, and incidents; click **Run Health Check** to force an immediate evaluation.
10. **Ingest Logs & Run Performance Test** — In **Log Intelligence & Performance Testing**, paste log lines -> **Ingest & Analyze Logs**, inspect error groups & anomalies, set requests (`10`) & concurrency (`2`) -> **Run Perf Test**.
11. **Start an Investigation** — In **Engineering Tasks**, click **New Task**, fill title/description/workspace -> submit, then click **Investigate** on the task row.
12. **Review RCA Results** — Scroll to **Autonomous Root-Cause Analysis** and click **Latest Report** (or open `/reports` -> click report) to inspect `RootCauseAnalysisPanel` (ranked hypotheses, timeline, evidence, limitations) and `EvidenceExplorer`.
13. **Generate a Remediation Proposal (API Step)** — Because `RemediationPanel` does not yet have a "Propose Remediation" button, call `POST http://localhost:8000/api/v1/projects/{project_id}/remediations/propose` with Bearer token and `{"report_id": "<report_id>", "target_file_path": "<relative_file_in_workspace>"}` (requires `admin` or `project_owner` role).
14. **Approve, Apply & Rollback Remediation in UI** — Refresh `/projects/:projectId`, inspect **Autonomous Code Remediation & Self-Healing**, review validation status & unified diff, click **Approve Fix** -> **Apply Approved Patch** -> verify file change -> click **Rollback Patch** to restore the original file.
15. **Inspect Approvals & Audit History** — Open `/approvals` to see linked `patch_apply` approval records and `/audit` to verify `remediation.proposed`, `remediation.approved`, `remediation.applied`, and `remediation.rolled_back` events.

---

## 5. User Roles & Permissions (`backend/security/rbac.py`)

- **Roles (`PlatformRole` / `ProjectRole`):** `admin` (platform-wide), `project_owner`, `developer` (default on `/register`), `viewer`.
- **Important Project Ownership Rule:** When a user creates a project (`POST /api/v1/projects`), they become that project's `project_owner` (`ProjectMember` / `owner_user_id`), granting them all project-scoped permissions including `WORKSPACE_MANAGE` and `APPROVAL_REVIEW` **within that project**, even if their platform-wide role is `developer`!
- **Permission Matrix:**
  - `viewer`: `PROJECT_READ`, `AGENT_RUN_VIEW`, `REPORT_VIEW` (read-only across projects they belong to).
  - `developer` (as project member): viewer permissions + `TASK_CREATE`, `TASK_UPDATE`, `AGENT_RUN_EXECUTE`, `REPORT_CREATE` (cannot manage workspaces, connect GitHub repos to projects, ingest logs/websites, run perf tests, or approve/apply remediations).
  - `project_owner` / `admin`: all project permissions including `PROJECT_MANAGE`, `MANAGE_MEMBERS`, `WORKSPACE_MANAGE` (GitHub repo connect/ingest, website register/analyze, log ingest, perf test, monitoring evaluate), and `APPROVAL_REVIEW` (propose, approve/reject, apply, and rollback remediations & approvals).
- **Unauthorized UX:** Backend returns `403 Forbidden`; frontend displays the normalized error banner or routes to `/unauthorized`.

---

## 6. Environment & External Dependencies

- **Docker Services (`docker-compose.yml`):**
  - `db` (`postgres:16-alpine`, persistent volume `autoops_pgdata`)
  - `backend` (`Dockerfile.backend`, FastAPI on `127.0.0.1:8000`, persistent volume `autoops_workspaces` mounted at `/app/workspaces`)
  - `frontend` (`frontend/Dockerfile`, Nginx serving Vite build on `127.0.0.1:80`)
- **Required Env Vars:** `POSTGRES_PASSWORD`, `AUTOOPS_JWT_SECRET_KEY` (32+ chars in prod), `AUTOOPS_ENCRYPTION_KEY` (16+ chars in prod for GitHub PAT encryption).
- **Works Offline (No External Credentials):** Auth, Projects, Workspaces, Tasks, Investigations (`AUTOOPS_LLM_PROVIDER=mock`), Monitoring, Log Ingestion/Analysis, Internal Health Performance Testing, Autonomous RCA, and Local Workspace Remediation.
- **Requires Real External Credentials/Network:** Live GitHub discovery/ingestion (GitHub PAT), live hosted LLM providers (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`), and crawling live public websites.

---

## 7. Implemented vs. Missing / API-Only Feature Matrix

| Functionality | Backend Implemented | Frontend Implemented | Accessible from Localhost | Prerequisites | Status |
|---|---|---|---|---|---|
| Auth, Dashboard, Projects, Workspaces, Tasks, Investigations, Reports, Approvals, Evaluations, Audit, Settings | Yes | Yes | Yes | Authenticated user + project role | **Fully accessible through UI** |
| GitHub Connect, Repo Associate, Ingest & Status (13.1) | Yes | Yes (`GitHubRepositoriesPanel`) | Yes | Real GitHub PAT + `WORKSPACE_MANAGE` + `AUTOOPS_ENCRYPTION_KEY` | **Accessible through UI with prerequisites** |
| Website Register, Analyze, Re-analyze, Pages, Remove (13.2) | Yes | Yes (`WebsitesPanel`) | Yes | Public HTTP/HTTPS URL + `WORKSPACE_MANAGE` | **Accessible through UI with prerequisites** |
| Website Analysis History Table (`GET .../analyses`) (13.2) | Yes | Partial (reads latest warnings only) | Partial | Registered website | **Partially integrated** |
| Continuous Monitoring Overview, Trend Chart, Incidents, Evaluate (13.3) | Yes | Yes (`MonitoringPanel`) | Yes | Project membership | **Fully accessible through UI** |
| Log Ingestion, Search, Error Groups, Anomalies (13.4) | Yes | Yes (`LogPerfPanel`) | Yes | `WORKSPACE_MANAGE` to ingest | **Fully accessible through UI** |
| Performance Analysis & `internal_health` Perf Test (13.4) | Yes | Yes (`LogPerfPanel`) | Yes | `WORKSPACE_MANAGE` to run test | **Fully accessible through UI** |
| Performance Test targeting `registered_website` (13.4) | Yes | No (UI hardcodes `internal_health`) | No (API only) | Registered website + `WORKSPACE_MANAGE` | **API-only** |
| Correlated Diagnostics Endpoint (`GET .../diagnostics/correlated`) (13.4) | Yes | No dedicated UI call | No (API only) | Project membership | **API-only** |
| Autonomous RCA Summary & Report Timeline/Hypotheses (13.5) | Yes | Yes (`AutonomousRCAPanel`, `RootCauseAnalysisPanel`) | Yes | Completed investigation or project data | **Fully accessible through UI** |
| Propose Remediation (`POST .../remediations/propose`) (13.6) | Yes | Service method only (no UI button/form) | No (API only) | Completed report + local `Workspace` `root_path` + `APPROVAL_REVIEW` | **Backend implemented but no frontend access** |
| Approve, Reject, Apply, Rollback Remediation (13.6) | Yes | Yes (`RemediationPanel`) | Yes | Existing remediation proposal + `APPROVAL_REVIEW` | **Accessible through UI with prerequisites** |
| Local File/ZIP Upload Ingestion (`ProjectIngestionPanel`) (10.2) | No upload API | Client-side validation only | Partial (validation preview only) | No backend upload endpoint | **Partially integrated** |

---

## 8. Manual Acceptance Testing Checklist (`http://localhost/`)

| Test ID | Feature | Navigation Path | Test Data | User Action | Expected Result | Confirm Success | Failure Indicators |
|---|---|---|---|---|---|---|---|
| **MAT-01** | Auth & Dashboard | `http://localhost/register` -> `/dashboard` | Unique email, `StrongPass123!` | Register & sign in | Redirects to `/dashboard` | KPI cards & `operational` subsystems visible | 500/401 or blank loading |
| **MAT-02** | Project & Workspace | `/projects` -> `New Project` -> `/projects/:id` | Name: `MAT Project`, Workspace `root_path` | Create project & workspace | Project & workspace listed | Workspace card shows `root_path` | 422/403 error banner |
| **MAT-03** | Website Discovery | `/projects/:id` -> `WebsitesPanel` | `https://example.com` (and `http://127.0.0.1`) | Submit `127.0.0.1` (expect block), then `https://example.com` -> `Analyze` | SSRF blocked (`400`); public site analyzed | Status `ANALYZED`, pages listed | `127.0.0.1` accepted or stuck `running` |
| **MAT-04** | Monitoring | `/projects/:id` -> `MonitoringPanel` | None | Click `Run Health Check` | Evaluates health & refreshes metrics | `HEALTHY`/`DEGRADED` badge & DB OK shown | Error banner or 500 |
| **MAT-05** | Logs & Perf Test | `/projects/:id` -> `LogPerfPanel` | 3 error log lines; `10` reqs, `2` conc | Paste logs -> `Ingest & Analyze Logs`; click `Run Perf Test` | Logs listed, group & anomaly shown, perf test completes | Bar chart renders perf run | 400/500 or missing chart |
| **MAT-06** | Investigation & RCA | `/projects/:id` -> `Tasks` -> `Investigate` -> `/reports/:id` | Task title `Investigate pool` | Create task, click `Investigate`, open `Latest Report` | Run completes, report shows ranked hypotheses & timeline | `RootCauseAnalysisPanel` populated | Stuck `queued` or empty report |
| **MAT-07** | Remediation (API + UI) | API `POST .../remediations/propose` -> UI `/projects/:id` -> `RemediationPanel` | `report_id`, test file in workspace | Propose via API; in UI click `Approve Fix` -> `Apply Approved Patch` -> `Rollback Patch` | Status transitions `pending_approval` -> `approved` -> `applied` -> `rolled_back` | Workspace file modified & restored; `/audit` shows events | File not restored or 409/500 |

---

## 9. Source-Code Evidence Index

- **Router & Shell:** `frontend/src/routes/AppRouter.tsx`, `frontend/src/layouts/AppShellLayout.tsx`
- **RBAC:** `backend/security/rbac.py` (`PlatformRole`, `ProjectRole`, `Permission`, `PLATFORM_ROLE_PERMISSIONS`, `PROJECT_ROLE_PERMISSIONS`)
- **Project Hub & Panels:** `frontend/src/pages/ProjectDetailPage.tsx`, `GitHubRepositoriesPanel.tsx`, `WebsitesPanel.tsx`, `MonitoringPanel.tsx`, `LogPerfPanel.tsx`, `AutonomousRCAPanel.tsx`, `RemediationPanel.tsx`, `ProjectIngestionPanel.tsx`
- **Backend Routers:** `backend/api/v1/router.py`, `auth.py`, `projects.py`, `tasks.py`, `reports.py`, `approvals.py`, `audit.py`, `evaluations.py`, `github.py`, `websites.py`, `monitoring.py`, `log_perf.py`, `remediations.py`, `health.py`, `status.py`
