# AutoOps AI — Phase 13.3: Continuous Monitoring & Observability

## Architecture & Components

Phase 13.3 adds lightweight, bounded in-process observability and continuous health evaluation to **AutoOps AI**:

- **Telemetry Collector** (`backend/monitoring/collector.py` — `MetricsCollector`, `collect_system_resources`):
  - Thread-safe sliding window (`deque(maxlen=1000)`) tracking request count, 4xx/5xx error counts, error rate, HTTP status buckets (`2xx`/`3xx`/`4xx`/`5xx`), avg/p50/p95/p99 latency (ms), and recent slow requests (`>= monitoring_slow_request_ms`).
  - Collects CPU/memory via `psutil` when installed, or POSIX `os.getloadavg()` / explicit `unavailable` state when unavailable.
- **Request Tracing & Secret-Safe Logging** (`backend/logging.py`, `backend/middleware/request_id.py`):
  - `RequestIdMiddleware` binds `X-Request-ID` into `contextvars` so every log line includes `[req=<id>]`, and records request duration/status into `app.state.metrics_collector`.
  - `SanitizingFormatter` masks passwords, bearer tokens, DB URL credentials, JWTs, GitHub PATs (`github_pat_...`, `ghp_...`, etc.), and API key prefixes (`sk-...`, `AIza...`).
- **Continuous Monitor & Incident Lifecycle** (`backend/monitoring/monitor.py` — `ContinuousMonitorService`, `ContinuousMonitorLoop`):
  - Runs periodically in a managed daemon thread (`app.state.monitor_loop`), started and gracefully stopped in `create_app()` lifespan.
  - Evaluates DB connectivity (`SELECT 1`) & pool stats, executor readiness, API 5xx error rate, P95 latency, and memory utilization against configurable thresholds.
  - **Deduplication & Recovery:** Updates `occurrence_count` and `last_seen_at` on existing `open` incidents instead of creating duplicates, and automatically transitions incidents to `resolved` when metrics recover below threshold.
  - Retains bounded historical `MonitoringSnapshot` rows (`monitoring_snapshot_retention`).

## Database Migration

- Revision: `e1f2a3b4c5d6_monitoring_incidents.py` (revises `d9e4a1b2c3f4`).
- Tables: `monitoring_incidents`, `monitoring_snapshots`.

## API Endpoints (`/api/v1`)

| Method | Path | Permission | Purpose |
| --- | --- | --- | --- |
| `GET` | `/projects/{project_id}/monitoring/overview` | `PROJECT_READ` | Health, API metrics, resources, executor activity, snapshots & incidents |
| `GET` | `/projects/{project_id}/monitoring/incidents` | `PROJECT_READ` | Project & platform incident history (`?status=open|resolved`) |
| `POST` | `/projects/{project_id}/monitoring/evaluate` | `WORKSPACE_MANAGE` | Trigger on-demand health & threshold evaluation |

## Frontend Functionality

- [MonitoringPanel.tsx](file:///d:/projects/AutoOps/frontend/src/features/projects/MonitoringPanel.tsx) mounted in `ProjectDetailPage.tsx`:
  - Overall health badge, API request/5xx rate, avg/P95 latency, DB & executor status, CPU/memory (with explicit `Unavailable` state), Recharts P95 latency trend chart, incident list, and on-demand "Run Health Check" action.

## Configuration & Environment Variables

- `AUTOOPS_MONITORING_ENABLED` (default `true`)
- `AUTOOPS_MONITORING_INTERVAL_SECONDS` (default `30.0`)
- `AUTOOPS_MONITORING_ERROR_RATE_THRESHOLD` (default `0.10`)
- `AUTOOPS_MONITORING_P95_LATENCY_MS_THRESHOLD` (default `1500.0`)
- `AUTOOPS_MONITORING_SLOW_REQUEST_MS` (default `1000.0`)
- `AUTOOPS_MONITORING_MEMORY_PERCENT_THRESHOLD` (default `90.0`)
- `AUTOOPS_MONITORING_SNAPSHOT_RETENTION` (default `120`)

## Known Limitations

- Telemetry (`MetricsCollector`) is per-process in-memory; multi-worker deployments would require an external shared metrics store (e.g., Prometheus/Redis) for cross-worker aggregation.
- Memory percentage is reported as `unavailable` on platforms without `psutil` installed.
