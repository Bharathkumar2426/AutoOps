# AutoOps AI — Phase 13.4: Log Intelligence & Performance Testing

## Architecture & Integration

Phase 13.4 builds directly on Phase 13.3 (`MetricsCollector`, `MonitoringIncident`, `MonitoringSnapshot`), Phase 12.2 (`log_analyzer.parse_log_line`), Phase 11.3 (`sanitize_untrusted_text`), and Phase 13.2 (`safe_http_fetch` SSRF protections):

- **Log Ingestion & Normalization** (`backend/workflows/log_intelligence_service.py`):
  - Accepts structured JSON objects, JSON lines, AutoOps formatted logs (`[req=...]`), and plaintext log lines (`parse_log_line` + regex fallback).
  - Masks passwords, DB URL credentials, JWTs, GitHub PATs, and API keys; neutralizes prompt-injection delimiters (`</evidence_chunk>`).
  - Classifies entries into `database`, `timeout`, `auth`, `network`, `resource`, `validation`, `runtime_exception`, or `general`, and computes normalized `signature_hash` values for error grouping.
  - Enforces bounded batch size (`AUTOOPS_LOG_MAX_INGEST_BATCH`) and per-project retention (`AUTOOPS_LOG_RETENTION_PER_PROJECT`).
- **Anomaly Detection & Correlation**:
  - Detects error-rate spikes vs baseline, recurring failure bursts (`>= 3` occurrences), and correlated background task failures + monitoring incidents.
  - Integrates into `InvestigationOrchestrationService._gather_project_evidence()` so investigations receive attributed `log:<service>` and `perf:<target_url>` evidence.
- **Performance Intelligence & Bounded Load Testing** (`backend/workflows/performance_service.py`):
  - Analyzes per-endpoint latency/errors (`MetricsCollector`), DB readiness & pool stats (explicitly marking `query_timings_status: "unavailable_not_instrumented"` rather than inventing query timings), and background run durations.
  - Executes authorized bounded load tests (`PerformanceTestingExecutor`) targeting only `internal_health` or a `ProjectWebsite` registered under the same project (subject to SSRF & hard caps: `max_requests=50`, `max_concurrency=5`, `max_timeout=10s`, `max_duration=30s`).

## Database Migration

- Revision: `f2a3b4c5d6e7_log_intelligence_and_perf.py` (revises `e1f2a3b4c5d6`).
- Tables: `log_entries`, `performance_test_runs`.

## API Endpoints (`/api/v1`)

- `POST /projects/{project_id}/logs/ingest` (`WORKSPACE_MANAGE`)
- `GET /projects/{project_id}/logs` (`PROJECT_READ`)
- `GET /projects/{project_id}/logs/error-groups` (`PROJECT_READ`)
- `GET /projects/{project_id}/logs/anomalies` (`PROJECT_READ`)
- `GET /projects/{project_id}/performance/analysis` (`PROJECT_READ`)
- `POST /projects/{project_id}/performance/tests` (`WORKSPACE_MANAGE`, `202`)
- `GET /projects/{project_id}/performance/tests` (`PROJECT_READ`)
- `GET /projects/{project_id}/performance/tests/{test_id}` (`PROJECT_READ`)
- `GET /projects/{project_id}/diagnostics/correlated` (`PROJECT_READ`)

## Known Limitations

- Per-query SQL timing breakdown is not instrumented at the SQLAlchemy engine level (`query_timings_status: "unavailable_not_instrumented"`).
- Performance testing is intentionally capped (`<= 50` requests, `<= 5` concurrency) to prevent accidental overload or external abuse.
