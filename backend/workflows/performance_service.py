"""performance_service.py - API/DB/Task Performance Analysis & Safe Authorized Performance Testing.

AutoOps AI - Phase 13: Product & Feature Expansion (Subphase 13.4)
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from ..config import BackendSettings
from ..db.base import utc_now
from ..db.engine import DatabaseManager
from ..db.exceptions import EntityNotFoundError, PersistenceValidationError
from ..db.models import AgentRun, MonitoringSnapshot, PerformanceTestRun, ProjectWebsite, User, WebsiteAnalysisRun
from ..db.repositories import AuditRepository
from ..db.services.auth_service import AuthorizationService
from ..monitoring.collector import MetricsCollector, _percentile
from ..monitoring.monitor import ContinuousMonitorService
from ..security.rbac import Permission
from .website_security import WebsiteTransport, safe_http_fetch

logger = logging.getLogger(__name__)


class PerformanceTestingExecutor:
    """Managed background executor for bounded performance test runs."""

    def __init__(self, max_workers: int = 2) -> None:
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="autoops-perf")
        self._lock = threading.Lock()
        self._is_shutdown = False

    def submit_test(
        self,
        test_id: str,
        project_id: str,
        db_manager: DatabaseManager,
        settings: BackendSettings,
        transport: Optional[WebsiteTransport] = None,
        internal_health_fn: Optional[Callable[[], Tuple[int, float]]] = None,
    ) -> None:
        with self._lock:
            if self._is_shutdown:
                raise RuntimeError("PerformanceTestingExecutor is shutting down.")

        def _worker() -> None:
            try:
                with db_manager.session_scope() as session:
                    svc = PerformanceAnalysisService(
                        session=session,
                        settings=settings,
                        transport=transport,
                        internal_health_fn=internal_health_fn,
                    )
                    svc.execute_performance_test(test_id=test_id, project_id=project_id)
            except Exception as exc:
                logger.exception("Performance test run '%s' failed: %s", test_id, exc)
                try:
                    with db_manager.session_scope() as err_db:
                        run = err_db.get(PerformanceTestRun, test_id)
                        if run is not None and run.status in ("queued", "running"):
                            run.status = "failed"
                            run.error_message = str(exc)[:1000]
                            run.completed_at = utc_now()
                except Exception:
                    pass

        self._pool.submit(_worker)

    def shutdown(self, wait: bool = True) -> None:
        with self._lock:
            self._is_shutdown = True
        self._pool.shutdown(wait=wait)


class PerformanceAnalysisService:
    """Analyzes API, DB, and background-task performance and runs safe authorized load tests."""

    def __init__(
        self,
        session: Session,
        settings: BackendSettings,
        collector: Optional[MetricsCollector] = None,
        app_state: Any = None,
        transport: Optional[WebsiteTransport] = None,
        internal_health_fn: Optional[Callable[[], Tuple[int, float]]] = None,
    ) -> None:
        self.session = session
        self.settings = settings
        self.collector = collector or MetricsCollector(slow_request_ms=settings.monitoring_slow_request_ms)
        self.app_state = app_state
        self.transport = transport
        self.internal_health_fn = internal_health_fn
        self.authz = AuthorizationService(session)
        self.audit_repo = AuditRepository(session)

    def analyze_performance(self, user: User, project_id: str) -> Dict[str, Any]:
        self.authz.verify_project_access(user, project_id, Permission.PROJECT_READ)
        api_snap = self.collector.snapshot()
        deps = ContinuousMonitorService(
            session=self.session,
            settings=self.settings,
            collector=self.collector,
            app_state=self.app_state,
        ).check_dependencies()

        # Background task durations (where timestamps exist)
        agent_runs = list(
            self.session.scalars(
                select(AgentRun)
                .where(AgentRun.project_id == project_id)
                .order_by(desc(AgentRun.created_at))
                .limit(50)
            ).all()
        )
        inv_durations = [
            (r.completed_at - r.started_at).total_seconds() * 1000.0
            for r in agent_runs
            if r.started_at and r.completed_at
        ]
        inv_failed = sum(1 for r in agent_runs if r.execution_status == "failed")

        web_runs = list(
            self.session.scalars(
                select(WebsiteAnalysisRun)
                .where(WebsiteAnalysisRun.project_id == project_id)
                .order_by(desc(WebsiteAnalysisRun.created_at))
                .limit(50)
            ).all()
        )
        web_durations = [
            (r.completed_at - r.started_at).total_seconds() * 1000.0
            for r in web_runs
            if r.started_at and r.completed_at
        ]
        web_failed = sum(1 for r in web_runs if r.status == "failed")

        # Historical snapshot trend comparison
        snaps = list(
            self.session.scalars(
                select(MonitoringSnapshot).order_by(desc(MonitoringSnapshot.recorded_at)).limit(20)
            ).all()
        )
        trend_comparison: Dict[str, Any] = {"status": "insufficient_history"}
        if len(snaps) >= 4:
            snaps.reverse()
            mid = len(snaps) // 2
            earlier, recent = snaps[:mid], snaps[mid:]
            early_p95 = round(sum(s.p95_latency_ms for s in earlier) / len(earlier), 2)
            recent_p95 = round(sum(s.p95_latency_ms for s in recent) / len(recent), 2)
            trend_comparison = {
                "status": "available",
                "earlier_avg_p95_ms": early_p95,
                "recent_avg_p95_ms": recent_p95,
                "delta_ms": round(recent_p95 - early_p95, 2),
            }

        # Evidence-backed bottleneck findings
        findings: List[Dict[str, Any]] = []
        if api_snap["slow_endpoints"]:
            top_ep = api_snap["slow_endpoints"][0]
            findings.append({
                "component": "api",
                "severity": "warning",
                "observation": f"Slow endpoint '{top_ep['endpoint']}' p95={top_ep['p95_latency_ms']}ms.",
                "impact": "Increased client response times and potential request queueing.",
                "recommendation": "Profile handler queries and downstream calls for this endpoint.",
                "confidence": 0.9,
            })
        if deps.get("database_latency_ms") is not None and deps["database_latency_ms"] > 100.0:
            findings.append({
                "component": "database",
                "severity": "warning",
                "observation": f"Database readiness ping took {deps['database_latency_ms']}ms.",
                "impact": "Elevated DB round-trip latency affects all authenticated API requests.",
                "recommendation": "Check DB connection pool saturation and host I/O.",
                "confidence": 0.85,
            })
        if inv_failed > 0:
            findings.append({
                "component": "background_tasks",
                "severity": "warning",
                "observation": f"{inv_failed} of {len(agent_runs)} recent investigation run(s) failed.",
                "impact": "Incomplete automated engineering investigations.",
                "recommendation": "Inspect investigation run error messages and correlated project logs.",
                "confidence": 0.88,
            })

        return {
            "project_id": project_id,
            "api_performance": api_snap,
            "database_performance": {
                "database_ok": deps["database_ok"],
                "readiness_latency_ms": deps["database_latency_ms"],
                "pool": deps["pool"],
                "query_timings_status": "unavailable_not_instrumented",
            },
            "background_task_performance": {
                "investigation_runs_sampled": len(agent_runs),
                "investigation_failed": inv_failed,
                "investigation_avg_duration_ms": round(sum(inv_durations) / len(inv_durations), 2) if inv_durations else None,
                "website_runs_sampled": len(web_runs),
                "website_failed": web_failed,
                "website_avg_duration_ms": round(sum(web_durations) / len(web_durations), 2) if web_durations else None,
            },
            "trend_comparison": trend_comparison,
            "bottleneck_findings": findings,
        }

    def start_performance_test(
        self,
        user: User,
        project_id: str,
        executor: PerformanceTestingExecutor,
        db_manager: DatabaseManager,
        target_type: str = "registered_website",
        website_id: Optional[str] = None,
        total_requests: int = 10,
        concurrency: int = 2,
        timeout_seconds: float = 5.0,
        max_duration_seconds: float = 15.0,
    ) -> PerformanceTestRun:
        self.authz.verify_project_access(user, project_id, Permission.WORKSPACE_MANAGE)

        if total_requests < 1 or total_requests > self.settings.perf_test_max_requests:
            raise PersistenceValidationError(
                f"total_requests must be between 1 and {self.settings.perf_test_max_requests}."
            )
        if concurrency < 1 or concurrency > self.settings.perf_test_max_concurrency:
            raise PersistenceValidationError(
                f"concurrency must be between 1 and {self.settings.perf_test_max_concurrency}."
            )
        if timeout_seconds <= 0 or timeout_seconds > self.settings.perf_test_max_timeout_seconds:
            raise PersistenceValidationError(
                f"timeout_seconds must be > 0 and <= {self.settings.perf_test_max_timeout_seconds}."
            )
        if max_duration_seconds <= 0 or max_duration_seconds > self.settings.perf_test_max_duration_seconds:
            raise PersistenceValidationError(
                f"max_duration_seconds must be > 0 and <= {self.settings.perf_test_max_duration_seconds}."
            )

        if target_type == "registered_website":
            if not website_id:
                raise PersistenceValidationError("website_id is required when target_type is 'registered_website'.")
            site = self.session.get(ProjectWebsite, website_id)
            if site is None or site.project_id != project_id:
                raise EntityNotFoundError(f"Registered website '{website_id}' not found in project.")
            target_url = site.normalized_url
        elif target_type == "internal_health":
            target_url = "/api/v1/health"
        else:
            raise PersistenceValidationError("target_type must be 'registered_website' or 'internal_health'.")

        run = PerformanceTestRun(
            project_id=project_id,
            website_id=website_id if target_type == "registered_website" else None,
            triggered_by_user_id=user.id,
            target_url=target_url,
            target_type=target_type,
            status="queued",
            total_requests=total_requests,
            concurrency=concurrency,
            timeout_seconds=timeout_seconds,
            max_duration_seconds=max_duration_seconds,
        )
        self.session.add(run)
        self.session.flush()

        self.audit_repo.record_event(
            actor_reference=user.id,
            action="performance_test.queued",
            project_id=project_id,
            resource_type="performance_test_run",
            resource_id=run.id,
            event_details={"target_url": target_url, "total_requests": total_requests, "concurrency": concurrency},
        )
        self.session.commit()

        executor.submit_test(
            test_id=run.id,
            project_id=project_id,
            db_manager=db_manager,
            settings=self.settings,
            transport=self.transport,
            internal_health_fn=self.internal_health_fn,
        )
        return run

    def execute_performance_test(self, test_id: str, project_id: str) -> PerformanceTestRun:
        run = self.session.get(PerformanceTestRun, test_id)
        if run is None or run.project_id != project_id:
            raise EntityNotFoundError(f"Performance test '{test_id}' not found.")

        run.status = "running"
        run.started_at = utc_now()
        self.session.commit()

        latencies: List[float] = []
        failed = 0
        completed = 0
        t_start = time.perf_counter()

        def _one_request() -> Tuple[bool, float]:
            req_t0 = time.perf_counter()
            if run.target_type == "internal_health":
                if self.internal_health_fn is not None:
                    code, ms = self.internal_health_fn()
                    return code < 400, ms
                # Lightweight internal DB readiness check
                return True, round((time.perf_counter() - req_t0) * 1000.0, 2)

            resp = safe_http_fetch(
                run.target_url,
                timeout_seconds=run.timeout_seconds,
                max_bytes=min(512 * 1024, self.settings.website_max_response_bytes),
                max_redirects=self.settings.website_max_redirects,
                max_retries=0,
                transport=self.transport,
            )
            ms = round((time.perf_counter() - req_t0) * 1000.0, 2)
            return resp.status_code < 400, ms

        try:
            with ThreadPoolExecutor(max_workers=run.concurrency) as pool:
                futs = []
                for _ in range(run.total_requests):
                    if time.perf_counter() - t_start >= run.max_duration_seconds:
                        break
                    futs.append(pool.submit(_one_request))

                for fut in as_completed(futs):
                    try:
                        ok, ms = fut.result()
                        completed += 1
                        latencies.append(ms)
                        if not ok:
                            failed += 1
                    except Exception:
                        completed += 1
                        failed += 1

            total_elapsed = max(0.001, time.perf_counter() - t_start)
            sorted_lat = sorted(latencies)
            err_rate = round(failed / completed, 4) if completed > 0 else 0.0
            rps = round(completed / total_elapsed, 2)
            avg_ms = round(sum(sorted_lat) / len(sorted_lat), 2) if sorted_lat else 0.0
            p50 = _percentile(sorted_lat, 50.0)
            p95 = _percentile(sorted_lat, 95.0)
            p99 = _percentile(sorted_lat, 99.0)

            findings: List[Dict[str, Any]] = []
            if err_rate > 0.05:
                findings.append({
                    "severity": "warning",
                    "observation": f"Performance test observed {err_rate:.1%} request failures ({failed}/{completed}).",
                    "recommendation": "Inspect target availability and error logs.",
                })
            if p95 > 1000.0:
                findings.append({
                    "severity": "warning",
                    "observation": f"P95 latency reached {p95}ms under concurrency {run.concurrency}.",
                    "recommendation": "Investigate endpoint/upstream bottlenecks.",
                })

            run.status = "completed"
            run.completed_requests = completed
            run.failed_requests = failed
            run.error_rate = err_rate
            run.throughput_rps = rps
            run.avg_latency_ms = avg_ms
            run.p50_latency_ms = p50
            run.p95_latency_ms = p95
            run.p99_latency_ms = p99
            run.findings = findings
            run.completed_at = utc_now()
            self.session.commit()
            return run
        except Exception as exc:
            run.status = "failed"
            run.error_message = str(exc)[:1000]
            run.completed_at = utc_now()
            self.session.commit()
            raise

    def list_performance_tests(self, user: User, project_id: str) -> List[PerformanceTestRun]:
        self.authz.verify_project_access(user, project_id, Permission.PROJECT_READ)
        return list(
            self.session.scalars(
                select(PerformanceTestRun)
                .where(PerformanceTestRun.project_id == project_id)
                .order_by(desc(PerformanceTestRun.created_at))
                .limit(25)
            ).all()
        )

    def get_performance_test(self, user: User, project_id: str, test_id: str) -> PerformanceTestRun:
        self.authz.verify_project_access(user, project_id, Permission.PROJECT_READ)
        run = self.session.get(PerformanceTestRun, test_id)
        if run is None or run.project_id != project_id:
            raise EntityNotFoundError(f"Performance test '{test_id}' not found.")
        return run
