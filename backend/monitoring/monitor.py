"""monitor.py - Continuous Health, Threshold Evaluation & Incident Lifecycle Manager.

AutoOps AI - Phase 13: Product & Feature Expansion (Subphase 13.3)
"""

import logging
import threading
import time
from typing import Any, Dict, List, Optional
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from ..config import BackendSettings
from ..db.base import utc_now
from ..db.engine import DatabaseManager
from ..db.models import AgentRun, MonitoringIncident, MonitoringSnapshot, WebsiteAnalysisRun
from .collector import MetricsCollector, collect_system_resources

logger = logging.getLogger(__name__)


class ContinuousMonitorService:
    """
    Evaluates application health, DB connectivity/pool, executor state, API metrics,
    and system resources; manages deduplicated MonitoringIncident lifecycles and
    bounded MonitoringSnapshot history.
    """

    def __init__(
        self,
        session: Session,
        settings: BackendSettings,
        collector: Optional[MetricsCollector] = None,
        app_state: Any = None,
    ) -> None:
        self.session = session
        self.settings = settings
        self.collector = collector or MetricsCollector(slow_request_ms=settings.monitoring_slow_request_ms)
        self.app_state = app_state

    def check_dependencies(self) -> Dict[str, Any]:
        db_ok = False
        db_latency_ms: Optional[float] = None
        pool_stats: Dict[str, Any] = {}

        t0 = time.perf_counter()
        try:
            self.session.execute(text("SELECT 1"))
            db_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            db_ok = True
            bind = self.session.get_bind()
            pool = getattr(bind, "pool", None)
            if pool is not None:
                for attr in ("size", "checkedout", "overflow"):
                    fn = getattr(pool, attr, None)
                    if callable(fn):
                        try:
                            pool_stats[attr] = int(fn())
                        except Exception:
                            pass
        except Exception as exc:
            logger.warning("Monitoring DB health check failed: %s", exc)
            db_ok = False

        inv_exec = getattr(self.app_state, "investigation_executor", None) if self.app_state is not None else None
        web_exec = getattr(self.app_state, "website_executor", None) if self.app_state is not None else None
        inv_ok = True if inv_exec is None else not getattr(inv_exec, "is_shutdown", False)
        web_ok = True if web_exec is None else not getattr(web_exec, "_is_shutdown", False)

        return {
            "database_ok": db_ok,
            "database_latency_ms": db_latency_ms,
            "pool": pool_stats,
            "investigation_executor_ok": inv_ok,
            "website_executor_ok": web_ok,
        }

    def get_executor_activity(self, project_id: Optional[str] = None) -> Dict[str, Any]:
        agent_stmt = select(AgentRun.execution_status, func.count()).group_by(AgentRun.execution_status)
        web_stmt = select(WebsiteAnalysisRun.status, func.count()).group_by(WebsiteAnalysisRun.status)
        if project_id:
            agent_stmt = agent_stmt.where(AgentRun.project_id == project_id)
            web_stmt = web_stmt.where(WebsiteAnalysisRun.project_id == project_id)

        agent_counts = {str(status): int(cnt) for status, cnt in self.session.execute(agent_stmt).all()}
        web_counts = {str(status): int(cnt) for status, cnt in self.session.execute(web_stmt).all()}

        active_runs = (
            agent_counts.get("queued", 0)
            + agent_counts.get("running", 0)
            + web_counts.get("queued", 0)
            + web_counts.get("running", 0)
        )
        return {
            "active_runs": active_runs,
            "investigation_runs": agent_counts,
            "website_analysis_runs": web_counts,
        }

    def _upsert_incident(
        self,
        component: str,
        metric_name: str,
        severity: str,
        title: str,
        description: str,
        observed_value: Optional[float],
        threshold_value: Optional[float],
        project_id: Optional[str] = None,
    ) -> MonitoringIncident:
        existing = self.session.scalars(
            select(MonitoringIncident).where(
                MonitoringIncident.component == component,
                MonitoringIncident.metric_name == metric_name,
                MonitoringIncident.project_id == project_id,
                MonitoringIncident.status == "open",
            )
        ).first()
        now = utc_now()
        if existing is not None:
            existing.occurrence_count += 1
            existing.last_seen_at = now
            existing.observed_value = observed_value
            existing.severity = severity
            existing.description = description
            return existing

        incident = MonitoringIncident(
            project_id=project_id,
            component=component,
            metric_name=metric_name,
            severity=severity,
            status="open",
            title=title,
            description=description,
            observed_value=observed_value,
            threshold_value=threshold_value,
            occurrence_count=1,
            first_seen_at=now,
            last_seen_at=now,
            metadata_json={},
        )
        self.session.add(incident)
        return incident

    def _resolve_incident(
        self,
        component: str,
        metric_name: str,
        project_id: Optional[str] = None,
    ) -> Optional[MonitoringIncident]:
        existing = self.session.scalars(
            select(MonitoringIncident).where(
                MonitoringIncident.component == component,
                MonitoringIncident.metric_name == metric_name,
                MonitoringIncident.project_id == project_id,
                MonitoringIncident.status == "open",
            )
        ).first()
        if existing is not None:
            now = utc_now()
            existing.status = "resolved"
            existing.resolved_at = now
            existing.last_seen_at = now
        return existing

    def evaluate_once(self, persist_snapshot: bool = True) -> Dict[str, Any]:
        deps = self.check_dependencies()
        api_metrics = self.collector.snapshot()
        resources = collect_system_resources()
        activity = self.get_executor_activity(project_id=None)

        # Evaluate thresholds and manage incident lifecycle
        degraded = False
        unhealthy = False

        # 1. Database availability
        if not deps["database_ok"]:
            unhealthy = True
            self._upsert_incident(
                component="database",
                metric_name="database_connectivity",
                severity="critical",
                title="Database connectivity failure",
                description="Database readiness probe (SELECT 1) failed.",
                observed_value=0.0,
                threshold_value=1.0,
            )
        else:
            self._resolve_incident("database", "database_connectivity")

        # 2. API 5xx error rate (only when at least 5 requests observed)
        if (
            api_metrics["total_requests"] >= 5
            and api_metrics["error_rate"] > self.settings.monitoring_error_rate_threshold
        ):
            degraded = True
            self._upsert_incident(
                component="api",
                metric_name="error_rate",
                severity="critical" if api_metrics["error_rate"] >= 0.25 else "warning",
                title="Elevated API 5xx error rate",
                description=(
                    f"API 5xx error rate {api_metrics['error_rate']:.2%} exceeded "
                    f"threshold {self.settings.monitoring_error_rate_threshold:.2%}."
                ),
                observed_value=api_metrics["error_rate"],
                threshold_value=self.settings.monitoring_error_rate_threshold,
            )
        else:
            self._resolve_incident("api", "error_rate")

        # 3. API P95 latency
        if (
            api_metrics["total_requests"] >= 5
            and api_metrics["p95_latency_ms"] > self.settings.monitoring_p95_latency_ms_threshold
        ):
            degraded = True
            self._upsert_incident(
                component="api",
                metric_name="p95_latency_ms",
                severity="warning",
                title="Elevated API P95 latency",
                description=(
                    f"API P95 latency {api_metrics['p95_latency_ms']:.1f}ms exceeded "
                    f"threshold {self.settings.monitoring_p95_latency_ms_threshold:.1f}ms."
                ),
                observed_value=api_metrics["p95_latency_ms"],
                threshold_value=self.settings.monitoring_p95_latency_ms_threshold,
            )
        else:
            self._resolve_incident("api", "p95_latency_ms")

        # 4. System memory pressure (when measurable)
        if (
            resources.memory_percent is not None
            and resources.memory_percent > self.settings.monitoring_memory_percent_threshold
        ):
            degraded = True
            self._upsert_incident(
                component="memory",
                metric_name="memory_percent",
                severity="warning",
                title="High memory utilization",
                description=(
                    f"Memory utilization {resources.memory_percent:.1f}% exceeded "
                    f"threshold {self.settings.monitoring_memory_percent_threshold:.1f}%."
                ),
                observed_value=resources.memory_percent,
                threshold_value=self.settings.monitoring_memory_percent_threshold,
            )
        elif resources.memory_percent is not None:
            self._resolve_incident("memory", "memory_percent")

        overall_status = "unhealthy" if unhealthy else ("degraded" if degraded else "healthy")

        if persist_snapshot and deps["database_ok"]:
            snap = MonitoringSnapshot(
                overall_status=overall_status,
                request_count=api_metrics["total_requests"],
                error_rate=api_metrics["error_rate"],
                p95_latency_ms=api_metrics["p95_latency_ms"],
                db_ok=deps["database_ok"],
                db_latency_ms=deps["database_latency_ms"],
                active_runs=activity["active_runs"],
                cpu_percent=resources.cpu_percent,
                memory_percent=resources.memory_percent,
            )
            self.session.add(snap)
            self.session.flush()

            # Prune snapshots beyond bounded retention
            total_snaps = self.session.scalar(select(func.count()).select_from(MonitoringSnapshot)) or 0
            excess = total_snaps - self.settings.monitoring_snapshot_retention
            if excess > 0:
                old_ids = list(
                    self.session.scalars(
                        select(MonitoringSnapshot.id)
                        .order_by(MonitoringSnapshot.recorded_at.asc())
                        .limit(excess)
                    ).all()
                )
                if old_ids:
                    self.session.query(MonitoringSnapshot).filter(MonitoringSnapshot.id.in_(old_ids)).delete(
                        synchronize_session=False
                    )

        if deps["database_ok"]:
            self.session.commit()

        return {
            "overall_status": overall_status,
            "dependencies": deps,
            "api_metrics": api_metrics,
            "resources": {
                "cpu_percent": resources.cpu_percent,
                "memory_percent": resources.memory_percent,
                "process_memory_mb": resources.process_memory_mb,
                "source": resources.source,
            },
            "executor_activity": activity,
        }


class ContinuousMonitorLoop:
    """Managed background thread running periodic monitoring checks with graceful shutdown."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        settings: BackendSettings,
        collector: MetricsCollector,
        app_state: Any = None,
    ) -> None:
        self._db_manager = db_manager
        self._settings = settings
        self._collector = collector
        self._app_state = app_state
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._is_running = False

    @property
    def is_running(self) -> bool:
        return self._is_running and self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if not self._settings.monitoring_enabled:
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._is_running = True
        self._thread = threading.Thread(
            target=self._run_loop,
            name="autoops-monitor",
            daemon=True,
        )
        self._thread.start()

    def _run_loop(self) -> None:
        while not self._stop_event.wait(timeout=self._settings.monitoring_interval_seconds):
            try:
                with self._db_manager.session_scope() as session:
                    svc = ContinuousMonitorService(
                        session=session,
                        settings=self._settings,
                        collector=self._collector,
                        app_state=self._app_state,
                    )
                    svc.evaluate_once(persist_snapshot=True)
            except Exception as exc:
                logger.warning("Continuous monitoring cycle failed safely: %s", exc)

    def stop(self, timeout: float = 3.0) -> None:
        self._is_running = False
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
