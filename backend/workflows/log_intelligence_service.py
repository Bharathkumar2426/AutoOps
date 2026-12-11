"""log_intelligence_service.py - Log Normalization, Classification, Grouping & Anomaly Detection.

AutoOps AI - Phase 13: Product & Feature Expansion (Subphase 13.4)

Reuses:
- log_analyzer.parse_log_line (Phase 1 regex log parser)
- agents.safety.prompt_guard.sanitize_untrusted_text (Phase 11.3 prompt injection guard)
- agents.safety.redaction.redact_secrets + Phase 13.3 token/DB/JWT redaction
- Phase 13.3 MonitoringIncident & AgentRun/WebsiteAnalysisRun correlation
"""

from datetime import datetime, timezone
import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Tuple
from sqlalchemy import desc, func, or_, select
from sqlalchemy.orm import Session

from agents.safety.prompt_guard import sanitize_untrusted_text
from log_analyzer import parse_log_line

from ..config import BackendSettings
from ..db.base import utc_now
from ..db.exceptions import PersistenceValidationError
from ..db.models import AgentRun, LogEntry, MonitoringIncident, PerformanceTestRun, User, WebsiteAnalysisRun
from ..db.repositories import AuditRepository
from ..db.services.auth_service import AuthorizationService
from ..logging import _DB_URL_CREDENTIAL_REGEX, _JWT_REGEX, _TOKEN_PREFIX_REGEX, redact_secrets
from ..security.rbac import Permission

_SEVERITY_MAP = {
    "DEBUG": "DEBUG",
    "TRACE": "DEBUG",
    "INFO": "INFO",
    "WARN": "WARNING",
    "WARNING": "WARNING",
    "ERR": "ERROR",
    "ERROR": "ERROR",
    "FATAL": "CRITICAL",
    "CRITICAL": "CRITICAL",
}

_CATEGORY_RULES: List[Tuple[str, Tuple[str, ...], str]] = [
    ("database", ("sql", "postgres", "sqlite", "deadlock", "connection pool", "operationalerror", "integrityerror"), "Inspect DB pool sizing, lock contention, and slow queries."),
    ("timeout", ("timed out", "timeout", "deadline exceeded", "readtimeout", "connecttimeout"), "Check upstream dependency latency, retry/backoff settings, and timeout budgets."),
    ("auth", ("unauthorized", "forbidden", "401", "403", "invalid token", "jwt", "signature", "permission denied"), "Verify credentials, token expiry/issuer configuration, and project RBAC roles."),
    ("network", ("connection refused", "dns", "econnreset", "502", "503", "504", "upstream unavailable", "socket"), "Check upstream service health, DNS resolution, and network reachability."),
    ("resource", ("out of memory", "oom", "memoryerror", "disk full", "enospc", "too many open files"), "Inspect container memory limits, file descriptors, and bounded buffer settings."),
    ("validation", ("validationerror", "valueerror", "keyerror", "jsondecodeerror", "400", "422", "malformed"), "Validate input payloads and schema contracts at API boundaries."),
    ("runtime_exception", ("traceback", "exception", "attributeerror", "typeerror", "nullpointer", "indexerror"), "Inspect the stack trace and add defensive null/type guards."),
]

_REQ_ID_RE = re.compile(r'\b(?:req_[a-zA-Z0-9_-]{4,}|[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12})\b')
_EXC_RE = re.compile(r'\b([A-Z][A-Za-z0-9]+(?:Error|Exception|Timeout|Failure))\b')
_NUM_RE = re.compile(r'\b\d+\b')
_UUID_RE = re.compile(r'\b[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}\b', re.IGNORECASE)
_IP_RE = re.compile(r'\b\d{1,3}(?:\.\d{1,3}){3}\b')
_AUTOOPS_LINE_RE = re.compile(
    r'^(?P<ts>\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?)\s+'
    r'\[(?P<level>[A-Za-z]+)\]\s+'
    r'\[(?P<service>[^\]]+)\]\s+'
    r'(?:\[req=(?P<req_id>[^\]]+)\]\s+)?'
    r'(?P<msg>.*)$'
)


def _redact_and_sanitize(text: str) -> str:
    s = redact_secrets(str(text))
    s = _DB_URL_CREDENTIAL_REGEX.sub(r'\1[REDACTED]\3', s)
    s = _JWT_REGEX.sub('[REDACTED_JWT]', s)
    s = _TOKEN_PREFIX_REGEX.sub('[REDACTED_TOKEN]', s)
    return sanitize_untrusted_text(s, neutralize_delimiters=True).sanitized_text


def _normalize_signature(message: str) -> Tuple[str, str]:
    sig = _UUID_RE.sub("<UUID>", message)
    sig = _IP_RE.sub("<IP>", sig)
    sig = _NUM_RE.sub("<N>", sig)
    sig = re.sub(r"\s+", " ", sig).strip()[:512]
    sig_hash = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:32]
    return sig, sig_hash


def _classify_message(message: str, severity: str) -> Tuple[str, float, str]:
    lower = message.lower()
    for cat, keywords, hint in _CATEGORY_RULES:
        if any(kw in lower for kw in keywords):
            conf = 0.9 if severity in ("ERROR", "CRITICAL") else 0.78
            return cat, conf, hint
    return "general", (0.65 if severity in ("ERROR", "CRITICAL") else 0.5), "Review correlated logs and request trace context."


def _parse_timestamp(raw_ts: Any) -> datetime:
    if isinstance(raw_ts, datetime):
        return raw_ts if raw_ts.tzinfo else raw_ts.replace(tzinfo=timezone.utc)
    if isinstance(raw_ts, str) and raw_ts.strip():
        cleaned = raw_ts.strip().replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(cleaned)
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    return utc_now()


def normalize_log_record(
    raw: Any,
    source_name: str = "application",
    source_type: str = "application",
) -> Optional[Dict[str, Any]]:
    """Normalizes structured dict, JSON string, or plaintext log line safely."""
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return None
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                parsed_json = json.loads(stripped)
                if isinstance(parsed_json, dict):
                    raw = parsed_json
            except json.JSONDecodeError:
                pass

    if isinstance(raw, dict):
        raw_msg = str(raw.get("message") or raw.get("msg") or raw.get("error") or "").strip()
        if not raw_msg:
            return None
        sev = _SEVERITY_MAP.get(str(raw.get("severity") or raw.get("level") or "INFO").upper(), "INFO")
        service = str(raw.get("service") or raw.get("service_name") or raw.get("component") or "app")[:128]
        req_id = raw.get("request_id") or raw.get("correlation_id")
        if req_id is not None:
            req_id = str(req_id)[:64]
        occurred = _parse_timestamp(raw.get("timestamp") or raw.get("occurred_at") or raw.get("ts"))
        exc_type = raw.get("exception_type")
        stack = raw.get("stack_trace") or raw.get("traceback")
        clean_msg = _redact_and_sanitize(raw_msg)
        clean_stack = _redact_and_sanitize(str(stack))[:2000] if stack else None
    elif isinstance(raw, str):
        line = raw.strip()
        m_auto = _AUTOOPS_LINE_RE.match(line)
        if m_auto:
            occurred = _parse_timestamp(m_auto.group("ts"))
            sev = _SEVERITY_MAP.get(m_auto.group("level").upper(), "INFO")
            service = m_auto.group("service")[:128]
            req_id = m_auto.group("req_id")
            if req_id == "-":
                req_id = None
            raw_msg = m_auto.group("msg")
        else:
            parsed = parse_log_line(line)
            if parsed is not None:
                occurred = _parse_timestamp(parsed.timestamp)
                sev = _SEVERITY_MAP.get(parsed.level.upper(), "INFO")
                service = (parsed.service or "app")[:128]
                raw_msg = parsed.message
            else:
                occurred = utc_now()
                upper = line.upper()
                sev = "CRITICAL" if "CRITICAL" in upper or "FATAL" in upper else (
                    "ERROR" if "ERROR" in upper else ("WARNING" if "WARN" in upper else "INFO")
                )
                service = "app"
                raw_msg = line
            req_match = _REQ_ID_RE.search(line)
            req_id = req_match.group(0)[:64] if req_match else None
        clean_msg = _redact_and_sanitize(raw_msg)
        exc_type = None
        clean_stack = None
    else:
        return None

    if not exc_type:
        em = _EXC_RE.search(clean_msg)
        if em:
            exc_type = em.group(1)[:255]

    category, confidence, _ = _classify_message(clean_msg, sev)
    norm_sig, sig_hash = _normalize_signature(clean_msg)

    return {
        "source_name": source_name[:255],
        "source_type": source_type[:64],
        "occurred_at": occurred,
        "severity": sev,
        "service_name": service,
        "request_id": req_id,
        "category": category,
        "signature_hash": sig_hash,
        "normalized_signature": norm_sig,
        "message": clean_msg[:4000],
        "exception_type": str(exc_type)[:255] if exc_type else None,
        "stack_trace_excerpt": clean_stack,
        "confidence": confidence,
    }


class LogIntelligenceService:
    """Manages bounded project-scoped log ingestion, search, grouping, anomaly detection & correlation."""

    def __init__(self, session: Session, settings: BackendSettings) -> None:
        self.session = session
        self.settings = settings
        self.authz = AuthorizationService(session)
        self.audit_repo = AuditRepository(session)

    def ingest_logs(
        self,
        user: User,
        project_id: str,
        entries: List[Any],
        source_name: str = "application",
        source_type: str = "application",
    ) -> Dict[str, Any]:
        self.authz.verify_project_access(user, project_id, Permission.WORKSPACE_MANAGE)
        if not entries:
            raise PersistenceValidationError("At least one log entry or line is required.")
        if len(entries) > self.settings.log_max_ingest_batch:
            raise PersistenceValidationError(
                f"Batch size {len(entries)} exceeds maximum allowed ({self.settings.log_max_ingest_batch})."
            )

        ingested = 0
        malformed_skipped = 0
        severity_counts: Dict[str, int] = {}

        for raw in entries:
            norm = normalize_log_record(raw, source_name=source_name, source_type=source_type)
            if norm is None:
                malformed_skipped += 1
                continue
            row = LogEntry(project_id=project_id, metadata_json={}, **norm)
            self.session.add(row)
            ingested += 1
            severity_counts[norm["severity"]] = severity_counts.get(norm["severity"], 0) + 1

        self.session.flush()

        # Enforce bounded retention per project
        total = self.session.scalar(
            select(func.count()).select_from(LogEntry).where(LogEntry.project_id == project_id)
        ) or 0
        excess = total - self.settings.log_retention_per_project
        if excess > 0:
            old_ids = list(
                self.session.scalars(
                    select(LogEntry.id)
                    .where(LogEntry.project_id == project_id)
                    .order_by(LogEntry.occurred_at.asc())
                    .limit(excess)
                ).all()
            )
            if old_ids:
                self.session.query(LogEntry).filter(LogEntry.id.in_(old_ids)).delete(synchronize_session=False)

        self.audit_repo.record_event(
            actor_reference=user.id,
            action="logs.ingested",
            project_id=project_id,
            resource_type="log_batch",
            resource_id=project_id,
            event_details={"ingested": ingested, "malformed_skipped": malformed_skipped, "source": source_name},
        )
        self.session.commit()
        return {
            "ingested_count": ingested,
            "malformed_skipped": malformed_skipped,
            "severity_counts": severity_counts,
        }

    def search_logs(
        self,
        user: User,
        project_id: str,
        severity: Optional[str] = None,
        category: Optional[str] = None,
        service_name: Optional[str] = None,
        request_id: Optional[str] = None,
        query: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Tuple[List[LogEntry], int]:
        self.authz.verify_project_access(user, project_id, Permission.PROJECT_READ)
        stmt = select(LogEntry).where(LogEntry.project_id == project_id)
        count_stmt = select(func.count()).select_from(LogEntry).where(LogEntry.project_id == project_id)

        if severity:
            stmt = stmt.where(LogEntry.severity == severity.upper())
            count_stmt = count_stmt.where(LogEntry.severity == severity.upper())
        if category:
            stmt = stmt.where(LogEntry.category == category.lower())
            count_stmt = count_stmt.where(LogEntry.category == category.lower())
        if service_name:
            stmt = stmt.where(LogEntry.service_name == service_name)
            count_stmt = count_stmt.where(LogEntry.service_name == service_name)
        if request_id:
            stmt = stmt.where(LogEntry.request_id == request_id)
            count_stmt = count_stmt.where(LogEntry.request_id == request_id)
        if query:
            like = f"%{query.strip()}%"
            stmt = stmt.where(LogEntry.message.ilike(like))
            count_stmt = count_stmt.where(LogEntry.message.ilike(like))

        total = int(self.session.scalar(count_stmt) or 0)
        rows = list(
            self.session.scalars(
                stmt.order_by(LogEntry.occurred_at.desc()).limit(limit).offset(offset)
            ).all()
        )
        return rows, total

    def get_error_groups(self, user: User, project_id: str) -> List[Dict[str, Any]]:
        self.authz.verify_project_access(user, project_id, Permission.PROJECT_READ)
        rows = list(
            self.session.scalars(
                select(LogEntry)
                .where(LogEntry.project_id == project_id, LogEntry.severity.in_(["ERROR", "CRITICAL", "WARNING"]))
                .order_by(LogEntry.occurred_at.desc())
                .limit(500)
            ).all()
        )
        grouped: Dict[str, Dict[str, Any]] = {}
        for row in rows:
            g = grouped.get(row.signature_hash)
            if g is None:
                _, _, hint = _classify_message(row.message, row.severity)
                grouped[row.signature_hash] = {
                    "signature_hash": row.signature_hash,
                    "normalized_signature": row.normalized_signature,
                    "severity": row.severity,
                    "category": row.category,
                    "exception_type": row.exception_type,
                    "count": 0,
                    "first_seen_at": row.occurred_at.isoformat(),
                    "last_seen_at": row.occurred_at.isoformat(),
                    "sample_message": row.message[:400],
                    "request_ids": [],
                    "confirmed_observation": f"Observed {row.severity} in service '{row.service_name}' ({row.category}).",
                    "inferred_hypothesis": hint,
                    "confidence": row.confidence,
                }
                g = grouped[row.signature_hash]
            g["count"] += 1
            if row.occurred_at.isoformat() < g["first_seen_at"]:
                g["first_seen_at"] = row.occurred_at.isoformat()
            if row.request_id and row.request_id not in g["request_ids"] and len(g["request_ids"]) < 10:
                g["request_ids"].append(row.request_id)

        groups = list(grouped.values())
        groups.sort(key=lambda item: item["count"], reverse=True)
        return groups[:30]

    def detect_anomalies(self, user: User, project_id: str) -> Dict[str, Any]:
        self.authz.verify_project_access(user, project_id, Permission.PROJECT_READ)
        rows = list(
            self.session.scalars(
                select(LogEntry)
                .where(LogEntry.project_id == project_id)
                .order_by(LogEntry.occurred_at.desc())
                .limit(500)
            ).all()
        )
        total = len(rows)
        errors = [r for r in rows if r.severity in ("ERROR", "CRITICAL")]
        anomalies: List[Dict[str, Any]] = []

        # 1. Error rate spike vs baseline half
        if total >= 6:
            mid = total // 2
            recent = rows[:mid]
            baseline = rows[mid:]
            recent_err_rate = sum(1 for r in recent if r.severity in ("ERROR", "CRITICAL")) / len(recent)
            base_err_rate = sum(1 for r in baseline if r.severity in ("ERROR", "CRITICAL")) / len(baseline)
            if recent_err_rate >= 0.25 and (
                base_err_rate == 0.0 or recent_err_rate >= base_err_rate * self.settings.log_anomaly_error_spike_ratio
            ):
                anomalies.append({
                    "anomaly_type": "error_frequency_spike",
                    "severity": "critical" if recent_err_rate >= 0.5 else "warning",
                    "title": "Elevated error frequency in recent logs",
                    "evidence": f"Recent error rate {recent_err_rate:.1%} vs baseline {base_err_rate:.1%} ({len(errors)}/{total} errors).",
                    "confidence": 0.85,
                })

        # 2. Recurring signature burst (>= 3 occurrences)
        sig_counts: Dict[str, Tuple[int, str, str]] = {}
        for err in errors:
            cnt, _, _ = sig_counts.get(err.signature_hash, (0, err.category, err.normalized_signature))
            sig_counts[err.signature_hash] = (cnt + 1, err.category, err.normalized_signature)
        for sh, (cnt, cat, sig_text) in sig_counts.items():
            if cnt >= 3:
                anomalies.append({
                    "anomaly_type": "recurring_failure_burst",
                    "severity": "warning",
                    "title": f"Recurring {cat} failure signature ({cnt}x)",
                    "evidence": f"Signature '{sig_text[:140]}' occurred {cnt} times.",
                    "signature_hash": sh,
                    "confidence": 0.9,
                })

        # 3. Correlated failed background tasks
        failed_tasks = self.session.scalar(
            select(func.count()).select_from(AgentRun).where(
                AgentRun.project_id == project_id,
                AgentRun.execution_status == "failed",
            )
        ) or 0
        if failed_tasks > 0 and errors:
            anomalies.append({
                "anomaly_type": "correlated_task_failures",
                "severity": "warning",
                "title": "Background investigation failures alongside log errors",
                "evidence": f"{failed_tasks} failed investigation run(s) and {len(errors)} error log(s) observed in project.",
                "confidence": 0.75,
            })

        return {
            "project_id": project_id,
            "total_logs_analyzed": total,
            "error_count": len(errors),
            "anomalies": anomalies,
        }

    def get_correlated_diagnostics(self, user: User, project_id: str) -> Dict[str, Any]:
        self.authz.verify_project_access(user, project_id, Permission.PROJECT_READ)
        groups = self.get_error_groups(user, project_id)
        anomaly_report = self.detect_anomalies(user, project_id)
        incidents = list(
            self.session.scalars(
                select(MonitoringIncident)
                .where(or_(MonitoringIncident.project_id == project_id, MonitoringIncident.project_id.is_(None)))
                .order_by(desc(MonitoringIncident.last_seen_at))
                .limit(10)
            ).all()
        )
        perf_runs = list(
            self.session.scalars(
                select(PerformanceTestRun)
                .where(PerformanceTestRun.project_id == project_id)
                .order_by(desc(PerformanceTestRun.created_at))
                .limit(5)
            ).all()
        )
        failed_web = self.session.scalar(
            select(func.count()).select_from(WebsiteAnalysisRun).where(
                WebsiteAnalysisRun.project_id == project_id,
                WebsiteAnalysisRun.status == "failed",
            )
        ) or 0

        return {
            "project_id": project_id,
            "error_groups": groups[:10],
            "anomalies": anomaly_report["anomalies"],
            "monitoring_incidents": [
                {
                    "id": i.id,
                    "component": i.component,
                    "severity": i.severity,
                    "status": i.status,
                    "title": i.title,
                    "occurrence_count": i.occurrence_count,
                    "last_seen_at": i.last_seen_at.isoformat(),
                }
                for i in incidents
            ],
            "recent_performance_tests": [
                {
                    "id": p.id,
                    "target_url": p.target_url,
                    "status": p.status,
                    "p95_latency_ms": p.p95_latency_ms,
                    "error_rate": p.error_rate,
                    "throughput_rps": p.throughput_rps,
                }
                for p in perf_runs
            ],
            "failed_website_analyses": int(failed_web),
        }

    def retrieve_project_log_and_perf_context(
        self,
        project_id: str,
        query: str,
        top_k: int = 5,
    ) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        """Provides grounded log & performance evidence to InvestigationOrchestrationService."""
        logs = list(
            self.session.scalars(
                select(LogEntry)
                .where(LogEntry.project_id == project_id, LogEntry.severity.in_(["ERROR", "CRITICAL", "WARNING"]))
                .order_by(LogEntry.occurred_at.desc())
                .limit(top_k)
            ).all()
        )
        perf_runs = list(
            self.session.scalars(
                select(PerformanceTestRun)
                .where(PerformanceTestRun.project_id == project_id, PerformanceTestRun.status == "completed")
                .order_by(PerformanceTestRun.created_at.desc())
                .limit(2)
            ).all()
        )
        items: List[Dict[str, Any]] = []
        summary_parts: List[str] = []

        for row in logs:
            items.append({
                "source_file": f"log:{row.service_name}",
                "source_type": "log_intelligence",
                "log_id": row.id,
                "severity": row.severity,
                "category": row.category,
                "request_id": row.request_id,
                "occurred_at": row.occurred_at.isoformat(),
                "confidence": row.confidence,
                "excerpt": row.message[:400],
            })
        if logs:
            summary_parts.append(f"Observed {len(logs)} recent warning/error log entries in project.")

        for pr in perf_runs:
            items.append({
                "source_file": f"perf:{pr.target_url}",
                "source_type": "performance_test",
                "test_id": pr.id,
                "p95_latency_ms": pr.p95_latency_ms,
                "error_rate": pr.error_rate,
                "throughput_rps": pr.throughput_rps,
                "excerpt": f"Perf test on {pr.target_url}: p95={pr.p95_latency_ms}ms, err={pr.error_rate:.2%}, rps={pr.throughput_rps}",
            })
        if perf_runs:
            summary_parts.append(f"Latest performance test p95={perf_runs[0].p95_latency_ms}ms.")

        return items, (" ".join(summary_parts) if summary_parts else None)
