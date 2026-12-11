"""autonomous_rca_service.py - Autonomous Evidence Correlation, Timeline & Root-Cause Analysis.

AutoOps AI - Phase 13: Product & Feature Expansion (Subphase 13.5)

Correlates evidence across Phase 13.1-13.4 modules without fabricating data:
- GitHub repository RAG evidence & local workspace RAG evidence
- Website discovery & analysis evidence
- Monitoring incidents, snapshots, and request IDs
- Log intelligence errors, signatures, and performance test results
- Background task / run failures

Strictly diagnostic: never modifies source code or applies patches automatically.
"""

from typing import Any, Dict, List, Optional, Tuple
from sqlalchemy import desc, or_, select
from sqlalchemy.orm import Session

from ..db.models import (
    AgentRun,
    ConnectedRepository,
    LogEntry,
    MonitoringIncident,
    MonitoringSnapshot,
    PerformanceTestRun,
    ProjectWebsite,
    WebsiteAnalysisRun,
)


class AutonomousRCAService:
    """Builds evidence-backed timelines, ranked hypotheses, and prioritized recommendations."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def analyze(
        self,
        project_id: str,
        task_title: str,
        task_description: str,
        rag_evidence: List[Dict[str, Any]],
        limitations: List[str],
    ) -> Dict[str, Any]:
        unavailable_sources: List[str] = []
        missing_evidence: List[str] = list(limitations)
        unresolved_questions: List[str] = []

        # 1. Gather project-scoped signals safely (partial failures must not crash investigation)
        logs: List[LogEntry] = []
        try:
            logs = list(
                self.session.scalars(
                    select(LogEntry)
                    .where(LogEntry.project_id == project_id)
                    .order_by(desc(LogEntry.occurred_at))
                    .limit(100)
                ).all()
            )
        except Exception as exc:
            unavailable_sources.append(f"log_entries ({type(exc).__name__})")

        incidents: List[MonitoringIncident] = []
        try:
            incidents = list(
                self.session.scalars(
                    select(MonitoringIncident)
                    .where(or_(MonitoringIncident.project_id == project_id, MonitoringIncident.project_id.is_(None)))
                    .order_by(desc(MonitoringIncident.last_seen_at))
                    .limit(20)
                ).all()
            )
        except Exception as exc:
            unavailable_sources.append(f"monitoring_incidents ({type(exc).__name__})")

        snapshots: List[MonitoringSnapshot] = []
        try:
            snapshots = list(
                self.session.scalars(
                    select(MonitoringSnapshot).order_by(desc(MonitoringSnapshot.recorded_at)).limit(10)
                ).all()
            )
        except Exception as exc:
            unavailable_sources.append(f"monitoring_snapshots ({type(exc).__name__})")

        perf_runs: List[PerformanceTestRun] = []
        try:
            perf_runs = list(
                self.session.scalars(
                    select(PerformanceTestRun)
                    .where(PerformanceTestRun.project_id == project_id)
                    .order_by(desc(PerformanceTestRun.created_at))
                    .limit(10)
                ).all()
            )
        except Exception as exc:
            unavailable_sources.append(f"performance_test_runs ({type(exc).__name__})")

        failed_agent_runs: List[AgentRun] = []
        try:
            failed_agent_runs = list(
                self.session.scalars(
                    select(AgentRun)
                    .where(AgentRun.project_id == project_id, AgentRun.execution_status == "failed")
                    .order_by(desc(AgentRun.created_at))
                    .limit(10)
                ).all()
            )
        except Exception as exc:
            unavailable_sources.append(f"agent_runs ({type(exc).__name__})")

        failed_web_runs: List[WebsiteAnalysisRun] = []
        try:
            failed_web_runs = list(
                self.session.scalars(
                    select(WebsiteAnalysisRun)
                    .where(WebsiteAnalysisRun.project_id == project_id, WebsiteAnalysisRun.status == "failed")
                    .order_by(desc(WebsiteAnalysisRun.created_at))
                    .limit(10)
                ).all()
            )
        except Exception as exc:
            unavailable_sources.append(f"website_analysis_runs ({type(exc).__name__})")

        repo_count = self.session.query(ConnectedRepository).filter(ConnectedRepository.project_id == project_id).count()
        site_count = self.session.query(ProjectWebsite).filter(ProjectWebsite.project_id == project_id).count()

        if not logs:
            missing_evidence.append("No project operational logs have been ingested.")
            unresolved_questions.append("Were runtime error logs generated around the time of the failure?")
        if repo_count == 0 and not any(e.get("source_type") != "website" for e in rag_evidence):
            missing_evidence.append("No GitHub repository or local workspace source code is indexed.")
        if site_count == 0:
            missing_evidence.append("No public website URL is registered for application discovery.")

        # 2. Build chronological timeline
        timeline: List[Dict[str, Any]] = []
        for log in logs:
            if log.severity in ("ERROR", "CRITICAL", "WARNING"):
                timeline.append({
                    "timestamp": log.occurred_at.isoformat(),
                    "source": f"log:{log.service_name}",
                    "event_type": f"log_{log.severity.lower()}",
                    "severity": log.severity.lower(),
                    "summary": log.message[:220],
                    "reference": f"log:{log.id}" + (f" (req={log.request_id})" if log.request_id else ""),
                })
        for inc in incidents:
            timeline.append({
                "timestamp": inc.first_seen_at.isoformat(),
                "source": f"monitoring:{inc.component}",
                "event_type": "incident_opened",
                "severity": inc.severity,
                "summary": f"{inc.title} ({inc.occurrence_count}x)",
                "reference": f"incident:{inc.id}",
            })
            if inc.status == "resolved" and inc.resolved_at is not None:
                timeline.append({
                    "timestamp": inc.resolved_at.isoformat(),
                    "source": f"monitoring:{inc.component}",
                    "event_type": "incident_resolved",
                    "severity": "info",
                    "summary": f"Recovered: {inc.title}",
                    "reference": f"incident:{inc.id}",
                })
        for pr in perf_runs:
            ts = (pr.completed_at or pr.started_at or pr.created_at).isoformat()
            timeline.append({
                "timestamp": ts,
                "source": "performance_test",
                "event_type": f"perf_test_{pr.status}",
                "severity": "warning" if pr.error_rate > 0.05 or pr.p95_latency_ms > 1000.0 else "info",
                "summary": f"Perf test on {pr.target_url}: p95={pr.p95_latency_ms}ms, err={pr.error_rate:.1%}",
                "reference": f"perf:{pr.id}",
            })
        for ar in failed_agent_runs:
            ts = (ar.completed_at or ar.started_at or ar.created_at).isoformat()
            timeline.append({
                "timestamp": ts,
                "source": "agent_executor",
                "event_type": "investigation_run_failed",
                "severity": "warning",
                "summary": f"Investigation run failed: {(ar.error_message or 'unknown error')[:160]}",
                "reference": f"run:{ar.id}",
            })

        timeline.sort(key=lambda item: item["timestamp"])
        earliest_failure = next((e for e in timeline if e["severity"] in ("critical", "error", "warning")), None)
        recovery_signals = [e for e in timeline if e["event_type"] == "incident_resolved"]

        # 3. Correlate request IDs & cross-module signals
        request_ids = sorted({l.request_id for l in logs if l.request_id})[:15]
        error_logs = [l for l in logs if l.severity in ("ERROR", "CRITICAL")]
        open_incidents = [i for i in incidents if i.status == "open"]
        latest_snap = snapshots[0] if snapshots else None

        correlated_signals = {
            "log_errors_count": len(error_logs),
            "log_warnings_count": sum(1 for l in logs if l.severity == "WARNING"),
            "open_incidents_count": len(open_incidents),
            "perf_tests_count": len(perf_runs),
            "failed_agent_runs_count": len(failed_agent_runs),
            "failed_website_runs_count": len(failed_web_runs),
            "rag_evidence_count": len(rag_evidence),
            "correlated_request_ids": request_ids,
        }

        # 4. Generate & rank multiple plausible root-cause hypotheses with supporting & contradicting evidence
        hypotheses: List[Dict[str, Any]] = []
        combined_query = f"{task_title} {task_description}".lower()

        def _add_hypothesis(
            hid: str,
            title: str,
            category: str,
            supporting: List[str],
            contradicting: List[str],
            base_score: float,
            explanation: str,
        ) -> None:
            if not supporting:
                return
            penalty = min(0.25, 0.08 * len(contradicting))
            conf = round(max(0.15, min(0.95, base_score - penalty)), 2)
            hypotheses.append({
                "hypothesis_id": hid,
                "title": title,
                "category": category,
                "classification": "inferred_hypothesis",
                "confidence": conf,
                "confidence_explanation": explanation,
                "supporting_evidence": supporting,
                "contradicting_evidence": contradicting,
            })

        # Hypothesis A: Database / Connection Pool Exhaustion
        db_logs = [l for l in error_logs if l.category == "database"]
        db_incs = [i for i in incidents if i.component == "database"]
        db_sup = [f"log:{l.id} ({l.service_name}): {l.message[:120]}" for l in db_logs[:3]]
        db_sup.extend(f"incident:{i.id}: {i.title}" for i in db_incs[:2])
        if any("db" in str(e.get("source_file", "")).lower() or "pool" in str(e.get("excerpt", "")).lower() for e in rag_evidence):
            db_sup.append("Repository/RAG evidence references database pool handling.")
        db_contra: List[str] = []
        if latest_snap is not None and latest_snap.db_ok and not db_incs:
            db_contra.append(f"Latest monitoring snapshot reports db_ok=True (latency={latest_snap.db_latency_ms}ms).")
        if db_sup:
            _add_hypothesis(
                "hyp_database",
                "Database connectivity or connection-pool saturation",
                "database",
                db_sup,
                db_contra,
                min(0.88, 0.55 + 0.1 * len(db_sup) + (0.08 if "db" in combined_query or "pool" in combined_query else 0.0)),
                "Scored from database-categorized error logs, DB monitoring incidents, and repository references; reduced if DB readiness is healthy.",
            )

        # Hypothesis B: Upstream Latency / Timeout / Network Degradation
        net_logs = [l for l in error_logs if l.category in ("timeout", "network")]
        lat_incs = [i for i in incidents if i.metric_name in ("p95_latency_ms", "error_rate")]
        slow_perf = [p for p in perf_runs if p.error_rate > 0.05 or p.p95_latency_ms > 1000.0]
        net_sup = [f"log:{l.id}: {l.message[:120]}" for l in net_logs[:3]]
        net_sup.extend(f"incident:{i.id}: {i.title}" for i in lat_incs[:2])
        net_sup.extend(f"perf:{p.id}: p95={p.p95_latency_ms}ms, err={p.error_rate:.1%}" for p in slow_perf[:2])
        net_contra = [
            f"perf:{p.id} passed with {p.error_rate:.1%} errors and p95={p.p95_latency_ms}ms."
            for p in perf_runs if p.status == "completed" and p.error_rate <= 0.01 and p.p95_latency_ms <= 500.0
        ][:2]
        if net_sup:
            _add_hypothesis(
                "hyp_latency_network",
                "Upstream dependency timeout or elevated API latency",
                "network_latency",
                net_sup,
                net_contra,
                min(0.86, 0.52 + 0.1 * len(net_sup)),
                "Scored from timeout/network error logs, API latency/error-rate incidents, and performance test bottlenecks.",
            )

        # Hypothesis C: Code / Runtime Defect traced via RAG or Failed Runs
        code_ev = [e for e in rag_evidence if e.get("source_type") in ("github_repository", None)]
        code_sup = [f"rag:{e.get('source_file')}#{e.get('chunk_id')}" for e in code_ev[:3]]
        runtime_logs = [l for l in error_logs if l.category in ("runtime_exception", "validation")]
        code_sup.extend(f"log:{l.id}: {l.message[:120]}" for l in runtime_logs[:2])
        if failed_agent_runs:
            code_sup.append(f"{len(failed_agent_runs)} failed background investigation run(s) recorded.")
        if code_sup:
            _add_hypothesis(
                "hyp_code_defect",
                "Application logic or configuration defect in referenced components",
                "application_code",
                code_sup,
                [],
                min(0.82, 0.48 + 0.08 * len(code_sup)),
                "Scored from retrieved repository/workspace code chunks and runtime/validation log exceptions.",
            )

        # Hypothesis D: Website / Frontend Availability or Content Issue
        web_ev = [e for e in rag_evidence if e.get("source_type") == "website"]
        web_sup = [f"website:{e.get('page_url')}#{e.get('chunk_id')}" for e in web_ev[:2]]
        web_sup.extend(f"website_run_failed:{w.id}: {(w.error_message or '')[:100]}" for w in failed_web_runs[:2])
        if web_sup:
            _add_hypothesis(
                "hyp_website",
                "Public web endpoint availability or discovered application behavior issue",
                "website",
                web_sup,
                [],
                min(0.75, 0.45 + 0.1 * len(web_sup)),
                "Scored from discovered website RAG evidence and website analysis failures.",
            )

        if not hypotheses:
            unresolved_questions.append("Insufficient correlated failure evidence to isolate a specific root cause.")
            hypotheses.append({
                "hypothesis_id": "hyp_insufficient_evidence",
                "title": "Insufficient runtime evidence to confirm root cause",
                "category": "insufficient_evidence",
                "classification": "inferred_hypothesis",
                "confidence": 0.25,
                "confidence_explanation": "Low confidence because no correlated error logs, open incidents, or failing performance tests were observed.",
                "supporting_evidence": [f"Task context: {task_title}"],
                "contradicting_evidence": missing_evidence[:3],
            })

        hypotheses.sort(key=lambda h: h["confidence"], reverse=True)

        # 5. Prioritized, safety-classified actionable recommendations (no automatic execution)
        recommendations: List[Dict[str, Any]] = []
        top_cat = hypotheses[0]["category"]
        if top_cat == "database":
            recommendations.append({
                "priority": "high",
                "action": "Inspect database connection pool saturation and active queries for the affected service.",
                "rationale": "Database errors/incidents ranked highest among correlated signals.",
                "safety_classification": "safe_diagnostic",
            })
        if top_cat == "network_latency" or slow_perf:
            recommendations.append({
                "priority": "high",
                "action": "Run a bounded performance test and inspect upstream timeout/retry configuration.",
                "rationale": "Latency or timeout evidence was observed in logs, incidents, or perf runs.",
                "safety_classification": "safe_diagnostic",
            })
        if rag_evidence:
            recommendations.append({
                "priority": "medium",
                "action": f"Review referenced source/evidence items ({len(rag_evidence)} chunk(s)) and add targeted regression tests.",
                "rationale": "Retrieved repository/website evidence matched the investigation query.",
                "safety_classification": "safe_diagnostic",
            })
        if missing_evidence:
            recommendations.append({
                "priority": "medium",
                "action": "Ingest recent application logs and ensure repository/website sources are indexed before re-investigating.",
                "rationale": "Filling missing evidence gaps improves root-cause ranking confidence.",
                "safety_classification": "safe_diagnostic",
            })
        recommendations.append({
            "priority": "low",
            "action": "If a configuration or pool-size change is required, submit an explicit human-approved patch rather than modifying production state directly.",
            "rationale": "Configuration or code modifications can disrupt live traffic and require approval.",
            "safety_classification": "potentially_disruptive",
        })

        return {
            "correlation_note": "Correlated signals indicate temporal/contextual association, not automatic proof of causation.",
            "correlated_signals": correlated_signals,
            "timeline": timeline[:40],
            "earliest_failure": earliest_failure,
            "recovery_signals": recovery_signals[:5],
            "ranked_hypotheses": hypotheses,
            "prioritized_recommendations": recommendations,
            "missing_evidence": list(dict.fromkeys(missing_evidence)),
            "unresolved_questions": list(dict.fromkeys(unresolved_questions)),
            "unavailable_sources": unavailable_sources,
        }
