"""error_prioritizer.py - Explainable Evidence-Based Error Prioritization.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.8)

Provides deterministic, explainable operational triage prioritization:
1. Priority Levels:
   - P1_CRITICAL: Immediate outage risk (deadlock, OOM, root auth breach, system crash).
   - P2_HIGH: Degraded functionality (timeouts, connection exhaustion, permission denied).
   - P3_MEDIUM: Recoverable warning (slow queries, retries, transient packet drop).
   - P4_LOW: Minor or informational event (health check pass, routine metrics).
2. Explainable Contributing Factors:
   - Documents each evidence rule triggered (severity, domain terms, recurrence).
3. Explicit boundary:
   - Prioritization is a heuristic triage ranking, not a verified financial or business impact assessment.
"""

from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict


@dataclass
class PrioritizationResult:
    """Structured container for prioritization decisions."""
    priority: str
    priority_score: float
    contributing_factors: List[str]
    decision_rules: List[str]
    disclaimer: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ErrorPrioritizer:
    """
    Evaluates log messages and assigns explainable triage priorities.
    """

    SEVERITY_BASE_SCORES = {
        "CRITICAL": 4.0,
        "FATAL": 4.0,
        "ERROR": 3.0,
        "WARN": 2.0,
        "WARNING": 2.0,
        "INFO": 1.0,
        "DEBUG": 0.5
    }

    def prioritize(
        self,
        message: str,
        severity: Optional[str] = None,
        occurrences: int = 1,
        category: Optional[str] = None
    ) -> PrioritizationResult:
        """
        Prioritizes an operational event.

        Parameters:
        -----------
        message: str
            Log or error text.
        severity: Optional[str]
            Optional log severity string (e.g. "CRITICAL", "ERROR").
        occurrences: int
            Recurrence frequency count.
        category: Optional[str]
            Domain category classification.

        Returns:
        --------
        PrioritizationResult: Result containing level, score, factors, and decision rules.
        """
        msg_lower = (message or "").lower()
        factors: List[str] = []
        rules: List[str] = []

        # 1. Base score from explicit severity
        sev_clean = (severity or "").upper().strip()
        base_score = self.SEVERITY_BASE_SCORES.get(sev_clean, 2.0)
        score = base_score

        if sev_clean in self.SEVERITY_BASE_SCORES:
            factors.append(f"Base severity '{sev_clean}' contributed +{base_score:.1f}")
            rules.append(f"Rule SEV_{sev_clean}")
        else:
            factors.append("No explicit severity specified; applied default base score of +2.0")
            rules.append("Rule SEV_DEFAULT")

        # 2. Critical system impact terms
        if any(w in msg_lower for w in ["deadlock", "out of memory", "oom", "kernel panic", "segmentation fault"]):
            score += 2.0
            factors.append("Critical resource disruption keywords detected (+2.0)")
            rules.append("Rule RESOURCE_CRITICAL_DISRUPTION")

        # 3. Connection and resource pool saturation
        if any(w in msg_lower for w in ["exhausted", "pool exhausted", "capacity exceeded", "disk space"]):
            score += 1.5
            factors.append("Resource or connection pool saturation detected (+1.5)")
            rules.append("Rule RESOURCE_POOL_EXHAUSTION")

        # 4. Security violation indicators
        if any(w in msg_lower for w in ["unauthorized", "sandbox violation", "privilege", "token invalid", "brute force"]):
            score += 1.5
            factors.append("Security or authorization violation indicators detected (+1.5)")
            rules.append("Rule SECURITY_VIOLATION")

        # 5. Network timeouts and latency degradation
        if any(w in msg_lower for w in ["timeout", "connection refused", "reset by peer", "bad gateway"]):
            score += 1.0
            factors.append("Network connectivity failure or timeout detected (+1.0)")
            rules.append("Rule NETWORK_DEGRADATION")

        # 6. Recurrence frequency weighting
        if occurrences > 10:
            score += 1.5
            factors.append(f"High incident recurrence ({occurrences} events) (+1.5)")
            rules.append("Rule FREQUENCY_HIGH")
        elif occurrences > 2:
            score += 0.5
            factors.append(f"Repeated incident occurrence ({occurrences} events) (+0.5)")
            rules.append("Rule FREQUENCY_MODERATE")

        # 7. Normal operation suppression
        if any(w in msg_lower for w in ["successfully", "health check passed", "started service", "listening at"]):
            score -= 2.0
            factors.append("Routine operational or success indicators detected (-2.0)")
            rules.append("Rule ROUTINE_SUCCESS_SUPPRESSION")

        # Threshold to priority level mapping
        if score >= 5.0:
            level = "P1_CRITICAL"
        elif score >= 3.5:
            level = "P2_HIGH"
        elif score >= 2.0:
            level = "P3_MEDIUM"
        else:
            level = "P4_LOW"

        return PrioritizationResult(
            priority=level,
            priority_score=round(score, 2),
            contributing_factors=factors,
            decision_rules=rules,
            disclaimer="Prioritization represents heuristic triage ranking; does NOT reflect certified business risk."
        )
