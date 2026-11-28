"""error_analyzer.py - Operational Error and Log Evidence Extraction.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.8)

Provides deterministic evidence extraction and rule-based diagnostic analysis:
1. Extraction of technical entities:
   - Exception class names (e.g. NullPointerException, TimeoutException).
   - File paths and line numbers.
   - IP addresses and network ports.
   - Latencies and duration values.
   - Specific failure indicators (database pool, out-of-memory, authentication).
2. Clearly distinguishes:
   - Observed Evidence: Concrete entities and keywords detected.
   - Possible Interpretation: Contextual interpretation derived strictly from observed evidence.
   - Suggested Investigation Steps: Actionable triage recommendations.
3. Explicit boundary: Does not claim to prove root-cause certainty.
"""

from typing import Dict, Any, List, Optional
import re
from dataclasses import dataclass, asdict

from nlp.preprocessing.text_cleaner import TextCleaner
from nlp.preprocessing.log_preprocessor import LogPreprocessor


# Regex patterns for software engineering evidence extraction
EXCEPTION_PATTERN = re.compile(
    r"\b([A-Z][a-zA-Z0-9_]*(?:Exception|Error|Failure|Timeout|Deadlock|Violation))\b"
)
FILE_LINE_PATTERN = re.compile(
    r"(?:at\s+|in\s+)?([a-zA-Z0-9_\-\.\/\\]+\.(?:py|java|cpp|go|rs|js|ts|c|h))(?::(\d+)|,\s*line\s*(\d+))?"
)
IP_PORT_PATTERN = re.compile(
    r"\b(\d{1,3}(?:\.\d{1,3}){3})(?::(\d{1,5}))?\b"
)
DURATION_PATTERN = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(ms|s|sec|seconds|minutes|min)\b",
    re.IGNORECASE
)
STATUS_CODE_PATTERN = re.compile(
    r"\b(?:HTTP|status|code)[\s:=]*([1-5]\d{2})\b",
    re.IGNORECASE
)


@dataclass
class ErrorAnalysisResult:
    """Structured container for error analysis findings."""
    raw_message: str
    category: str
    observed_evidence: Dict[str, Any]
    possible_interpretation: str
    suggested_investigation_steps: List[str]
    disclaimer: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ErrorAnalyzer:
    """
    Deterministic operational log analyzer and evidence extractor.
    """

    def __init__(self):
        self.preprocessor = LogPreprocessor(mask_entities=True, remove_stop_words=False)

    def analyze(self, raw_message: str, category_hint: Optional[str] = None) -> ErrorAnalysisResult:
        """
        Analyzes a single operational log message.

        Parameters:
        -----------
        raw_message: str
            Raw text of the log or error message.
        category_hint: Optional[str]
            Optional model classification hint (e.g. "Database", "Security").

        Returns:
        --------
        ErrorAnalysisResult: Structured findings with evidence, interpretation, and next steps.
        """
        if not raw_message or not raw_message.strip():
            return ErrorAnalysisResult(
                raw_message="",
                category="Unknown",
                observed_evidence={"error": "Empty or whitespace message"},
                possible_interpretation="No operational log data provided for analysis.",
                suggested_investigation_steps=["Provide a valid log message string."],
                disclaimer="Rule-based triage from observed evidence; does NOT prove root-cause certainty."
            )

        msg_lower = raw_message.lower()

        # 1. Extract concrete entities
        exceptions = EXCEPTION_PATTERN.findall(raw_message)
        file_lines = []
        for m in FILE_LINE_PATTERN.finditer(raw_message):
            path = m.group(1)
            line = m.group(2) or m.group(3)
            file_lines.append(f"{path}:{line}" if line else path)

        ip_ports = []
        for m in IP_PORT_PATTERN.finditer(raw_message):
            ip = m.group(1)
            port = m.group(2)
            ip_ports.append(f"{ip}:{port}" if port else ip)

        durations = [f"{m.group(1)}{m.group(2)}" for m in DURATION_PATTERN.finditer(raw_message)]
        status_codes = STATUS_CODE_PATTERN.findall(raw_message)

        # 2. Extract operational domain indicators
        is_database = any(k in msg_lower for k in [
            "database", "connection pool", "deadlock", "postgres", "mysql",
            "sql", "transaction", "replica", "table", "query"
        ])
        is_network = any(k in msg_lower for k in [
            "network", "timeout", "connection refused", "reset by peer",
            "gateway", "packet", "dns", "unreachable", "handshake"
        ])
        is_security = any(k in msg_lower for k in [
            "unauthorized", "authentication", "forbidden", "permission denied",
            "token invalid", "token signature", "sandbox", "privilege", "attack"
        ])
        is_resource = any(k in msg_lower for k in [
            "out of memory", "oom", "exhausted", "disk space", "cpu core",
            "thread pool", "heap", "quota", "context-switch"
        ])
        is_application = any(k in msg_lower for k in [
            "nullpointer", "indexerror", "keyerror", "assertion", "uncaught",
            "unhandled", "service", "crash", "segmentation fault"
        ])

        # Infer category if hint not provided
        inferred_category = category_hint or "Application"
        if not category_hint:
            if is_database:
                inferred_category = "Database"
            elif is_security:
                inferred_category = "Security"
            elif is_network:
                inferred_category = "Network"
            elif is_resource:
                inferred_category = "Resource"
            elif is_application:
                inferred_category = "Application"

        observed = {
            "exceptions": sorted(list(set(exceptions))),
            "file_references": sorted(list(set(file_lines))),
            "ip_endpoints": sorted(list(set(ip_ports))),
            "durations": durations,
            "status_codes": status_codes,
            "domain_flags": {
                "database_indicators": is_database,
                "network_indicators": is_network,
                "security_indicators": is_security,
                "resource_indicators": is_resource,
                "application_indicators": is_application,
            }
        }

        # 3. Formulate possible interpretation based on extracted facts
        interpretations = []
        investigation_steps = []

        if is_database:
            if "pool" in msg_lower and "exhausted" in msg_lower:
                interpretations.append("Database client connection pool saturation detected.")
                investigation_steps.append("Check active client connections against max_connections pool setting.")
                investigation_steps.append("Identify long-running or uncommitted database transactions holding connections.")
            elif "deadlock" in msg_lower:
                interpretations.append("Concurrent transaction lock conflict (deadlock) caused transaction abort.")
                investigation_steps.append("Review database lock graphs and transaction execution order.")
            else:
                interpretations.append("Database communication or query failure detected.")
                investigation_steps.append("Inspect database server health and query latency metrics.")

        if is_network:
            if "timeout" in msg_lower:
                interpretations.append("Network request failed to complete within expected latency boundary.")
                investigation_steps.append("Verify downstream endpoint availability and network route round-trip times.")
            elif "refused" in msg_lower or "reset" in msg_lower:
                interpretations.append("Upstream service rejected connection or terminated socket unexpectedly.")
                investigation_steps.append("Check target service process status and listening ports.")

        if is_security:
            interpretations.append("Access control rejection: authorization or authentication check failed.")
            investigation_steps.append("Audit caller credentials, token expiration, and security group permissions.")
            investigation_steps.append("Check for unusual request origins or potential credential brute-forcing.")

        if is_resource:
            interpretations.append("System resource capacity threshold exceeded.")
            investigation_steps.append("Review container/host memory utilization, heap dumps, and disk usage.")
            investigation_steps.append("Consider scaling resource limits or provisioning additional worker nodes.")

        if is_application and not (is_database or is_network or is_security or is_resource):
            interpretations.append("Internal software defect or unhandled exception during execution.")
            investigation_steps.append("Inspect stack trace at referenced file and line numbers.")
            investigation_steps.append("Validate input parameters and preconditions leading to the failure.")

        if not interpretations:
            interpretations.append("Informational or unclassified operational event.")
            investigation_steps.append("Verify whether this log indicates normal system operation.")

        return ErrorAnalysisResult(
            raw_message=raw_message,
            category=inferred_category,
            observed_evidence=observed,
            possible_interpretation=" ".join(interpretations),
            suggested_investigation_steps=investigation_steps,
            disclaimer="Rule-based diagnostic triage derived from observed log patterns; does NOT prove root-cause certainty."
        )
