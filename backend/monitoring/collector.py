"""collector.py - Bounded In-Memory Request Telemetry & Resource Metrics Collector.

AutoOps AI - Phase 13: Product & Feature Expansion (Subphase 13.3)
"""

from collections import deque
from dataclasses import dataclass
import os
import threading
import time
from typing import Any, Deque, Dict, List, Optional


@dataclass(frozen=True)
class SystemResourceMetrics:
    cpu_percent: Optional[float]
    memory_percent: Optional[float]
    process_memory_mb: Optional[float]
    source: str


def collect_system_resources() -> SystemResourceMetrics:
    """
    Collects CPU and memory utilization using psutil if installed, or safe stdlib/OS
    fallbacks. Returns None for metrics that cannot be reliably measured.
    """
    try:
        import psutil  # type: ignore

        proc = psutil.Process(os.getpid())
        mem_info = proc.memory_info()
        vm = psutil.virtual_memory()
        cpu_pct = psutil.cpu_percent(interval=None)
        return SystemResourceMetrics(
            cpu_percent=round(float(cpu_pct), 2),
            memory_percent=round(float(vm.percent), 2),
            process_memory_mb=round(float(mem_info.rss) / (1024 * 1024), 2),
            source="psutil",
        )
    except Exception:
        pass

    # Stdlib fallback on POSIX (os.getloadavg) when psutil is unavailable
    cpu_pct: Optional[float] = None
    try:
        if hasattr(os, "getloadavg"):
            load1, _, _ = os.getloadavg()
            cpus = os.cpu_count() or 1
            cpu_pct = round(min(100.0, (load1 / cpus) * 100.0), 2)
    except Exception:
        cpu_pct = None

    return SystemResourceMetrics(
        cpu_percent=cpu_pct,
        memory_percent=None,
        process_memory_mb=None,
        source="stdlib_partial" if cpu_pct is not None else "unavailable",
    )


def _percentile(sorted_vals: List[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 2)
    idx = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    val = sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])
    return round(val, 2)


class MetricsCollector:
    """Thread-safe bounded sliding-window HTTP telemetry collector."""

    def __init__(self, max_samples: int = 1000, slow_request_ms: float = 1000.0) -> None:
        self._lock = threading.Lock()
        self._slow_request_ms = slow_request_ms
        self._durations: Deque[float] = deque(maxlen=max_samples)
        self._slow_requests: Deque[Dict[str, Any]] = deque(maxlen=50)
        self._endpoint_samples: Dict[str, Deque[float]] = {}
        self._endpoint_counts: Dict[str, Dict[str, int]] = {}
        self._max_endpoints = 200
        self._started_at = time.monotonic()
        self._total_requests = 0
        self._error_5xx_count = 0
        self._error_4xx_count = 0
        self._status_buckets: Dict[str, int] = {"2xx": 0, "3xx": 0, "4xx": 0, "5xx": 0}

    def record_request(
        self,
        method: str,
        path: str,
        status_code: int,
        duration_ms: float,
        request_id: str = "-",
    ) -> None:
        with self._lock:
            self._total_requests += 1
            self._durations.append(float(duration_ms))

            if 200 <= status_code < 300:
                self._status_buckets["2xx"] += 1
            elif 300 <= status_code < 400:
                self._status_buckets["3xx"] += 1
            elif 400 <= status_code < 500:
                self._status_buckets["4xx"] += 1
                self._error_4xx_count += 1
            elif status_code >= 500:
                self._status_buckets["5xx"] += 1
                self._error_5xx_count += 1

            if duration_ms >= self._slow_request_ms:
                self._slow_requests.append({
                    "method": method,
                    "path": path,
                    "status_code": status_code,
                    "duration_ms": round(duration_ms, 2),
                    "request_id": request_id,
                    "timestamp": time.time(),
                })

            ep_key = f"{method.upper()} {path[:120]}"
            if ep_key not in self._endpoint_samples:
                if len(self._endpoint_samples) >= self._max_endpoints:
                    oldest_key = next(iter(self._endpoint_samples))
                    self._endpoint_samples.pop(oldest_key, None)
                    self._endpoint_counts.pop(oldest_key, None)
                self._endpoint_samples[ep_key] = deque(maxlen=100)
                self._endpoint_counts[ep_key] = {"count": 0, "error_5xx": 0}
            self._endpoint_samples[ep_key].append(float(duration_ms))
            self._endpoint_counts[ep_key]["count"] += 1
            if status_code >= 500:
                self._endpoint_counts[ep_key]["error_5xx"] += 1

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            durations = sorted(self._durations)
            total = self._total_requests
            err_5xx = self._error_5xx_count
            err_4xx = self._error_4xx_count
            avg_ms = round(sum(durations) / len(durations), 2) if durations else 0.0
            error_rate = round(err_5xx / total, 4) if total > 0 else 0.0
            elapsed = max(0.001, time.monotonic() - self._started_at)
            throughput_rps = round(total / elapsed, 3)

            endpoint_stats: List[Dict[str, Any]] = []
            for ep_key, ep_durs in self._endpoint_samples.items():
                sorted_ep = sorted(ep_durs)
                counts = self._endpoint_counts.get(ep_key, {"count": 0, "error_5xx": 0})
                endpoint_stats.append({
                    "endpoint": ep_key,
                    "count": counts["count"],
                    "error_5xx": counts["error_5xx"],
                    "avg_latency_ms": round(sum(sorted_ep) / len(sorted_ep), 2) if sorted_ep else 0.0,
                    "p95_latency_ms": _percentile(sorted_ep, 95.0),
                    "max_latency_ms": round(sorted_ep[-1], 2) if sorted_ep else 0.0,
                })
            endpoint_stats.sort(key=lambda e: e["p95_latency_ms"], reverse=True)
            slow_endpoints = [e for e in endpoint_stats if e["p95_latency_ms"] >= self._slow_request_ms][:10]

            return {
                "total_requests": total,
                "error_5xx_count": err_5xx,
                "error_4xx_count": err_4xx,
                "error_rate": error_rate,
                "throughput_rps": throughput_rps,
                "avg_latency_ms": avg_ms,
                "p50_latency_ms": _percentile(durations, 50.0),
                "p95_latency_ms": _percentile(durations, 95.0),
                "p99_latency_ms": _percentile(durations, 99.0),
                "status_distribution": dict(self._status_buckets),
                "slow_requests_count": len(self._slow_requests),
                "recent_slow_requests": list(self._slow_requests)[-10:],
                "endpoint_stats": endpoint_stats[:20],
                "slow_endpoints": slow_endpoints,
            }
