"""rate_limit.py - Thread-Safe Sliding-Window Rate Limiter & Brute-Force Tracker.

AutoOps AI - Phase 11: Evaluation, Optimization & Hardening (Subphase 11.3)
"""

from collections import deque
import threading
import time
from typing import Deque, Dict, Tuple


class SlidingWindowRateLimiter:
    """In-memory sliding-window rate limiter keyed by client/endpoint identifier."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: Dict[str, Deque[float]] = {}

    def allow(self, key: str, max_requests: int, window_seconds: int) -> Tuple[bool, int]:
        """
        Checks whether a request for `key` is within limits.
        Returns (allowed, retry_after_seconds).
        """
        now = time.monotonic()
        cutoff = now - max(1, window_seconds)
        with self._lock:
            bucket = self._buckets.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= max_requests:
                retry_after = max(1, int(bucket[0] + window_seconds - now) + 1)
                return False, retry_after
            bucket.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


class LoginAttemptTracker:
    """Tracks repeated failed login attempts and enforces temporary lockouts."""

    def __init__(self, max_failures: int = 10, window_seconds: int = 300) -> None:
        self.max_failures = max(1, max_failures)
        self.window_seconds = max(10, window_seconds)
        self._lock = threading.Lock()
        self._failures: Dict[str, Deque[float]] = {}

    def is_locked(self, key: str) -> Tuple[bool, int]:
        """Returns (is_locked, retry_after_seconds)."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._failures.get(key)
            if not bucket:
                return False, 0
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_failures:
                retry_after = max(1, int(bucket[0] + self.window_seconds - now) + 1)
                return True, retry_after
            return False, 0

    def record_failure(self, key: str) -> Tuple[bool, int]:
        """Records a failed login attempt and returns updated (is_locked, retry_after_seconds)."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._failures.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            bucket.append(now)
            if len(bucket) >= self.max_failures:
                retry_after = max(1, int(bucket[0] + self.window_seconds - now) + 1)
                return True, retry_after
            return False, 0

    def record_success(self, key: str) -> None:
        """Clears failure history after a successful authentication."""
        with self._lock:
            self._failures.pop(key, None)

    def reset(self) -> None:
        with self._lock:
            self._failures.clear()
