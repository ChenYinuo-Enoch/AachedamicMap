from __future__ import annotations

import threading
from typing import Any


class KVCacheTiming:
    """Process-local timing accumulator for existing KV cache clear calls."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._calls = 0
            self._total_seconds = 0.0
            self._min_seconds: float | None = None
            self._max_seconds = 0.0
            self._failures = 0

    def record(self, elapsed_seconds: float, *, success: bool) -> None:
        elapsed = max(0.0, float(elapsed_seconds))
        with self._lock:
            self._calls += 1
            self._total_seconds += elapsed
            self._min_seconds = (
                elapsed if self._min_seconds is None else min(self._min_seconds, elapsed)
            )
            self._max_seconds = max(self._max_seconds, elapsed)
            if not success:
                self._failures += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            calls = self._calls
            total = self._total_seconds
            return {
                "calls": calls,
                "total_seconds": round(total, 6),
                "average_seconds": round(total / calls, 6) if calls else 0.0,
                "min_seconds": round(self._min_seconds, 6)
                if self._min_seconds is not None
                else None,
                "max_seconds": round(self._max_seconds, 6),
                "failures": self._failures,
            }
