"""FPS and per-stage latency measurement utilities."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List

import numpy as np


@dataclass
class FrameTiming:
    """Per-frame latency breakdown in milliseconds."""

    detect_ms: float = 0.0
    embed_ms: float = 0.0
    match_ms: float = 0.0
    total_ms: float = 0.0

    def as_dict(self) -> Dict[str, float]:
        return {
            "detect_ms": round(self.detect_ms, 3),
            "embed_ms": round(self.embed_ms, 3),
            "match_ms": round(self.match_ms, 3),
            "total_ms": round(self.total_ms, 3),
        }


@dataclass
class StageSummary:
    """Aggregate latency statistics for one pipeline stage."""

    mean_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "mean_ms": round(self.mean_ms, 3),
            "p95_ms": round(self.p95_ms, 3),
            "min_ms": round(self.min_ms, 3),
            "max_ms": round(self.max_ms, 3),
        }


class LatencyTracker:
    """Tracks rolling FPS and per-stage latency statistics across frames."""

    def __init__(self, window_size: int = 30) -> None:
        if window_size < 1:
            raise ValueError("window_size must be at least 1.")
        self.window_size = window_size
        self._frame_times: Deque[float] = deque(maxlen=window_size)
        self._history: List[FrameTiming] = []
        self._last_tick: float | None = None

    def tick(self) -> float:
        """Record a frame completion timestamp and return current rolling FPS."""
        now = time.perf_counter()
        if self._last_tick is not None:
            dt = now - self._last_tick
            if dt > 0:
                self._frame_times.append(dt)
        self._last_tick = now
        return self.fps

    @property
    def fps(self) -> float:
        if not self._frame_times:
            return 0.0
        mean_dt = sum(self._frame_times) / len(self._frame_times)
        return 1.0 / mean_dt if mean_dt > 0 else 0.0

    def record(self, timing: FrameTiming) -> None:
        """Append a FrameTiming sample to history."""
        self._history.append(timing)

    @property
    def count(self) -> int:
        return len(self._history)

    def _summarize(self, values: List[float]) -> StageSummary:
        arr = np.asarray(values, dtype=np.float64)
        return StageSummary(
            mean_ms=float(np.mean(arr)),
            p95_ms=float(np.percentile(arr, 95)),
            min_ms=float(np.min(arr)),
            max_ms=float(np.max(arr)),
        )

    def summary(self) -> Dict[str, object]:
        """Return summary statistics across all recorded frames."""
        if not self._history:
            return {"frames": 0, "estimated_fps": 0.0, "stages": {}}
        stages = {
            "detect_ms": self._summarize([t.detect_ms for t in self._history]).as_dict(),
            "embed_ms": self._summarize([t.embed_ms for t in self._history]).as_dict(),
            "match_ms": self._summarize([t.match_ms for t in self._history]).as_dict(),
            "total_ms": self._summarize([t.total_ms for t in self._history]).as_dict(),
        }
        mean_total = stages["total_ms"]["mean_ms"]
        estimated_fps = 1000.0 / mean_total if mean_total > 0 else 0.0
        return {
            "frames": len(self._history),
            "estimated_fps": round(estimated_fps, 2),
            "stages": stages,
        }


@dataclass
class StageTimer:
    """Context manager for measuring elapsed milliseconds."""

    elapsed_ms: float = 0.0
    _start: float = field(default=0.0, init=False, repr=False)

    def __enter__(self) -> "StageTimer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000.0
