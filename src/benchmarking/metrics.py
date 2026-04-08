"""
Benchmarking metrics protocol and implementations.

Design goals:
  1. NullMetrics is the default — zero overhead in production video mode.
     All methods are no-ops so the compiler can eliminate them.
  2. LiveBenchmarkMetrics runs the async worker thread pattern from the
     original live_benchmark_dual.py — GStreamer bus thread never blocks.
  3. FileBenchmarkMetrics replaces the 7 module-level globals in benchmark_system.py.

The Protocol exists only for documentation/type-checking. Python doesn't
enforce it at runtime (no ABC overhead on the hot path).
"""
from __future__ import annotations

import queue
import threading
import time
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    pass


# ---------------------------------------------------------------------------
# Protocol (structural typing — no runtime cost)
# ---------------------------------------------------------------------------

@runtime_checkable
class MetricsHooks(Protocol):
    def on_frame_start(self, source_id: int, frame_num: int) -> None: ...
    def on_inference_done(self, source_id: int, n_detections: int) -> None: ...
    def on_tracking_done(self, source_id: int, found: bool) -> None: ...
    def on_bounce(self, source_id: int) -> None: ...
    def on_frame_complete(self) -> None: ...
    def flush(self) -> None: ...


# ---------------------------------------------------------------------------
# NullMetrics — used in video display mode, zero runtime cost
# ---------------------------------------------------------------------------

class NullMetrics:
    """No-op metrics for modes where benchmarking is not needed."""
    def on_frame_start(self, source_id: int, frame_num: int) -> None: pass
    def on_inference_done(self, source_id: int, n_detections: int) -> None: pass
    def on_tracking_done(self, source_id: int, found: bool) -> None: pass
    def on_bounce(self, source_id: int) -> None: pass
    def on_frame_complete(self) -> None: pass
    def flush(self) -> None: pass


# ---------------------------------------------------------------------------
# LiveBenchmarkMetrics — async worker pattern from live_benchmark_dual.py
# ---------------------------------------------------------------------------

class LiveBenchmarkMetrics:
    """
    Thread-safe metrics collection for live USB camera benchmarking.

    The probe runs in the GStreamer bus thread. All heavy work is offloaded
    to a daemon worker via a bounded queue so the bus thread is never stalled.

    Queue capacity (120 frames) gives ~1.2s of slack at 100 FPS before
    frames start dropping — acceptable for a benchmark measurement tool.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._start_time = time.time()

        self._capture_frames: dict[int, int]   = {}
        self._capture_start:  dict[int, float] = {}
        self._inference_frames: int = 0
        self._total_detections: int = 0
        self._track_frames: int = 0
        self._track_disconnects: int = 0
        self._bounces: int = 0

        # Async worker — consumes plain dicts pushed from the GStreamer probe
        self._queue: queue.Queue[dict | None] = queue.Queue(maxsize=120)
        self._worker = threading.Thread(target=self._drain, daemon=True)
        self._worker.start()

    # ------------------------------------------------------------------
    # Probe-side interface (called from GStreamer bus thread)
    # ------------------------------------------------------------------

    def on_frame_start(self, source_id: int, frame_num: int) -> None:
        with self._lock:
            if source_id not in self._capture_frames:
                self._capture_frames[source_id] = 0
                self._capture_start[source_id]  = time.time()
            self._capture_frames[source_id] += 1

    def on_inference_done(self, source_id: int, n_detections: int) -> None:
        # Push to worker — non-blocking, drop if full
        try:
            self._queue.put_nowait({"source_id": source_id, "n": n_detections})
        except queue.Full:
            pass
        with self._lock:
            self._inference_frames += 1

    def on_tracking_done(self, source_id: int, found: bool) -> None:
        with self._lock:
            self._track_frames += 1
            if not found:
                self._track_disconnects += 1

    def on_bounce(self, source_id: int) -> None:
        with self._lock:
            self._bounces += 1

    def on_frame_complete(self) -> None:
        pass

    # ------------------------------------------------------------------
    # Read-side (called from main thread or timer callback)
    # ------------------------------------------------------------------

    def get_capture_fps(self, source_id: int) -> float:
        with self._lock:
            if source_id not in self._capture_frames:
                return 0.0
            elapsed = time.time() - self._capture_start[source_id]
            return self._capture_frames[source_id] / elapsed if elapsed > 0 else 0.0

    def get_tracking_fps(self) -> float:
        with self._lock:
            elapsed = time.time() - self._start_time
            return self._inference_frames / elapsed if elapsed > 0 else 0.0

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            elapsed = time.time() - self._start_time
            return {
                "inference_frames":  self._inference_frames,
                "total_detections":  self._total_detections,
                "track_disconnects": self._track_disconnects,
                "bounces":           self._bounces,
                "tracking_fps":      self._inference_frames / elapsed if elapsed > 0 else 0.0,
                "capture_fps": {
                    sid: self._capture_frames[sid] / (time.time() - self._capture_start[sid])
                    for sid in self._capture_frames
                },
            }

    def flush(self) -> None:
        """Send sentinel to worker and wait for drain."""
        self._queue.put(None)
        self._worker.join(timeout=5.0)

    # ------------------------------------------------------------------
    # Worker
    # ------------------------------------------------------------------

    def _drain(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                break
            with self._lock:
                self._total_detections += item["n"]
            self._queue.task_done()


# ---------------------------------------------------------------------------
# FileBenchmarkMetrics — replaces 7 module-level globals in benchmark_system.py
# ---------------------------------------------------------------------------

class FileBenchmarkMetrics:
    """
    Synchronous metrics for the offline file-based benchmark pipeline.

    Called from the GStreamer probe synchronously (no worker thread needed —
    the probe is not time-critical in benchmark mode since input is a file).
    """

    def __init__(self) -> None:
        self._start_time: float | None = None
        self._frame_count      = 0
        self._total_detections = 0
        self._sum_confidence   = 0.0
        self._bounces          = 0
        self._track_disconnects = 0
        self._tracking_frames  = 0

    def on_frame_start(self, source_id: int, frame_num: int) -> None:
        if self._start_time is None:
            self._start_time = time.time()
        self._frame_count += 1

    def on_inference_done(self, source_id: int, n_detections: int) -> None:
        self._total_detections += n_detections

    def on_tracking_done(self, source_id: int, found: bool) -> None:
        if found:
            self._tracking_frames += 1
        else:
            self._track_disconnects += 1

    def on_bounce(self, source_id: int) -> None:
        self._bounces += 1

    def on_frame_complete(self) -> None:
        pass

    def flush(self) -> None:
        pass

    def summary(self) -> str:
        """Return the pipe-delimited summary string expected by benchmark_master.py."""
        elapsed = (time.time() - self._start_time) if self._start_time else 1.0
        fps = self._frame_count / elapsed if elapsed > 0 else 0.0
        avg_conf = self._sum_confidence / self._total_detections if self._total_detections else 0.0
        det_rate = (self._total_detections / self._frame_count * 100) if self._frame_count else 0.0
        avg_life = (self._tracking_frames / self._frame_count) if self._frame_count else 0.0
        return (
            f"BENCHMARK_RESULTS"
            f"|FPS:{fps:.2f}"
            f"|Frames:{self._frame_count}"
            f"|Duration:{elapsed:.2f}"
            f"|AvgConf:{avg_conf:.4f}"
            f"|DetRate%:{det_rate:.2f}"
            f"|Bounces:{self._bounces}"
            f"|TrackDrops:{self._track_disconnects}"
            f"|AvgLife:{avg_life:.1f}"
        )
