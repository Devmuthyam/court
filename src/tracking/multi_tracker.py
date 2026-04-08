"""
MultiTracker: per-camera tracker registry.

Replaces the module-level `trackers = {0: BallTracker(), 1: BallTracker()}`
global dict. Now explicitly owned and passed via PipelineContext, making
unit testing possible.
"""
from __future__ import annotations

from src.core.tracker import BallTracker


class MultiTracker:
    """Manages one BallTracker per camera stream."""

    def __init__(self, num_cameras: int = 2) -> None:
        self._trackers: dict[int, BallTracker] = {
            i: BallTracker() for i in range(num_cameras)
        }

    def get(self, cam_id: int) -> BallTracker:
        """Return the tracker for cam_id. Creates one if not present."""
        if cam_id not in self._trackers:
            self._trackers[cam_id] = BallTracker()
        return self._trackers[cam_id]

    def update(self, cam_id: int, x: float, y: float) -> BallTracker:
        """Feed detection (x, y) into the correct tracker and return it."""
        t = self.get(cam_id)
        t.update(x, y)
        return t

    def miss(self, cam_id: int) -> None:
        """Record a missed frame for cam_id."""
        self.get(cam_id).miss()

    def predict_all(self) -> dict[int, tuple[float, float]]:
        """Return Kalman predictions for all active trackers."""
        return {cid: t.predict() for cid, t in self._trackers.items()}

    def items(self):
        return self._trackers.items()
