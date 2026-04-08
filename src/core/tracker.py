"""
Canonical BallTracker — single source of truth.

Previously copy-pasted into:
  - final_system_dual.py
  - final_system.py
  - benchmark_system.py
  - native_debug.py

All four are now consumers of this module. No logic was changed.

Performance note: Kalman filter matrices are allocated once at __init__.
No per-frame heap allocation beyond the numpy array in kf.correct().
"""
from __future__ import annotations

import cv2
import numpy as np


# Constants controlling tracking behavior.
# Declared here so tuning changes propagate to all consumers.
MISS_THRESHOLD = 10       # frames without detection before tracker resets
Y_HISTORY_LEN  = 5        # sliding window for bounce detection
BOUNCE_MIN_PX  = 2.0      # minimum drop/rise distance to qualify as a bounce


class BallTracker:
    """
    Kalman-filter tracker for a single pickleball.

    State vector: [x, y, vx, vy]
    Measurement:  [x, y]

    Bounce detection uses a 5-frame sliding window of y-coordinates.
    A local maximum in y (screen-down) with significant drop/rise on both
    sides indicates the ball's contact with the ground.
    """

    def __init__(self) -> None:
        # 4-state, 2-measurement Kalman filter
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix  = np.array([[1, 0, 0, 0],
                                               [0, 1, 0, 0]], np.float32)
        self.kf.transitionMatrix   = np.array([[1, 0, 1, 0],
                                               [0, 1, 0, 1],
                                               [0, 0, 1, 0],
                                               [0, 0, 0, 1]], np.float32)
        # Smooth motion (process noise) vs. trust detections (measurement noise)
        self.kf.processNoiseCov    = np.eye(4, dtype=np.float32) * 0.1
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.01

        self.last_seen: int  = 0
        self.found: bool     = False

        # --- Bounce detection ---
        self.y_history: list[float] = []
        self.is_bouncing: bool      = False

        # --- UI state (consumed by visualizers) ---
        self.last_status: str        = ""
        self.last_status_frames: int = 0
        self.last_bounce_pos: tuple[float, float] | None = None

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def predict(self) -> tuple[float, float]:
        """Return Kalman-smoothed (x, y) estimate."""
        pred = self.kf.predict()
        return float(pred[0]), float(pred[1])

    def update(self, x: float, y: float) -> None:
        """Feed a confirmed detection into the filter and run bounce logic."""
        self.kf.correct(np.array([[np.float32(x)], [np.float32(y)]]))
        self.found    = True
        self.last_seen = 0
        self.is_bouncing = False

        self.y_history.append(y)
        if len(self.y_history) > Y_HISTORY_LEN:
            self.y_history.pop(0)

        self._check_bounce()

    def miss(self) -> None:
        """Called when no detection is found for this tracker's camera on a frame."""
        self.last_seen += 1
        if self.last_seen > MISS_THRESHOLD:
            self.found = False
            self.y_history.clear()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _check_bounce(self) -> None:
        """
        Detect a local maximum in the y-history window.

        Smoothing over 5 frames handles motion-blur drift far better than
        strict dy calculations. A local max in screen-y means the ball has
        reached its lowest point (contact with the floor).
        """
        if len(self.y_history) < Y_HISTORY_LEN:
            return

        y0, y1, y2, y3, y4 = self.y_history

        # y2 must be strictly greater than all neighbours
        if y2 > y0 and y2 > y1 and y2 > y3 and y2 > y4:
            drop_dist = y2 - min(y0, y1)
            rise_dist = y2 - max(y3, y4)
            if drop_dist > BOUNCE_MIN_PX and rise_dist > BOUNCE_MIN_PX:
                self.is_bouncing = True
