"""
Bounce Detection Module (Court-Space, Physics-Based)

Detects ball-ground contact using trajectory physics:
- Local minimum in Y
- Vertical velocity sign change
- Temporal consistency

Designed to be:
- Hardware agnostic
- Camera agnostic
- Multi-camera friendly
"""

from collections import deque
from dataclasses import dataclass
import numpy as np
from scipy.signal import savgol_filter


# -----------------------------
# Data Structures
# -----------------------------

@dataclass
class BallObservation:
    timestamp: float      # seconds
    court_x: float        # feet
    court_y: float        # feet
    confidence: float     # 0–1


@dataclass
class BounceEvent:
    timestamp: float
    court_x: float
    court_y: float
    confidence: float


# -----------------------------
# Bounce Detector
# -----------------------------

class BounceDetector:
    def __init__(
        self,
        window_size: int = 7,
        min_time_between_bounces: float = 0.20
    ):
        """
        window_size: number of recent points to analyze (odd number)
        min_time_between_bounces: debounce time in seconds
        """
        self.window_size = window_size
        self.trajectory = deque(maxlen=window_size)
        self.last_bounce_time = None
        self.min_time_between_bounces = min_time_between_bounces

    def add_observation(self, obs: BallObservation):
        self.trajectory.append(obs)

    def _smooth(self, values):
        """
        Smooth noisy Y-values using Savitzky–Golay filter
        """
        if len(values) < self.window_size:
            return None
        return savgol_filter(values, self.window_size, polyorder=2)

    def _vertical_velocity(self, t, y):
        """
        Compute vertical velocity dy/dt
        """
        return np.gradient(y, t)

    def detect_bounce(self):
        """
        Returns BounceEvent if detected, else None
        """
        if len(self.trajectory) < self.window_size:
            return None

        # Extract arrays
        t = np.array([o.timestamp for o in self.trajectory])
        x = np.array([o.court_x for o in self.trajectory])
        y_raw = np.array([o.court_y for o in self.trajectory])

        # Smooth Y
        y = self._smooth(y_raw)
        if y is None:
            return None

        vy = self._vertical_velocity(t, y)

        i = len(y) // 2  # center index

        # --- Bounce conditions ---
        is_local_min = y[i] < y[i - 1] and y[i] < y[i + 1]
        velocity_sign_change = vy[i - 1] < 0 and vy[i + 1] > 0

        if not (is_local_min and velocity_sign_change):
            return None

        # --- Debounce ---
        bounce_time = t[i]
        if (
            self.last_bounce_time is not None
            and bounce_time - self.last_bounce_time < self.min_time_between_bounces
        ):
            return None

        # --- Confidence scoring ---
        depth = abs(y[i - 1] - y[i]) + abs(y[i + 1] - y[i])
        speed_change = abs(vy[i + 1] - vy[i - 1])

        confidence = min(1.0, 0.6 * depth + 0.4 * speed_change)

        self.last_bounce_time = bounce_time

        return BounceEvent(
            timestamp=bounce_time,
            court_x=x[i],
            court_y=y[i],
            confidence=confidence
        )


# -----------------------------
# Simple Test / Demo
# -----------------------------
if __name__ == "__main__":
    import math

    detector = BounceDetector()

    # Simulated parabolic bounce
    t0 = 0.0
    dt = 1 / 120.0

    for frame in range(60):
        t = t0 + frame * dt

        # Fake bounce trajectory
        y = 22 + 2 * math.cos((frame - 30) * 0.15)
        x = 10

        obs = BallObservation(
            timestamp=t,
            court_x=x,
            court_y=y,
            confidence=1.0
        )

        detector.add_observation(obs)
        bounce = detector.detect_bounce()

        if bounce:
            print("BOUNCE DETECTED")
            print(bounce)