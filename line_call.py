"""
Line Call Logic for Pickleball
Determines IN / OUT / LINE based on bounce location
"""

from dataclasses import dataclass
from shapely.geometry import Point

from court.zones import (
    IN_BOUNDS,
    is_in_kitchen,
    which_service_box,
    SIDELINES,
    BASELINES
)
from court.geometry import BALL_RADIUS_FT


# -----------------------------
# Data Structure
# -----------------------------

from typing import Optional

@dataclass
class LineCall:
    in_bounds: bool
    on_line: bool
    out: bool
    in_kitchen: bool
    service_box: Optional[str]
    confidence: float


# -----------------------------
# Core Logic
# -----------------------------

def is_touching_line(point: Point, tolerance: float = BALL_RADIUS_FT) -> bool:
    """
    Ball touching a line counts as IN
    """
    for line in SIDELINES + BASELINES:
        if point.distance(line) <= tolerance:
            return True
    return False


def evaluate_bounce(bounce_event) -> LineCall:
    """
    Main entry point:
    Takes BounceEvent → returns LineCall
    """
    x, y = bounce_event.court_x, bounce_event.court_y
    p = Point(x, y)

    in_bounds = IN_BOUNDS.contains(p)
    on_line = is_touching_line(p)
    in_kitchen_flag = is_in_kitchen(x, y)
    service_box = which_service_box(x, y)

    # Pickleball rule:
    # On the line = IN
    final_in = in_bounds or on_line

    return LineCall(
        in_bounds=final_in,
        on_line=on_line,
        out=not final_in,
        in_kitchen=in_kitchen_flag,
        service_box=service_box,
        confidence=bounce_event.confidence
    )