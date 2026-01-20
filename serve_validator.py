"""
Serve Detection & Validation Module

Consumes:
- BounceEvent (from bounce_detector)
- Court geometry & zones

Outputs:
- ServeCall (LEGAL / FAULT + reason)
"""

from dataclasses import dataclass
from typing import Optional
from shapely.geometry import Point

from court.zones import (
    is_in_kitchen,
    which_service_box
)
from court.geometry import NET_Y


# -----------------------------
# Data Structure
# -----------------------------

@dataclass
class ServeCall:
    legal: bool
    fault_reason: Optional[str]
    landing_box: Optional[str]
    confidence: float


# -----------------------------
# Core Serve Logic
# -----------------------------

def validate_serve(
    bounce_event,
    server_side: str,     # "NEAR" or "FAR"
    server_position_x: float,
    server_position_y: float
) -> ServeCall:
    """
    Validates a serve based on first bounce.

    server_side:
        "NEAR" → serving from y > NET_Y
        "FAR"  → serving from y < NET_Y
    """

    x, y = bounce_event.court_x, bounce_event.court_y
    landing_box = which_service_box(x, y)

    # -----------------------------
    # Rule 1: Must land in diagonal service box
    # -----------------------------
    if server_side == "NEAR":
        if landing_box not in ("FAR_LEFT", "FAR_RIGHT"):
            return ServeCall(
                legal=False,
                fault_reason="Serve did not land in opposite court",
                landing_box=landing_box,
                confidence=bounce_event.confidence
            )
    else:  # FAR serving
        if landing_box not in ("NEAR_LEFT", "NEAR_RIGHT"):
            return ServeCall(
                legal=False,
                fault_reason="Serve did not land in opposite court",
                landing_box=landing_box,
                confidence=bounce_event.confidence
            )

    # -----------------------------
    # Rule 2: Must land in correct diagonal
    # (Left/right responsibility handled by score logic later)
    # -----------------------------

    # -----------------------------
    # Rule 3: Serve must clear kitchen
    # -----------------------------
    if is_in_kitchen(x, y):
        return ServeCall(
            legal=False,
            fault_reason="Serve landed in kitchen (NVZ)",
            landing_box=landing_box,
            confidence=bounce_event.confidence
        )

    # -----------------------------
    # Rule 4: Server must start behind baseline
    # (Simplified MVP check)
    # -----------------------------
    if server_side == "NEAR" and server_position_y <= 44.0:
        return ServeCall(
            legal=False,
            fault_reason="Server foot fault (near baseline)",
            landing_box=landing_box,
            confidence=bounce_event.confidence
        )

    if server_side == "FAR" and server_position_y >= 0.0:
        return ServeCall(
            legal=False,
            fault_reason="Server foot fault (far baseline)",
            landing_box=landing_box,
            confidence=bounce_event.confidence
        )

    # -----------------------------
    # LEGAL SERVE
    # -----------------------------
    return ServeCall(
        legal=True,
        fault_reason=None,
        landing_box=landing_box,
        confidence=bounce_event.confidence
    )