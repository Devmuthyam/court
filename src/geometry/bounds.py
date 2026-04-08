"""
Court geometry constants and bounds check.

Moved from court/geometry.py. API identical.
"""

# Standard pickleball court dimensions (feet)
COURT_WIDTH_FT  = 20.0
COURT_LENGTH_FT = 44.0


def court_bounds(x: float, y: float) -> bool:
    """Return True if (x, y) in feet is within the court boundary."""
    return (0.0 <= x <= COURT_WIDTH_FT) and (0.0 <= y <= COURT_LENGTH_FT)
