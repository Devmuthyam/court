# court/geometry.py

COURT_WIDTH_FT = 20.0
COURT_LENGTH_FT = 44.0
NET_Y = COURT_LENGTH_FT / 2.0
KITCHEN_DEPTH = 7.0

BALL_RADIUS_FT = 0.12  # ~2.9 cm radius ≈ 0.095 ft (use conservative tolerance)

def court_bounds():
    """Returns court bounding box."""
    return {
        "xmin": 0.0,
        "xmax": COURT_WIDTH_FT,
        "ymin": 0.0,
        "ymax": COURT_LENGTH_FT,
    }