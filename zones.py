# court/zones.py

from shapely.geometry import Polygon, Point
from .geometry import COURT_WIDTH_FT, COURT_LENGTH_FT, NET_Y, KITCHEN_DEPTH

# --- Core Zones ---

IN_BOUNDS = Polygon([
    (0, 0),
    (COURT_WIDTH_FT, 0),
    (COURT_WIDTH_FT, COURT_LENGTH_FT),
    (0, COURT_LENGTH_FT),
])

OUT_OF_BOUNDS = None  # implicit: anything outside IN_BOUNDS

# --- Kitchen (Non-Volley Zone) ---

KITCHEN_NEAR = Polygon([
    (0, NET_Y + KITCHEN_DEPTH),
    (COURT_WIDTH_FT, NET_Y + KITCHEN_DEPTH),
    (COURT_WIDTH_FT, NET_Y),
    (0, NET_Y),
])

KITCHEN_FAR = Polygon([
    (0, NET_Y),
    (COURT_WIDTH_FT, NET_Y),
    (COURT_WIDTH_FT, NET_Y - KITCHEN_DEPTH),
    (0, NET_Y - KITCHEN_DEPTH),
])

# --- Service Boxes ---

SERVICE_BOX_NEAR_LEFT = Polygon([
    (0, COURT_LENGTH_FT),
    (COURT_WIDTH_FT / 2, COURT_LENGTH_FT),
    (COURT_WIDTH_FT / 2, NET_Y + KITCHEN_DEPTH),
    (0, NET_Y + KITCHEN_DEPTH),
])

SERVICE_BOX_NEAR_RIGHT = Polygon([
    (COURT_WIDTH_FT / 2, COURT_LENGTH_FT),
    (COURT_WIDTH_FT, COURT_LENGTH_FT),
    (COURT_WIDTH_FT, NET_Y + KITCHEN_DEPTH),
    (COURT_WIDTH_FT / 2, NET_Y + KITCHEN_DEPTH),
])

SERVICE_BOX_FAR_LEFT = Polygon([
    (0, NET_Y - KITCHEN_DEPTH),
    (COURT_WIDTH_FT / 2, NET_Y - KITCHEN_DEPTH),
    (COURT_WIDTH_FT / 2, 0),
    (0, 0),
])

SERVICE_BOX_FAR_RIGHT = Polygon([
    (COURT_WIDTH_FT / 2, NET_Y - KITCHEN_DEPTH),
    (COURT_WIDTH_FT, NET_Y - KITCHEN_DEPTH),
    (COURT_WIDTH_FT, 0),
    (COURT_WIDTH_FT / 2, 0),
])

def is_in_bounds(x, y):
    return IN_BOUNDS.contains(Point(x, y))

def is_in_kitchen(x, y):
    p = Point(x, y)
    return KITCHEN_NEAR.contains(p) or KITCHEN_FAR.contains(p)

def which_service_box(x, y):
    p = Point(x, y)
    if SERVICE_BOX_NEAR_LEFT.contains(p):
        return "NEAR_LEFT"
    if SERVICE_BOX_NEAR_RIGHT.contains(p):
        return "NEAR_RIGHT"
    if SERVICE_BOX_FAR_LEFT.contains(p):
        return "FAR_LEFT"
    if SERVICE_BOX_FAR_RIGHT.contains(p):
        return "FAR_RIGHT"
    return None

from shapely.geometry import LineString
from .geometry import BALL_RADIUS_FT

SIDELINES = [
    LineString([(0, 0), (0, COURT_LENGTH_FT)]),
    LineString([(COURT_WIDTH_FT, 0), (COURT_WIDTH_FT, COURT_LENGTH_FT)]),
]

BASELINES = [
    LineString([(0, 0), (COURT_WIDTH_FT, 0)]),
    LineString([(0, COURT_LENGTH_FT), (COURT_WIDTH_FT, COURT_LENGTH_FT)]),
]

def is_on_or_in(x, y, tolerance=BALL_RADIUS_FT):
    """Returns True if bounce is in or touching a line."""
    p = Point(x, y)
    if IN_BOUNDS.contains(p):
        return True
    for line in SIDELINES + BASELINES:
        if p.distance(line) <= tolerance:
            return True
    return False