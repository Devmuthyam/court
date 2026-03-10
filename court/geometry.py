
# Pickleball Dimensions in Feet
COURT_WIDTH_FT = 20.0
COURT_LENGTH_FT = 44.0

# Simple bounds check function (optional helper)
def court_bounds(x, y):
    return (0 <= x <= COURT_WIDTH_FT) and (0 <= y <= COURT_LENGTH_FT)
