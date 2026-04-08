# Backward-compatibility shim.
# Import the canonical implementation from its new location.
# Scripts that still import from court.homography continue to work
# without modification during the migration window.
from src.geometry.homography import HomographyMapper  # noqa: F401
