from bounce_detector import BounceEvent
from serve_validator import validate_serve

# Simulated legal serve
bounce = BounceEvent(
    timestamp=2.1,
    court_x=15.0,
    court_y=10.0,  # FAR RIGHT service box
    confidence=0.96
)

call = validate_serve(
    bounce_event=bounce,
    server_side="NEAR",
    server_position_x=10.0,
    server_position_y=45.0
)

print(call)