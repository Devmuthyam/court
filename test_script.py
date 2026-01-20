from bounce_detector import BounceEvent
from line_call import evaluate_bounce

# Simulated bounce near sideline
bounce = BounceEvent(
    timestamp=1.23,
    court_x=19.98,  # near right sideline
    court_y=10.0,
    confidence=0.95
)

call = evaluate_bounce(bounce)
print(call)