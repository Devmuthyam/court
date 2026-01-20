from rule_engine import PickleballRuleEngine
from serve_validator import ServeCall
from line_call import LineCall

engine = PickleballRuleEngine()

# Fake legal serve
serve = ServeCall(
    legal=True,
    fault_reason=None,
    landing_box="FAR_RIGHT",
    confidence=0.9
)

engine.handle_serve(serve)

# Fake in-bounds bounce
line_call = LineCall(
    in_bounds=True,
    on_line=False,
    out=False,
    in_kitchen=False,
    service_box="FAR_RIGHT",
    confidence=0.95
)

result = engine.handle_bounce(line_call)

if result:
    engine.apply_point(result)

print("Score:", engine.score())