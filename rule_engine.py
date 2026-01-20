"""
Pickleball Rule Engine (MVP)

Consumes:
- ServeCall
- LineCall
- BounceEvent

Outputs:
- Point awarded
- Side-out
- Updated score
"""

from dataclasses import dataclass


# -----------------------------
# Game State
# -----------------------------

@dataclass
class GameState:
    server_side: str           # "NEAR" or "FAR"
    server_score: int
    receiver_score: int
    rally_state: str           # PRE_SERVE, SERVE, RALLY
    bounce_count: int
    serving_team: int          # 1 or 2


from typing import Optional

@dataclass
class PointResult:
    point_awarded_to: Optional[str]   # "SERVER", "RECEIVER", None
    side_out: bool
    reason: str


# -----------------------------
# Rule Engine
# -----------------------------

class PickleballRuleEngine:
    def __init__(self):
        self.state = GameState(
            server_side="NEAR",
            server_score=0,
            receiver_score=0,
            rally_state="PRE_SERVE",
            bounce_count=0,
            serving_team=1
        )

    # -------------------------
    # Serve Handling
    # -------------------------

    def handle_serve(self, serve_call):
        if not serve_call.legal:
            return PointResult(
                point_awarded_to="RECEIVER",
                side_out=True,
                reason=f"Illegal serve: {serve_call.fault_reason}"
            )

        self.state.rally_state = "RALLY"
        self.state.bounce_count = 1  # first bounce consumed
        return None

    # -------------------------
    # Bounce Handling
    # -------------------------

    def handle_bounce(self, line_call):
        self.state.bounce_count += 1

        # Ball OUT
        if line_call.out:
            winner = "SERVER" if self.state.rally_state == "RALLY" else "RECEIVER"
            return PointResult(
                point_awarded_to=winner,
                side_out=(winner == "RECEIVER"),
                reason="Ball out of bounds"
            )

        # Double bounce rule
        if self.state.bounce_count > 2:
            return PointResult(
                point_awarded_to="RECEIVER",
                side_out=True,
                reason="Double bounce violation"
            )

        return None

    # -------------------------
    # Point Resolution
    # -------------------------

    def apply_point(self, result: PointResult):
        if result.point_awarded_to == "SERVER":
            self.state.server_score += 1
        elif result.point_awarded_to == "RECEIVER":
            self.state.receiver_score += 1

        if result.side_out:
            self._side_out()

        self.state.rally_state = "PRE_SERVE"
        self.state.bounce_count = 0

    def _side_out(self):
        self.state.serving_team = 2 if self.state.serving_team == 1 else 1
        self.state.server_side = "FAR" if self.state.server_side == "NEAR" else "NEAR"

    # -------------------------
    # Debug Helper
    # -------------------------

    def score(self):
        return f"{self.state.server_score}-{self.state.receiver_score}-{self.state.serving_team}"