"""Shot crediting: face before the still ball, not turn order.

Rule: whoever most recently showed their face to the camera before the ball
is hit (impact) is credited. The same golfer may be credited on consecutive
shots. Unknown / no face -> 'unassigned'. Recording restart clears state.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from fairway.round_session import UNASSIGNED


@dataclass
class FaceSighting:
    golfer_id: str
    frame: int


@dataclass
class ShotCreditor:
    """Stateful helper used during a single recording."""

    sightings: List[FaceSighting] = field(default_factory=list)
    last_golfer_id: Optional[str] = None
    last_frame: int = -1

    def reset(self):
        """Call when recording stops/starts — forgets current golfer."""
        self.sightings.clear()
        self.last_golfer_id = None
        self.last_frame = -1

    def note_face(self, golfer_id: Optional[str], frame: int):
        if not golfer_id:
            return
        self.last_golfer_id = golfer_id
        self.last_frame = int(frame)
        self.sightings.append(FaceSighting(golfer_id=golfer_id, frame=int(frame)))

    def credit_at_impact(self, impact_frame: int) -> str:
        """Golfer whose face was most recently seen at a frame strictly before impact.

        Ball-sitting-still window is everything before impact (find_tee_and_impact).
        """
        impact_frame = int(impact_frame)
        best = None
        for s in self.sightings:
            if s.frame < impact_frame:
                if best is None or s.frame >= best.frame:
                    best = s
        if best is not None:
            return best.golfer_id
        # fall back to last_golfer only if it was also pre-impact
        if self.last_golfer_id is not None and self.last_frame < impact_frame:
            return self.last_golfer_id
        return UNASSIGNED
