"""Optional face layer during a recording: recognize, graphic, credit.

Designed to be called from run.py when --faces on. Fail-soft throughout.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from fairway.face_id import FaceID, FaceTracker
from fairway.player_graphic import draw as draw_player
from fairway.round_session import RoundSession, UNASSIGNED
from fairway.shot_credit import ShotCreditor


@dataclass
class FacesRuntime:
    session: RoundSession
    face_id: FaceID
    tracker: FaceTracker
    creditor: ShotCreditor
    enabled: bool = True

    def begin_recording(self, video_path: Optional[str] = None):
        self.session.begin_recording(video_path=video_path)
        self.tracker.reset()
        self.creditor.reset()

    def on_frame(self, frame_bgr: np.ndarray, frame_idx: int) -> Optional[str]:
        if not self.enabled or not self.face_id.available:
            return None
        gid = self.tracker.process(frame_bgr, frame_idx)
        if gid:
            self.session.note_face(gid, frame_idx)
            self.creditor.note_face(gid, frame_idx)
        return gid

    def overlay(self, frame_bgr: np.ndarray, org=(16, 14),
                below_scoreboard: bool = False):
        """Draw player chip if we currently know who is on camera."""
        gid = self.tracker.last_golfer_id
        g = self.session.golfer(gid)
        if g is None:
            return None
        y = org[1] + (90 if below_scoreboard else 0)
        return draw_player(frame_bgr, g.display_name(), handicap=g.handicap,
                           org=(org[0], y), player_num=g.player_num)

    def credit_impact(self, impact_frame: int) -> str:
        cid = self.creditor.credit_at_impact(impact_frame)
        self.session.credit_shot(None if cid == UNASSIGNED else cid,
                                 frame_idx=impact_frame)
        self.session.save()
        return cid

    def end_recording(self, video_path: Optional[str] = None):
        self.session.end_recording(video_path=video_path)
        self.session.save()


def try_load(session_dir: Optional[str], stride: int = 5,
             max_side: int = 480) -> Optional[FacesRuntime]:
    """Load session + models; return None (soft) if anything is missing."""
    if not session_dir:
        return None
    try:
        session = RoundSession.load(session_dir)
    except Exception:
        return None
    fid = FaceID()
    tracker = FaceTracker(fid, gallery_fn=session.gallery, stride=stride, max_side=max_side)
    return FacesRuntime(session=session, face_id=fid, tracker=tracker,
                        creditor=ShotCreditor(), enabled=True)
