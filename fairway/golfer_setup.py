"""One-button golfer setup: voice label + face capture into a RoundSession.

Each golfer walks up, says their name ("I'm player one, my name is Jordan"), and
we capture the best frontal face from the surrounding frames, average several
embeddings, and store them on the session. No menus.
"""
from __future__ import annotations

import os
from typing import List, Optional, Sequence

import cv2
import numpy as np

from fairway.face_id import FaceID
from fairway.round_session import RoundSession, Golfer
from fairway.voice_label import label_from_audio, ParsedLabel


def capture_embeddings_from_frames(face_id: FaceID, frames: Sequence[np.ndarray],
                                   max_samples: int = 8,
                                   max_side: int = 640) -> Optional[np.ndarray]:
    """Average up to max_samples best-face embeddings across frames."""
    if not face_id.available:
        return None
    embs = []
    step = max(1, len(frames) // max(1, max_samples * 2))
    for i in range(0, len(frames), step):
        hits = face_id.detect(frames[i], embed=True, max_side=max_side)
        best = face_id.best_frontal(hits)
        if best is not None and best.embedding is not None:
            embs.append(best.embedding)
        if len(embs) >= max_samples:
            break
    return face_id.average_embeddings(embs)


def load_video_frames(path: str, max_frames: int = 120):
    cap = cv2.VideoCapture(path)
    frames = []
    while len(frames) < max_frames:
        ok, im = cap.read()
        if not ok:
            break
        frames.append(im)
    cap.release()
    return frames


def enroll_golfer(session: RoundSession, face_id: FaceID,
                  video_path: str, wav_path: Optional[str] = None,
                  fallback_name: Optional[str] = None,
                  fallback_player_num: Optional[int] = None,
                  fallback_handicap: Optional[float] = None,
                  vosk_model: Optional[str] = None) -> Golfer:
    """Parse voice (if wav given), capture face from video, add to session."""
    parsed: ParsedLabel
    if wav_path:
        parsed = label_from_audio(wav_path, model_dir=vosk_model,
                                  fallback_name=fallback_name,
                                  fallback_player_num=fallback_player_num,
                                  fallback_handicap=fallback_handicap)
    else:
        parsed = ParsedLabel(player_num=fallback_player_num, name=fallback_name,
                             handicap=fallback_handicap, raw_text="")
    if not parsed.name:
        raise ValueError("no name from speech or fallback")
    player_num = parsed.player_num if parsed.player_num is not None else (
        max([g.player_num for g in session.golfers.values()] + [0]) + 1)
    frames = load_video_frames(video_path)
    if not frames:
        raise ValueError("no frames in %s" % video_path)
    emb = capture_embeddings_from_frames(face_id, frames)
    if emb is None:
        raise ValueError("no face embedding captured from %s" % video_path)
    g = session.add_golfer(player_num=player_num, name=parsed.name,
                           embedding=emb, handicap=parsed.handicap)
    session.save()
    return g
