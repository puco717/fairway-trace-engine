"""Round session: golfers, recordings, clips, and face-embedding persistence.

One RoundSession holds everything for a single round. Recordings may start and
stop freely; faces labeled at setup persist across recordings. Current-golfer
state is intentionally NOT persisted across a recording restart — callers must
clear it via begin_recording().
"""
from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np

UNASSIGNED = "unassigned"


@dataclass
class Golfer:
    id: str
    player_num: int
    name: str
    handicap: Optional[float] = None
    embedding_count: int = 0

    def display_name(self) -> str:
        return (self.name or ("PLAYER %d" % self.player_num)).upper()


@dataclass
class ClipRef:
    path: str
    kind: str = "shot"  # shot | setup | other
    credited_golfer_id: Optional[str] = None
    note: str = ""


@dataclass
class Recording:
    id: str
    started_at: str
    ended_at: Optional[str] = None
    video_path: Optional[str] = None
    clips: List[ClipRef] = field(default_factory=list)


class RoundSession:
    """In-memory + on-disk round container."""

    def __init__(self, session_dir: str, session_id: Optional[str] = None,
                 created_at: Optional[str] = None):
        self.session_dir = os.path.abspath(session_dir)
        self.session_id = session_id or ("round-" + time.strftime("%Y%m%d-%H%M%S")
                                         + "-" + uuid.uuid4().hex[:6])
        self.created_at = created_at or time.strftime("%Y-%m-%d %H:%M:%S %Z")
        self.golfers: Dict[str, Golfer] = {}
        self.recordings: List[Recording] = []
        self._embeddings: Dict[str, np.ndarray] = {}  # golfer_id -> (128,) float32
        self.current_golfer_id: Optional[str] = None  # volatile; cleared on begin_recording
        self.shots: List[dict] = []  # credited shots log

    # ----- paths -----
    @property
    def meta_path(self):
        return os.path.join(self.session_dir, "session.json")

    @property
    def emb_path(self):
        return os.path.join(self.session_dir, "embeddings.npy")

    # ----- golfers -----
    def add_golfer(self, player_num: int, name: str,
                   embedding: Optional[np.ndarray] = None,
                   handicap: Optional[float] = None,
                   golfer_id: Optional[str] = None) -> Golfer:
        gid = golfer_id or ("g%d-%s" % (int(player_num), uuid.uuid4().hex[:6]))
        g = Golfer(id=gid, player_num=int(player_num), name=str(name).strip(),
                   handicap=None if handicap is None else float(handicap),
                   embedding_count=0)
        if embedding is not None:
            self.set_embedding(gid, embedding)
            g.embedding_count = 1
        self.golfers[gid] = g
        return g

    def set_embedding(self, golfer_id: str, embedding: np.ndarray, count: int = 1):
        e = np.asarray(embedding, dtype=np.float32).reshape(-1).copy()
        self._embeddings[golfer_id] = e
        if golfer_id in self.golfers:
            self.golfers[golfer_id].embedding_count = int(count)

    def gallery(self) -> List[Tuple[str, np.ndarray]]:
        return [(gid, emb) for gid, emb in self._embeddings.items()
                if emb is not None and gid in self.golfers]

    def golfer(self, golfer_id: Optional[str]) -> Optional[Golfer]:
        if not golfer_id:
            return None
        return self.golfers.get(golfer_id)

    def golfer_by_num(self, player_num: int) -> Optional[Golfer]:
        for g in self.golfers.values():
            if g.player_num == int(player_num):
                return g
        return None

    # ----- recordings -----
    def begin_recording(self, video_path: Optional[str] = None) -> Recording:
        """Start a new recording and CLEAR current golfer (restart rule)."""
        self.current_golfer_id = None
        rec = Recording(id="rec-" + uuid.uuid4().hex[:8],
                        started_at=time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                        video_path=video_path)
        self.recordings.append(rec)
        return rec

    def end_recording(self, video_path: Optional[str] = None) -> Optional[Recording]:
        if not self.recordings:
            return None
        rec = self.recordings[-1]
        rec.ended_at = time.strftime("%Y-%m-%d %H:%M:%S %Z")
        if video_path:
            rec.video_path = video_path
        self.current_golfer_id = None
        return rec

    def note_face(self, golfer_id: Optional[str], frame_idx: int = -1):
        """Update the live 'who is at the camera' pointer (not a turn order)."""
        if golfer_id and golfer_id in self.golfers:
            self.current_golfer_id = golfer_id

    def credit_shot(self, golfer_id: Optional[str], frame_idx: int = -1,
                    meta: Optional[dict] = None) -> str:
        """Credit a shot to a golfer or 'unassigned'. Same golfer may hit twice."""
        cid = golfer_id if (golfer_id and golfer_id in self.golfers) else UNASSIGNED
        entry = dict(golfer_id=cid, frame=int(frame_idx),
                     at=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
        if meta:
            entry.update(meta)
        self.shots.append(entry)
        if self.recordings:
            self.recordings[-1].clips.append(
                ClipRef(path=meta.get("path", "") if meta else "",
                        kind="shot", credited_golfer_id=cid))
        return cid

    # ----- persistence -----
    def save(self):
        os.makedirs(self.session_dir, exist_ok=True)
        meta = dict(
            session_id=self.session_id,
            created_at=self.created_at,
            golfers=[asdict(g) for g in sorted(self.golfers.values(),
                                               key=lambda x: x.player_num)],
            recordings=[dict(id=r.id, started_at=r.started_at, ended_at=r.ended_at,
                             video_path=r.video_path,
                             clips=[asdict(c) for c in r.clips])
                        for r in self.recordings],
            shots=self.shots,
            # current_golfer intentionally omitted — not persisted across restart
            note="current_golfer is volatile; begin_recording() clears it",
        )
        with open(self.meta_path, "w") as fh:
            json.dump(meta, fh, indent=2)
        # embeddings: dict saved as npz-like side file keyed by golfer id order
        ids = sorted(self._embeddings.keys())
        payload = {gid: self._embeddings[gid] for gid in ids}
        if payload:
            np.savez(self.emb_path + ".npz", **{gid.replace("-", "_"): v for gid, v in payload.items()})
            # also a plain mapping file so ids with hyphens round-trip cleanly
            with open(os.path.join(self.session_dir, "embedding_ids.json"), "w") as fh:
                json.dump(ids, fh)
            stacked = np.stack([payload[gid] for gid in ids], axis=0)
            np.save(self.emb_path, stacked)
        elif os.path.isfile(self.emb_path):
            os.remove(self.emb_path)

    @classmethod
    def load(cls, session_dir: str) -> "RoundSession":
        session_dir = os.path.abspath(session_dir)
        meta_path = os.path.join(session_dir, "session.json")
        with open(meta_path) as fh:
            meta = json.load(fh)
        rs = cls(session_dir, session_id=meta.get("session_id"),
                 created_at=meta.get("created_at"))
        for g in meta.get("golfers", []):
            rs.golfers[g["id"]] = Golfer(
                id=g["id"], player_num=int(g["player_num"]), name=g["name"],
                handicap=g.get("handicap"), embedding_count=int(g.get("embedding_count") or 0))
        for r in meta.get("recordings", []):
            clips = [ClipRef(**c) for c in r.get("clips", [])]
            rs.recordings.append(Recording(
                id=r["id"], started_at=r["started_at"], ended_at=r.get("ended_at"),
                video_path=r.get("video_path"), clips=clips))
        rs.shots = list(meta.get("shots", []))
        emb_path = os.path.join(session_dir, "embeddings.npy")
        ids_path = os.path.join(session_dir, "embedding_ids.json")
        if os.path.isfile(emb_path) and os.path.isfile(ids_path):
            with open(ids_path) as fh:
                ids = json.load(fh)
            stacked = np.load(emb_path)
            for i, gid in enumerate(ids):
                if i < len(stacked):
                    rs._embeddings[gid] = np.asarray(stacked[i], dtype=np.float32)
        rs.current_golfer_id = None  # restart rule
        return rs


def new_session(parent_dir: str, name: Optional[str] = None) -> RoundSession:
    sid = name or ("round-" + time.strftime("%Y%m%d-%H%M%S"))
    path = os.path.join(parent_dir, sid)
    os.makedirs(path, exist_ok=True)
    rs = RoundSession(path, session_id=sid)
    rs.save()
    return rs
