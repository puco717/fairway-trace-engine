"""YuNet face detection + SFace recognition for the round-session layer.

Uses OpenCV's FaceDetectorYN / FaceRecognizerSF with the documented LFW cosine
threshold of 0.363 (NOT tuned on our data). Fail-soft: if ONNX models are
missing, every call returns empty / unknown so the ball-tracking pipeline never
crashes. Detection can run at a reduced rate and resolution.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

# Documented SFace LFW cosine threshold (opencv DNN face tutorial / zoo sface.py).
# Higher score = more similar. Do not tune this against Fairway Trace footage.
COSINE_THRESHOLD = 0.363

DEFAULT_MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "models",
)
YUNET_NAME = "face_detection_yunet_2023mar.onnx"
SFACE_NAME = "face_recognition_sface_2021dec.onnx"


@dataclass
class FaceHit:
    bbox: Tuple[float, float, float, float]  # x, y, w, h in frame coords
    score: float
    landmarks: Optional[np.ndarray]  # 5x2 or flat 10
    embedding: Optional[np.ndarray]  # 128-d L2-ish SFace feature
    frame_xyxy: Tuple[int, int, int, int]


class FaceID:
    """Optional face layer. Constructing never raises; check .available."""

    def __init__(self, model_dir: Optional[str] = None, score_thresh: float = 0.7,
                 nms_thresh: float = 0.3, cosine_threshold: float = COSINE_THRESHOLD):
        self.model_dir = model_dir or DEFAULT_MODEL_DIR
        self.cosine_threshold = float(cosine_threshold)
        self.available = False
        self._det = None
        self._rec = None
        self._err = None
        self._input_size = (320, 320)
        yunet = os.path.join(self.model_dir, YUNET_NAME)
        sface = os.path.join(self.model_dir, SFACE_NAME)
        if not (os.path.isfile(yunet) and os.path.isfile(sface)):
            self._err = "face models missing under %s" % self.model_dir
            return
        try:
            self._det = cv2.FaceDetectorYN.create(yunet, "", self._input_size,
                                                  score_thresh, nms_thresh, 5000)
            self._rec = cv2.FaceRecognizerSF.create(sface, "")
            self.available = True
        except Exception as e:
            self._err = "face model load failed: %s" % e
            self._det = None
            self._rec = None

    @property
    def error(self):
        return self._err

    def detect(self, frame_bgr: np.ndarray, embed: bool = True,
               max_side: Optional[int] = 640) -> List[FaceHit]:
        """Detect faces; optionally compute SFace embeddings.

        max_side: if set, shrink the longer side to this before detection
        (bbox/landmarks are mapped back to the original frame). Fail-soft.
        """
        if not self.available or frame_bgr is None or frame_bgr.size == 0:
            return []
        H, W = frame_bgr.shape[:2]
        scale = 1.0
        work = frame_bgr
        if max_side and max(H, W) > max_side:
            scale = max_side / float(max(H, W))
            work = cv2.resize(frame_bgr, (int(round(W * scale)), int(round(H * scale))))
        wh, ww = work.shape[:2]
        try:
            self._det.setInputSize((ww, wh))
            _, faces = self._det.detect(work)
        except Exception:
            return []
        if faces is None or len(faces) == 0:
            return []
        out: List[FaceHit] = []
        inv = 1.0 / scale
        for row in faces:
            x, y, w, h = [float(v) * inv for v in row[:4]]
            score = float(row[-1])
            lm = (np.array(row[4:14], dtype=np.float32).reshape(5, 2) * inv
                  if row.shape[0] >= 15 else None)
            emb = None
            if embed:
                try:
                    # alignCrop wants the detector row in the image it was run on
                    aligned = self._rec.alignCrop(work, row)
                    feat = self._rec.feature(aligned)
                    emb = np.asarray(feat, dtype=np.float32).reshape(-1).copy()
                except Exception:
                    emb = None
            x0, y0 = int(max(0, x)), int(max(0, y))
            x1, y1 = int(min(W, x + w)), int(min(H, y + h))
            out.append(FaceHit(bbox=(x, y, w, h), score=score, landmarks=lm,
                               embedding=emb, frame_xyxy=(x0, y0, x1, y1)))
        return out

    def best_frontal(self, hits: Sequence[FaceHit]) -> Optional[FaceHit]:
        """Pick the highest-score face that has an embedding (setup capture)."""
        cands = [h for h in hits if h.embedding is not None]
        if not cands:
            return None
        return max(cands, key=lambda h: h.score)

    def match(self, embedding: np.ndarray,
              gallery: Sequence[Tuple[str, np.ndarray]]) -> Tuple[Optional[str], float]:
        """Return (golfer_id, score) for the best gallery match at/above threshold,
        else (None, best_score_or_-1)."""
        if embedding is None or not gallery or not self.available:
            return None, -1.0
        e = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
        best_id, best_score = None, -1.0
        for gid, gemb in gallery:
            if gemb is None:
                continue
            g = np.asarray(gemb, dtype=np.float32).reshape(1, -1)
            try:
                score = float(self._rec.match(e, g, cv2.FaceRecognizerSF_FR_COSINE))
            except Exception:
                continue
            if score > best_score:
                best_score = score
                best_id = gid
        if best_id is not None and best_score >= self.cosine_threshold:
            return best_id, best_score
        return None, best_score

    def average_embeddings(self, embeddings: Sequence[np.ndarray]) -> Optional[np.ndarray]:
        arrs = [np.asarray(e, dtype=np.float32).reshape(-1) for e in embeddings if e is not None]
        if not arrs:
            return None
        m = np.mean(np.stack(arrs, 0), axis=0)
        n = float(np.linalg.norm(m))
        if n > 1e-8:
            m = m / n
        return m.astype(np.float32)


class FaceTracker:
    """Runs FaceID every `stride` frames at reduced resolution; remembers last match."""

    def __init__(self, face_id: FaceID, gallery_fn, stride: int = 5, max_side: int = 480):
        self.face_id = face_id
        self.gallery_fn = gallery_fn  # callable -> list[(id, emb)]
        self.stride = max(1, int(stride))
        self.max_side = max_side
        self.last_golfer_id: Optional[str] = None
        self.last_score: float = -1.0
        self.last_frame: int = -1
        self.last_bbox = None

    def reset(self):
        """Clear current identity (call when a recording restarts)."""
        self.last_golfer_id = None
        self.last_score = -1.0
        self.last_frame = -1
        self.last_bbox = None

    def process(self, frame_bgr: np.ndarray, frame_idx: int) -> Optional[str]:
        if not self.face_id.available:
            return self.last_golfer_id
        if frame_idx % self.stride != 0:
            return self.last_golfer_id
        hits = self.face_id.detect(frame_bgr, embed=True, max_side=self.max_side)
        if not hits:
            return self.last_golfer_id
        # prefer largest / highest-score face
        hit = max(hits, key=lambda h: (h.score, h.bbox[2] * h.bbox[3]))
        if hit.embedding is None:
            return self.last_golfer_id
        gid, score = self.face_id.match(hit.embedding, self.gallery_fn())
        if gid is not None:
            self.last_golfer_id = gid
            self.last_score = score
            self.last_frame = frame_idx
            self.last_bbox = hit.frame_xyxy
        return self.last_golfer_id
