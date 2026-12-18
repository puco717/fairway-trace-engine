"""Classical small-moving-blob ball detector.

Frame differencing (min of |I_t - I_t-1| and |I_t - I_t-2|) removes static content such as
the lens-flare streak; a pre-swing median reference removes slowly varying background;
large moving blobs (golfer, club) are masked; size / aspect (streak) gates reject the rest.
"""
import cv2
import numpy as np


class Candidate:
    __slots__ = ("x", "y", "area", "contrast", "polarity")

    def __init__(self, x, y, area, contrast, polarity):
        self.x, self.y, self.area, self.contrast, self.polarity = x, y, area, contrast, polarity

    def __repr__(self):
        return f"Cand({self.x:.0f},{self.y:.0f},a={self.area},c={self.contrast:+.0f})"


class BallDetector:
    def __init__(self, gray_frames, cfg):
        self.F = gray_frames            # uint8 array [N,H,W]
        self.cfg = cfg
        a, b = cfg.ref_frames
        self.ref = np.median(self.F[a:b], axis=0).astype(np.int16)

    def big_mask(self, t):
        F = self.F
        d = cv2.absdiff(F[t], F[t - 1])
        m = (d > self.cfg.diff_thresh).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        big = np.isin(lab, [k for k in range(1, n) if st[k, 4] > self.cfg.big_blob_area])
        k = self.cfg.big_blob_dilate
        return cv2.dilate(big.astype(np.uint8), np.ones((k, k), np.uint8))

    def candidates(self, t, window=None, big=None):
        """window = (x0, y0, x1, y1) motion-gated search region."""
        c = self.cfg
        F = self.F
        cur = F[t].astype(np.int16)
        d = np.minimum(np.abs(cur - F[t - 1]), np.abs(cur - F[t - 2]))
        dref = np.abs(cur - self.ref)
        m = ((d > c.diff_thresh) & (dref > c.ref_thresh)).astype(np.uint8)
        if window is not None:
            x0, y0, x1, y1 = [int(round(v)) for v in window]
            w = np.zeros_like(m)
            w[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = 1
            m &= w
        n, lab, st, cen = cv2.connectedComponentsWithStats(m)
        if big is None:
            big = self.big_mask(t)
        out = []
        for k in range(1, n):
            x, y, ww, hh, area = st[k]
            if not (c.min_area <= area <= c.max_area):
                continue
            if max(ww, hh) > c.max_aspect * min(ww, hh) + 2:
                continue          # streak / flare filament
            cx, cy = cen[k]
            if big[int(cy), int(cx)]:
                continue          # inside golfer / club motion mass
            blob = lab[y:y + hh, x:x + ww] == k
            sd = (cur - F[t - 1])[y:y + hh, x:x + ww][blob]
            contrast = float(sd[np.argmax(np.abs(sd))])
            out.append(Candidate(float(cx), float(cy), int(area), contrast, 1 if contrast > 0 else -1))
        return out
