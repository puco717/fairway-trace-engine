"""Impact detection + motion-gated ball tracker with DETECTED / PREDICTED / LANDED states."""
import cv2
import numpy as np

DETECTED, PREDICTED, LANDED, EXITED = "DETECTED", "PREDICTED", "LANDED", "EXITED"


def tee_candidates(gray, cfg):
    """Bright small compact blobs in the lower part of the pre-swing frame."""
    H, W = gray.shape
    y0, y1 = int(cfg.tee_search_rows[0] * H), int(cfg.tee_search_rows[1] * H)
    m = (gray[y0:y1] >= 235).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    return [(float(cen[k][0]), float(cen[k][1] + y0)) for k in range(1, n)
            if 4 <= st[k, 4] <= 150 and max(st[k, 2], st[k, 3]) <= 2.2 * min(st[k, 2], st[k, 3]) + 1]


def find_tee_and_impact(frames, cfg, ref_frame=10):
    """The teed ball is the bright blob that vanishes and never comes back; impact is the
    first frame of that permanent vanish."""
    best = None
    for (x, y) in tee_candidates(frames[ref_frame], cfg):
        xi, yi = int(x), int(y)
        mx = frames[:, yi - 5:yi + 6, xi - 5:xi + 6].reshape(len(frames), -1).max(1).astype(float)
        base = np.median(mx[ref_frame:ref_frame + 60])
        gone = mx < base - 4
        # suffix of frames where the bright core is (almost) permanently gone
        for t in range(ref_frame + 30, len(frames) - 10):
            if gone[t] and gone[t:].mean() > 0.95:
                if best is None or t < best[0]:
                    best = (t, (x, y))
                break
    if best is None:
        raise RuntimeError("tee ball / impact not found")
    return best[1], best[0]


class TrackPoint:
    def __init__(self, frame, x, y, state, conf, area=0, contrast=0.0):
        self.frame, self.x, self.y, self.state, self.conf = frame, x, y, state, conf
        self.area, self.contrast = area, contrast


class BallTracker:
    def __init__(self, detector, cfg, H, W):
        self.det, self.cfg, self.H, self.W = detector, cfg, H, W
        self.debug = {}

    def _predict(self, pts, t):
        """Few points: constant x-velocity, decaying y-velocity (perspective + gravity make
        the rising ball decelerate in the image). Many points: quadratic fit in time."""
        P = [p for p in pts if p.state == DETECTED]
        if len(P) == 1:
            vx, vy, t0, x0, y0 = P[-1].x - self.tee[0], P[-1].y - self.tee[1], P[-1].frame, P[-1].x, P[-1].y
        elif len(P) < 6 or P[-1].frame - P[-6].frame > 9:
            dt = P[-1].frame - P[-2].frame
            vx, vy = (P[-1].x - P[-2].x) / dt, (P[-1].y - P[-2].y) / dt
            t0, x0, y0 = P[-1].frame, P[-1].x, P[-1].y
        else:
            P = P[-6:]
            ts = np.array([p.frame for p in P], float)
            xs = np.array([p.x for p in P]); ys = np.array([p.y for p in P])
            px = np.polyfit(ts, xs, 1); py = np.polyfit(ts, ys, 2)
            return float(np.polyval(px, t)), float(np.polyval(py, t))
        n = t - t0
        decay = 0.8
        s = sum(decay ** k for k in range(1, n + 1))
        return x0 + vx * s, y0 + vy * s

    def track(self, impact, tee_xy, last_frame):
        c = self.cfg
        self.tee = tee_xy
        pts, misses, conf = [], 0, 1.0
        for t in range(impact + 1, last_frame + 1):
            big = self.det.big_mask(t)
            det = [p for p in pts if p.state == DETECTED]
            if not det:
                win = (tee_xy[0] - 120, tee_xy[1] - c.first_window, tee_xy[0] + 120, tee_xy[1] - 20)
                pred = None
            else:
                pred = self._predict(pts, t)
                if pred[1] < -5:
                    pts.append(TrackPoint(t, pred[0], pred[1], EXITED, 0.0))
                    self.debug[t] = dict(window=None, pred=pred, cands=[])
                    break
                g = c.gate_base + c.gate_per_miss * misses
                prev = (det[-2].x, det[-2].y) if len(det) >= 2 else self.tee
                g += 0.5 * np.hypot(det[-1].x - prev[0], det[-1].y - prev[1])
                gx = 0.7 * c.gate_base + c.gate_per_miss * misses
                # ascending phase: the ball must be above the last lock
                win = (pred[0] - gx, pred[1] - g, pred[0] + gx, min(pred[1] + g, det[-1].y - 2))
            cands = self.det.candidates(t, win, big)
            if det:
                last = det[-1]
                ok = []
                for cd in cands:
                    # reject sudden collapse in size and contrast vs. last lock (chin false lock)
                    if last.area > 12 and cd.area < c.size_drop_ratio * last.area and \
                            abs(cd.contrast) < c.contrast_drop_ratio * abs(last.contrast):
                        continue
                    ok.append(cd)
                cands = ok
            if pred is None:
                # first flight point: compact, strongly brighter than grass
                cands = [cd for cd in cands if cd.area >= 8 and cd.contrast > 30]
                best = min(cands, key=lambda cd: -abs(cd.contrast)) if cands else None
            else:
                best = min(cands, key=lambda cd: np.hypot(cd.x - pred[0], cd.y - pred[1])
                           - 0.1 * abs(cd.contrast)) if cands else None
            self.debug[t] = dict(window=win, pred=pred, cands=cands)
            if best is not None:
                misses, conf = 0, 1.0
                pts.append(TrackPoint(t, best.x, best.y, DETECTED, 1.0, best.area, best.contrast))
            else:
                misses += 1
                conf *= c.conf_decay
                if pred is not None:
                    pts.append(TrackPoint(t, pred[0], pred[1], PREDICTED, conf))
                if misses > c.max_misses and det:
                    break
        return pts
