"""Course hazards (bunkers, water, ...) as image-space polygons with a terrain-mapped ground
footprint, a point-in-hazard test for the ball-terrain intersection, and the bunker
interaction layer (sand splash + lie read)."""
import math
from dataclasses import dataclass, field
import numpy as np
import cv2

from . import ground_overlay as GO
from . import terrain as TR

SAND_BGR = (150, 205, 228)


def point_in_polygon(pt, poly, edge_tol=1e-9):
    """Ray-casting test. Points on an edge (within edge_tol px) count as inside."""
    x, y = float(pt[0]), float(pt[1]); P = np.asarray(poly, float); n = len(P)
    inside = False
    for i in range(n):
        (x1, y1), (x2, y2) = P[i], P[(i + 1) % n]
        # on-edge check
        dx, dy = x2 - x1, y2 - y1; L2 = dx * dx + dy * dy
        t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / L2))
        if math.hypot(x - (x1 + t * dx), y - (y1 + t * dy)) <= edge_tol:
            return True
        if (y1 > y) != (y2 > y):
            xc = x1 + (y - y1) * dx / dy
            if x < xc:
                inside = not inside
    return inside


def signed_distance_px(pt, poly):
    """+ inside, - outside (px), via OpenCV."""
    return float(cv2.pointPolygonTest(np.asarray(poly, np.float32).reshape(-1, 1, 2), (float(pt[0]), float(pt[1])), True))


@dataclass
class Hazard:
    name: str
    kind: str                          # "bunker" | "water" | ...
    poly_px: np.ndarray                # image-space outline (N x 2)
    footprint_m: np.ndarray = None     # terrain-mapped vertices (N x 3), world metres
    source: str = ""
    meta: dict = field(default_factory=dict)

    def contains_px(self, px):
        return point_in_polygon(px, self.poly_px)

    def contains_world(self, P):
        """Ground-footprint test (horizontal x, y) for a 3D point on the terrain."""
        if self.footprint_m is None:
            return None
        return point_in_polygon(np.asarray(P)[:2], self.footprint_m[:, :2])

    def map_to_terrain(self, cam, terrain):
        pts = [TR.ground_point(cam, tuple(p), terrain) for p in self.poly_px]
        if all(p is not None for p in pts):
            self.footprint_m = np.array(pts)
        return self

    def describe(self):
        d = dict(name=self.name, kind=self.kind, source=self.source,
                 poly_px=np.round(self.poly_px, 1).tolist(),
                 bbox_px=[float(self.poly_px[:, 0].min()), float(self.poly_px[:, 1].min()),
                          float(self.poly_px[:, 0].max()), float(self.poly_px[:, 1].max())],
                 area_px=round(float(cv2.contourArea(np.asarray(self.poly_px, np.float32))), 1))
        if self.footprint_m is not None:
            F = self.footprint_m
            d.update(footprint_m=np.round(F, 2).tolist(),
                     footprint_area_m2=round(float(cv2.contourArea(F[:, :2].astype(np.float32))), 1),
                     footprint_range_yd=[round(float(np.hypot(*F[:, :2].T).min() / TR.YD), 1),
                                         round(float(np.hypot(*F[:, :2].T).max() / TR.YD), 1)])
        d.update(self.meta)
        return d


def segment_sand(frame_bgr, roi, seed_px=None):
    """Sand = low-saturation bright pixels (sunlit) OR bluish low-saturation pixels (sand in
    the lip's shadow); grass is yellow-green with higher saturation and the dark lip
    separates sand from the water. Returns the outline of the component containing seed_px
    (or the largest one) in full-image px."""
    x0, y0, x1, y1 = roi
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV).astype(int)[y0:y1, x0:x1]
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = (((S <= 35) & (V >= 190)) | ((H >= 90) & (H <= 135) & (V >= 140) & (S <= 60))).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
    if n < 2:
        return None
    i = 1 + int(np.argmax(st[1:, 4]))
    if seed_px is not None:
        sx, sy = int(seed_px[0]) - x0, int(seed_px[1]) - y0
        if 0 <= sy < lab.shape[0] and 0 <= sx < lab.shape[1] and lab[sy, sx] > 0:
            i = int(lab[sy, sx])
    k = cv2.morphologyEx((lab == i).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cs, _ = cv2.findContours(k, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cs, key=cv2.contourArea)
    return cv2.approxPolyDP(c, 0.8, True)[:, 0].astype(float) + [x0, y0]


def evaluate(hazards, landing_px, landing_world=None, descent_deg=None):
    """First hazard containing the landing (image test; world footprint reported too)."""
    for h in hazards:
        if h.contains_px(landing_px):
            lie = None
            if h.kind == "bunker":
                # steep arrival into soft sand plugs; shallow arrival skids to a clean lie
                lie = "buried lie" if (descent_deg is not None and descent_deg >= 40.0) else "clean lie"
            return dict(hit=True, hazard=h.name, kind=h.kind, lie=lie,
                        inside_margin_px=round(signed_distance_px(landing_px, h.poly_px), 2),
                        footprint_test=h.contains_world(landing_world) if landing_world is not None else None)
    near = max(hazards, key=lambda h: signed_distance_px(landing_px, h.poly_px)) if hazards else None
    return dict(hit=False, hazard=None, kind=None, lie=None,
                nearest=near.name if near else None,
                outside_margin_px=round(-signed_distance_px(landing_px, near.poly_px), 2) if near else None,
                footprint_test=near.contains_world(landing_world) if (near and landing_world is not None) else None)


def descent_angle_deg(ps, terrain):
    """Angle between the final velocity and the local ground plane."""
    v = ps[-1] - ps[-2]
    n = GO.normal(terrain, ps[-1][:2])
    return math.degrees(math.asin(abs(float(v @ n)) / float(np.linalg.norm(v))))


class Splash:
    """Deterministic realistic sand spray. Fine sand-colored grains kicked up and forward
    along the incoming shot direction, with gravity and motion streaks; no dust haze and no
    cartoon outlines. Scaled ~2x vs the original subtle spray (render_scorebug_lie)."""

    # Linear size / speed scale vs the original 140-particle / 0.7 s spray.
    SCALE = 2.0

    # Sand grain palette (BGR) — natural variation around sunlit bunker sand.
    GRAIN_COLORS = (
        (150, 205, 228),  # base SAND_BGR
        (135, 190, 215),
        (165, 215, 235),
        (120, 175, 200),
        (175, 220, 240),
        (145, 195, 210),
        (110, 160, 185),
        (190, 230, 245),
    )

    def __init__(self, land, terrain, incoming_v, duration_s=1.15, n=520, seed=11):
        self.L = np.asarray(land, float)
        self.dur = float(duration_s)
        n = int(n)
        S = self.SCALE
        nrm = GO.normal(terrain, self.L[:2])
        rng = np.random.default_rng(seed)
        a = np.cross(nrm, [0.0, 0.0, 1.0] if abs(nrm[2]) < 0.9 else [1.0, 0.0, 0.0])
        e1 = a / np.linalg.norm(a); e2 = np.cross(nrm, e1)
        vin = np.asarray(incoming_v, float); vin_t = vin - (vin @ nrm) * nrm
        fwd = vin_t / (np.linalg.norm(vin_t) + 1e-9)
        # Three layers: dense forward sheet, upward crown mist, fine lingering mist.
        n_sheet, n_crown, n_mist = int(n * 0.55), int(n * 0.25), n - int(n * 0.55) - int(n * 0.25)

        def sample(nn, spd_lo, spd_hi, up_lo, up_hi, fwd_w, spread, size_lo, size_hi, t0_hi):
            # azimuth around forward axis in the tangent plane
            th = rng.normal(0.0, spread, nn)                    # narrow fan along shot
            side = rng.choice([-1.0, 1.0], nn)
            # mix forward with lateral e1/e2 via angle from fwd in tangent plane
            # build ortho basis: f = fwd (tangent), s = nrm x fwd
            sdir = np.cross(nrm, fwd); sdir = sdir / (np.linalg.norm(sdir) + 1e-9)
            lat = np.sin(th)[:, None] * sdir * side[:, None] + np.cos(th)[:, None] * fwd
            # re-normalize in tangent plane then add up component
            lat = lat - (lat @ nrm)[:, None] * nrm
            lat = lat / (np.linalg.norm(lat, axis=1, keepdims=True) + 1e-9)
            spd = rng.uniform(spd_lo, spd_hi, nn) * S
            up = rng.uniform(up_lo, up_hi, nn) * S
            V = spd[:, None] * lat + fwd_w * fwd + up[:, None] * nrm
            size = rng.uniform(size_lo, size_hi, nn)
            t0 = rng.uniform(0.0, t0_hi, nn)
            col_i = rng.integers(0, len(self.GRAIN_COLORS), nn)
            return V, size, t0, col_i

        # denser sheet thrown up + forward (main visible spray)
        V1, s1, t1, c1 = sample(n_sheet, 2.5, 9.0, 3.5, 9.5, 1.8, 0.55, 0.04, 0.13, 0.04)
        # crown / lofted grains
        V2, s2, t2, c2 = sample(n_crown, 1.5, 6.0, 5.0, 12.0, 0.9, 0.85, 0.03, 0.10, 0.06)
        # fine mist that hangs a bit longer
        V3, s3, t3, c3 = sample(n_mist, 1.0, 4.5, 2.0, 6.5, 1.2, 1.10, 0.02, 0.07, 0.10)
        self.v = np.vstack([V1, V2, V3])
        self.size_m = np.concatenate([s1, s2, s3])
        self.t0 = np.concatenate([t1, t2, t3])
        self.color_i = np.concatenate([c1, c2, c3]).astype(int)
        self.nrm = nrm
        self.seed = seed

    def positions(self, t):
        tt = np.clip(t - self.t0, 0, None)[:, None]
        P = self.L + self.v * tt + 0.5 * np.array([0, 0, -9.81]) * tt ** 2
        h = (P - self.L) @ self.nrm
        alive = (t >= self.t0) & ((h > -0.02) | (tt[:, 0] < 0.05)) & (t <= self.dur)
        return P, alive

    def draw(self, img, cam, t):
        if t < 0 or t > self.dur:
            return 0
        base = GO.project(cam, self.L[None])[0]
        if not np.isfinite(base).all():
            return 0
        over = img.copy()
        drawn = 0
        P, alive = self.positions(t)
        if alive.any():
            uv, _z = cam.project(P)
            dep = np.linalg.norm(P - cam.C, axis=1)
            tt = np.clip(t - self.t0, 0, None)
            # look-ahead for motion streaks
            Vnow = self.v + np.array([0.0, 0.0, -9.81]) * tt[:, None]
            P2 = P + Vnow * 0.028
            uv2, _ = cam.project(P2)
            life = float(np.clip(1.0 - t / self.dur, 0, 1))
            # draw far grains first
            order = np.argsort(-dep)
            H, W = over.shape[:2]
            for i in order:
                if not alive[i]:
                    continue
                u, v = uv[i]
                if not (np.isfinite(u) and np.isfinite(v) and dep[i] > 1):
                    continue
                cu, cv_ = int(round(u)), int(round(v))
                if not (0 <= cu < W and 0 <= cv_ < H):
                    continue
                s = float(self.size_m[i])
                r = max(1, int(round(s * cam.f / dep[i] * 3.4)))
                r = min(r, 4)   # keep grains fine — never cartoon clumps
                col = self.GRAIN_COLORS[int(self.color_i[i])]
                # motion blur streak for faster grains
                du = float(uv2[i, 0] - u); dv = float(uv2[i, 1] - v)
                spd_px = math.hypot(du, dv)
                if spd_px > 1.4 and tt[i] > 0.015 and r <= 3:
                    sx = int(round(cu - du * 2.2)); sy = int(round(cv_ - dv * 2.2))
                    cv2.line(over, (sx, sy), (cu, cv_), col, 1, cv2.LINE_AA)
                if r <= 1:
                    over[cv_, cu] = col
                else:
                    cv2.circle(over, (cu, cv_), r, col, -1, cv2.LINE_AA)
                    # tiny brighter speck on the lit side (no outline)
                    if r >= 2:
                        cv2.circle(over, (cu - 1, cv_ - 1), 1, (210, 235, 245), -1, cv2.LINE_AA)
                drawn += 1

        # composite: hold through mid spray, then fade
        hold = 0.70
        if t > hold:
            a = float(np.clip(1.0 - (t - hold) / (self.dur - hold + 1e-6), 0, 1))
        else:
            a = 1.0
        # slightly softer overall so it reads as sand, not a graphic
        cv2.addWeighted(over, 0.88 * a, img, 1 - 0.88 * a, 0, img)
        return drawn



def draw_lie(img, cam, land, terrain, lie, label=True):
    """Partially sunk ball in a small crater lying on the sloped ground plane."""
    L = np.asarray(land, float); n = GO.normal(terrain, L[:2])
    crater = GO.project(cam, GO.ring_points(L, n, 1.0))
    c = GO.project(cam, L[None])[0]
    if not (np.isfinite(crater).all() and np.isfinite(c).all()):
        return
    cv2.fillPoly(img, [np.round(crater).astype(np.int32)], (110, 160, 185), cv2.LINE_AA)   # disturbed sand
    cv2.polylines(img, [np.round(crater).astype(np.int32)], True, (60, 90, 110), 1, cv2.LINE_AA)
    cx, cy = int(round(c[0])), int(round(c[1]))
    rb = 3
    sunk = 0.6 if lie == "buried lie" else 0.15                       # fraction of ball below sand
    cv2.ellipse(img, (cx, cy), (rb, rb), 0, 180, 360, (255, 255, 255), -1, cv2.LINE_AA)  # upper half
    if sunk < 0.5:
        cv2.ellipse(img, (cx, cy), (rb, rb), 0, 0, 180, (240, 240, 240), -1, cv2.LINE_AA)
    cv2.line(img, (cx - rb - 1, cy), (cx + rb + 1, cy), (60, 90, 110), 1, cv2.LINE_AA)    # sand line
    if label:
        txt = "IN BUNKER - " + lie
        org = (cx - 60, cy - 34)
        cv2.line(img, (cx, cy - rb - 2), (org[0] + 60, org[1] + 6), (255, 255, 255), 1, cv2.LINE_AA)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(img, (org[0] - 3, org[1] - th - 4), (org[0] + tw + 3, org[1] + 4), (0, 0, 0), -1)
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
