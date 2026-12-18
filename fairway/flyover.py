"""Stylized 3D hole flyover / hole preview (NOT real imagery).

Built from ariad.golf hole geometry draped on the slope terrain.
Perspective camera + painter's-algorithm fill in numpy/OpenCV.

Modes:
  - preview (default for run_flyover.py): pre-shot hole preview — no ball, no landing,
    camera tee → green, hazard yardage callouts only
  - whole_hole: tee → green with full ball trace + landing label (kept for reuse)
  - post_shot: shorter approach to the landing (kept for reuse; not in main clip by default)
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
import numpy as np
import cv2

YD = 0.9144
FONT = cv2.FONT_HERSHEY_SIMPLEX

# Draw priority: higher draws later (on top). Fixes rough covering bunkers.
LAYER = {
    "rough": 0,
    "stripe": 1,
    "fairway": 2,
    "water": 3,
    "sand_lip": 4,
    "bunker": 5,
    "green": 6,
    "trunk": 7,
    "tree": 8,
}

PAL = dict(
    sky_top=(252, 195, 125),
    sky_mid=(250, 220, 185),
    sky_bot=(245, 235, 215),
    rough=(52, 108, 68),
    rough_hi=(62, 125, 78),
    fairway=(88, 175, 120),
    fairway_stripe=(78, 160, 108),
    green=(115, 210, 145),
    green_hi=(135, 225, 165),
    water=(185, 125, 48),
    water_hi=(210, 165, 95),
    sand=(185, 225, 240),
    sand_lip=(210, 235, 245),
    sand_edge=(95, 145, 175),
    tree=(40, 95, 50),
    tree_hi=(55, 120, 68),
    tree_dk=(28, 70, 38),
    track=(0, 215, 255),
    land_mark=(255, 255, 255),
    badge_bg=(40, 85, 38),
    badge_tx=(255, 255, 255),
    label_bg=(255, 255, 255),
    label_tx=(18, 18, 18),
    flag_pole=(40, 40, 40),
    flag=(40, 40, 220),
    legend_bg=(20, 20, 20),
)


def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _lerp(a, b, t):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return a + (b - a) * t


@dataclass
class FlyoverConfig:
    secs: float = 9.5
    hold_secs: float = 2.5
    fps: float = 30.0
    W: int = 1280
    H: int = 720
    hole: int = 11
    par: int = 3
    card_yd: int = 165
    carry_yd: float = 148.0
    lie_text: str = "IN BUNKER"
    player: str = "PLAYER"
    label_pop_frac: float = 0.72
    show_yardage_callouts: bool = True
    mode: str = "preview"   # preview | whole_hole | post_shot
    show_legend: bool = False
    show_scorebug: bool = False
    show_trace: bool = False
    show_landing: bool = False
    hfov_deg: float = 62.0


@dataclass
class FlyoverResult:
    frames: list
    n_move: int
    n_hold: int
    start_meta: dict = field(default_factory=dict)


class FlyoverScene:
    """Hole-frame metres: +y downrange, +x right, +z up. Origin = tee."""

    def __init__(self, hole_data, terrain, rot_deg, world_ball_ps=None, landing_world=None, pin_world=None):
        self.d = hole_data
        self.terrain = terrain
        self.rot = math.radians(rot_deg)
        self.polys = []
        self.trees = []
        self.pin_xyz = None
        self.bunker_centroids = []  # hole-frame m, for visibility checks
        self._build_ground()
        self._build_trees()
        ps = np.zeros((0, 3)) if world_ball_ps is None else np.asarray(world_ball_ps, float)
        self.ball_xyz = self._ball_to_hole(ps)
        if landing_world is None:
            g = np.array(self.d["green_center"], float)
            self.land_xyz = np.array([g[0] * YD, g[1] * YD, self.z_at(g[0] * YD, g[1] * YD)])
        else:
            self.land_xyz = self._world_to_hole3(landing_world)
        if pin_world is not None:
            self.pin_xyz = self._world_to_hole3(pin_world)
        else:
            g = np.array(self.d["green_center"], float)
            self.pin_xyz = np.array([g[0] * YD, g[1] * YD, self.z_at(g[0] * YD, g[1] * YD) + 0.05])

    def z_at(self, x, y):
        r = math.hypot(float(x), float(y))
        return float(self.terrain(r)) if self.terrain is not None else 0.0

    def _world_to_hole2(self, P):
        P = np.atleast_2d(np.asarray(P, float))[:, :2] / YD
        c, s = math.cos(self.rot), math.sin(self.rot)
        return np.stack([P[:, 0] * c + P[:, 1] * s, -P[:, 0] * s + P[:, 1] * c], 1)

    def _world_to_hole3(self, P):
        P = np.asarray(P, float).reshape(-1)
        xy = self._world_to_hole2(P[None])[0] * YD
        return np.array([xy[0], xy[1], float(P[2])])

    def _ball_to_hole(self, ps):
        ps = np.asarray(ps, float)
        if ps.ndim != 2 or len(ps) == 0:
            return np.zeros((0, 3))
        xy = self._world_to_hole2(ps) * YD
        return np.column_stack([xy[:, 0], xy[:, 1], ps[:, 2]])

    def _drape(self, pts_yd, lift=0.05):
        P = np.asarray(pts_yd, float)
        out = np.zeros((len(P), 3))
        out[:, 0] = P[:, 0] * YD
        out[:, 1] = P[:, 1] * YD
        for i, (x, y) in enumerate(out[:, :2]):
            out[i, 2] = self.z_at(x, y) + lift
        return out

    def _build_ground(self):
        rng = np.random.default_rng(7)
        # Overlapping irregular rough patches (jittered, soft gradient — avoid checkerboard)
        for y0 in np.arange(-12, 208, 10.0):
            for x0 in np.arange(-52, 52, 14.0):
                jx = float(rng.uniform(-3.0, 3.0))
                jy = float(rng.uniform(-3.0, 3.0))
                w = float(rng.uniform(15.0, 20.0))
                h = float(rng.uniform(11.0, 15.0))
                # slight diamond warp so edges aren't a regular grid
                xa, ya = x0 + jx, y0 + jy
                tile = [
                    [xa + float(rng.uniform(-1.5, 1.5)), ya + float(rng.uniform(-1.0, 1.0))],
                    [xa + w + float(rng.uniform(-1.5, 1.5)), ya + float(rng.uniform(-1.0, 1.0))],
                    [xa + w + float(rng.uniform(-1.5, 1.5)), ya + h + float(rng.uniform(-1.0, 1.0))],
                    [xa + float(rng.uniform(-1.5, 1.5)), ya + h + float(rng.uniform(-1.0, 1.0))],
                ]
                tt = (y0 + 12) / 220.0
                base = tuple(int(a * (1 - tt) + b * tt) for a, b in zip(PAL["rough_hi"], PAL["rough"]))
                jitter = int(rng.integers(-8, 9))
                col = tuple(int(np.clip(c + jitter, 0, 255)) for c in base)
                self.polys.append((self._drape(tile, 0.0), col, "rough"))

        # Fairway (with subtle mowing stripes inside fairway poly only)
        for f in self.d["features"]:
            if f["kind"] == "fairway" and f.get("closed", True):
                self.polys.append((self._drape(f["pts"], 0.04), PAL["fairway"], "fairway"))
                P = np.array(f["pts"], float)
                x0, x1 = P[:, 0].min() + 0.5, P[:, 0].max() - 0.5
                y0, y1 = P[:, 1].min(), P[:, 1].max()
                for k, yy in enumerate(np.arange(y0, y1, 7.0)):
                    if k % 2:
                        band = [[x0, yy], [x1, yy], [x1, min(yy + 3.0, y1)], [x0, min(yy + 3.0, y1)]]
                        self.polys.append((self._drape(band, 0.05), PAL["fairway_stripe"], "stripe"))

        # Water
        for f in self.d["features"]:
            if f["kind"] == "water" and f.get("closed", True):
                self.polys.append((self._drape(f["pts"], 0.06), PAL["water"], "water"))

        # Bunkers (higher lift + lips) — AFTER water so priority + lift win
        for f in self.d["features"]:
            if f["kind"] == "bunker" and f.get("closed", True):
                Pb = np.array(f["pts"], float)
                c = Pb.mean(0)
                self.bunker_centroids.append(np.array([c[0] * YD, c[1] * YD,
                                                       self.z_at(c[0] * YD, c[1] * YD) + 0.12]))
                # lip first (slightly expanded), then sand bowl on top
                lip = c + 1.12 * (Pb - c)
                self.polys.append((self._drape(lip, 0.10), PAL["sand_lip"], "sand_lip"))
                self.polys.append((self._drape(Pb, 0.14), PAL["sand"], "bunker"))

        # Green last among ground
        for f in self.d["features"]:
            if f["kind"] == "green" and f.get("closed", True):
                self.polys.append((self._drape(f["pts"], 0.16), PAL["green"], "green"))

    def _build_trees(self):
        rng = np.random.default_rng(11)
        for side in (-1, 1):
            for y_yd in np.linspace(12, 198, 24):
                base_x = side * (24 + float(rng.uniform(0, 14)))
                n = int(rng.integers(3, 6))
                cluster = []
                bx, by = base_x * YD, y_yd * YD
                for _ in range(n):
                    ox = float(rng.uniform(-3.8, 3.8))
                    oy = float(rng.uniform(-3.8, 3.8))
                    cluster.append(dict(
                        p=np.array([bx + ox, by + oy, self.z_at(bx + ox, by + oy)]),
                        r=float(rng.uniform(2.4, 5.2)),
                        h=float(rng.uniform(8.0, 16.0)),
                        shade=float(rng.uniform(0.88, 1.18)),
                    ))
                self.trees.append(cluster)


def _look_at(eye, target, up=np.array([0.0, 0.0, 1.0])):
    eye = np.asarray(eye, float); target = np.asarray(target, float)
    f = target - eye
    f = f / (np.linalg.norm(f) + 1e-9)
    s = np.cross(f, up); s = s / (np.linalg.norm(s) + 1e-9)
    u = np.cross(s, f)
    R = np.stack([s, u, -f], 0)
    return R, eye


def _project(pts, eye, R, f_px, W, H):
    X = (pts - eye) @ R.T
    z = -X[:, 2]
    z_safe = np.where(z > 0.5, z, np.nan)
    u = W * 0.5 + f_px * X[:, 0] / z_safe
    v = H * 0.5 - f_px * X[:, 1] / z_safe
    return np.stack([u, v], 1), z


def camera_path(t_norm, land_xyz, mode="preview", green_y=167.67 * YD):
    """t_norm in [0,1] over the moving portion."""
    if mode == "post_shot":
        eye0 = np.array([14.0, -18.0, 42.0])
        eye1 = np.array([11.0, float(land_xyz[1]) - 18.0, 22.0])
        tgt0 = np.array([2.0, 70.0, 2.0])
        tgt1 = np.array([float(land_xyz[0]), float(land_xyz[1]) + 8.0, float(land_xyz[2]) + 1.0])
        u = _smoothstep(min(1.0, t_norm / 0.82)) if t_norm < 0.82 else 1.0
        return _lerp(eye0, eye1, u), _lerp(tgt0, tgt1, u)

    if mode == "whole_hole":
        eye0 = np.array([22.0, -30.0, 50.0])
        eye1 = np.array([20.0, green_y - 55.0, 42.0])
        tgt0 = np.array([0.0, 60.0, -2.0])
        tgt1 = np.array([-2.0, green_y - 5.0, -5.0])
        if t_norm < 0.80:
            u = _smoothstep(t_norm / 0.80)
        else:
            u = 1.0
        return _lerp(eye0, eye1, u), _lerp(tgt0, tgt1, u)

    # preview: high behind tee, track along hole, hover high enough that water+bunkers+green stay in frame
    eye0 = np.array([8.0, -28.0, 58.0])            # ~190 ft, behind/slightly right of tee
    eye1 = np.array([10.0, green_y - 62.0, 74.0])  # ~243 ft, ~62 m short of green (overview)
    tgt0 = np.array([0.0, 75.0, -3.0])
    tgt1 = np.array([-1.0, green_y - 10.0, -9.0])  # look down toward green / front bunker
    # smooth ease-in, near-linear cruise, decelerate into hover
    if t_norm < 0.12:
        u = _smoothstep(t_norm / 0.12) * 0.10
    elif t_norm < 0.78:
        u = 0.10 + (t_norm - 0.12) / 0.66 * 0.80
    else:
        u = 0.90 + 0.10 * _smoothstep((t_norm - 0.78) / 0.22)
    return _lerp(eye0, eye1, u), _lerp(tgt0, tgt1, u)


def _shade(color, depth, lit=1.0, eye_z=40.0):
    c = np.array(color, float)
    dist = float(np.clip(1.12 - 0.28 * (depth / max(eye_z, 1.0)), 0.55, 1.15))
    lit = float(np.clip(lit, 0.55, 1.25))
    return tuple(int(np.clip(v * dist * lit, 0, 255)) for v in c)


def _fill_sky(img):
    H, W = img.shape[:2]
    top = np.array(PAL["sky_top"], np.float32)
    mid = np.array(PAL["sky_mid"], np.float32)
    bot = np.array(PAL["sky_bot"], np.float32)
    g = np.linspace(0, 1, H)[:, None, None]
    img[:] = np.where(g < 0.55,
                      top * (1 - g / 0.55) + mid * (g / 0.55),
                      mid * (1 - (g - 0.55) / 0.45) + bot * ((g - 0.55) / 0.45)).astype(np.uint8)


def _lit_factor(pts, sun=np.array([0.35, -0.2, 0.9])):
    if len(pts) < 3:
        return 1.0
    n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
    nn = np.linalg.norm(n)
    if nn < 1e-9:
        return 1.0
    n = n / nn
    sun = sun / (np.linalg.norm(sun) + 1e-9)
    return float(0.72 + 0.45 * max(0.0, float(n @ sun)))


def render_frame(scene, eye, target, W, H, hfov_deg=52.0,
                 show_label=False, label_text="", callouts=None, show_flag=True,
                 show_trace=True, show_landing=True):
    img = np.zeros((H, W, 3), np.uint8)
    _fill_sky(img)
    R, eye = _look_at(eye, target)
    f_px = 0.5 * W / math.tan(math.radians(hfov_deg) / 2)
    sun = np.array([0.4, -0.25, 0.88])

    draw_list = []
    for pts, col, kind in scene.polys:
        uv, z = _project(pts, eye, R, f_px, W, H)
        if not np.isfinite(uv).all() or np.nanmean(z) < 1.0:
            continue
        depth = float(np.nanmean(z))
        lit = _lit_factor(pts, sun)
        draw_list.append((depth, LAYER.get(kind, 0), uv, col, kind, lit, pts))

    # trees as organic canopy blobs (screen-space ellipses after projecting centres)
    tree_sprites = []
    for cluster in scene.trees:
        for tr in cluster:
            p, r, h, sh = tr["p"], tr["r"], tr["h"], tr["shade"]
            # trunk
            trunk = np.array([
                [p[0] - 0.22, p[1], p[2]],
                [p[0] + 0.22, p[1], p[2]],
                [p[0] + 0.18, p[1], p[2] + h * 0.40],
                [p[0] - 0.18, p[1], p[2] + h * 0.40],
            ])
            uv, z = _project(trunk, eye, R, f_px, W, H)
            if np.isfinite(uv).all() and np.nanmean(z) > 1.0:
                draw_list.append((float(np.nanmean(z)) + 0.3, LAYER["trunk"], uv, PAL["tree_dk"], "trunk", 0.9 * sh, trunk))
            for k, frac in enumerate((0.50, 0.72, 0.95)):
                cz = p[2] + h * frac
                rr = r * (1.20 - 0.22 * k)
                centre = np.array([[p[0], p[1], cz]])
                uv_c, z_c = _project(centre, eye, R, f_px, W, H)
                if not np.isfinite(uv_c).all() or float(z_c[0]) < 1.0:
                    continue
                # approximate screen radius from a side offset point
                side = np.array([[p[0] + rr, p[1], cz]])
                uv_s, _ = _project(side, eye, R, f_px, W, H)
                if not np.isfinite(uv_s).all():
                    continue
                rad = float(np.linalg.norm(uv_s[0] - uv_c[0]))
                col = PAL["tree_hi"] if k == 0 else (PAL["tree"] if k == 1 else PAL["tree_dk"])
                tree_sprites.append((float(z_c[0]) - 0.15 * k, uv_c[0], rad, col, sh))

    # far → near, then lower layer → higher layer (hazards over rough)
    draw_list.sort(key=lambda t: (-t[0], t[1]))
    for depth, _layer, uv, col, kind, lit, pts in draw_list:
        q = np.round(uv).astype(np.int32)
        if np.any(q[:, 0] < -W) or np.any(q[:, 0] > 2 * W):
            continue
        shade = _shade(col, depth, lit=lit, eye_z=max(30.0, abs(eye[2])))
        cv2.fillPoly(img, [q], shade, cv2.LINE_AA)
        if kind == "water":
            over = img.copy()
            cv2.fillPoly(over, [q], _shade(PAL["water_hi"], depth, lit=1.1), cv2.LINE_AA)
            cv2.addWeighted(over, 0.28, img, 0.72, 0, img)
            cv2.polylines(img, [q], True, _shade((220, 180, 120), depth), 1, cv2.LINE_AA)
        elif kind in ("bunker", "sand_lip"):
            cv2.polylines(img, [q], True, _shade(PAL["sand_edge"], depth), 1, cv2.LINE_AA)
        elif kind == "green":
            cv2.polylines(img, [q], True, _shade((70, 140, 90), depth), 1, cv2.LINE_AA)

    # canopy ellipses (sorted far→near)
    tree_sprites.sort(key=lambda t: -t[0])
    for depth, uv_c, rad, col, sh in tree_sprites:
        if rad < 1.5 or rad > 200:
            continue
        cx, cy = int(round(uv_c[0])), int(round(uv_c[1]))
        rx = max(2, int(round(rad)))
        ry = max(2, int(round(rad * 0.78)))
        shade = _shade(col, depth, lit=sh, eye_z=max(30.0, abs(eye[2])))
        hi = _shade(PAL["tree_hi"], depth, lit=min(1.25, sh * 1.1), eye_z=max(30.0, abs(eye[2])))
        cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, shade, -1, cv2.LINE_AA)
        cv2.ellipse(img, (cx - rx // 4, cy - ry // 5), (max(2, rx // 2), max(2, ry // 2)), 0, 0, 360, hi, -1, cv2.LINE_AA)

    # Hazard second pass: re-draw bunkers/water/green on top so rough never covers them
    for pts, col, kind in scene.polys:
        if kind not in ("water", "sand_lip", "bunker", "green"):
            continue
        uv, z = _project(pts, eye, R, f_px, W, H)
        if not np.isfinite(uv).all() or np.nanmean(z) < 1.0:
            continue
        depth = float(np.nanmean(z))
        lit = _lit_factor(pts, sun)
        q = np.round(uv).astype(np.int32)
        shade = _shade(col, depth, lit=lit, eye_z=max(30.0, abs(eye[2])))
        cv2.fillPoly(img, [q], shade, cv2.LINE_AA)
        if kind == "water":
            over = img.copy()
            cv2.fillPoly(over, [q], _shade(PAL["water_hi"], depth, lit=1.1), cv2.LINE_AA)
            cv2.addWeighted(over, 0.22, img, 0.78, 0, img)
        elif kind in ("bunker", "sand_lip"):
            cv2.polylines(img, [q], True, _shade(PAL["sand_edge"], depth), 1, cv2.LINE_AA)

    # flag on green
    if show_flag and scene.pin_xyz is not None:
        pin = scene.pin_xyz
        pole = np.array([pin, pin + np.array([0, 0, 6.0])])
        flag = np.array([
            pin + np.array([0, 0, 6.0]),
            pin + np.array([2.2, 0, 5.2]),
            pin + np.array([0, 0, 4.4]),
        ])
        uv, z = _project(pole, eye, R, f_px, W, H)
        if np.isfinite(uv).all() and np.nanmin(z) > 1:
            cv2.line(img, tuple(np.round(uv[0]).astype(int)), tuple(np.round(uv[1]).astype(int)),
                     PAL["flag_pole"], 2, cv2.LINE_AA)
        uv, z = _project(flag, eye, R, f_px, W, H)
        if np.isfinite(uv).all() and np.nanmean(z) > 1:
            cv2.fillPoly(img, [np.round(uv).astype(np.int32)], PAL["flag"], cv2.LINE_AA)

    # ball trace
    if show_trace and len(scene.ball_xyz) >= 2:
        uv, z = _project(scene.ball_xyz, eye, R, f_px, W, H)
        ok = np.isfinite(uv).all(1) & (z > 1.0)
        if ok.sum() >= 2:
            pts = np.round(uv[ok]).astype(np.int32)
            cv2.polylines(img, [pts], False, (25, 45, 45), 3, cv2.LINE_AA)
            cv2.polylines(img, [pts], False, PAL["track"], 2, cv2.LINE_AA)

    # landing marker
    land_px = None
    if show_landing:
        luv, lz = _project(scene.land_xyz[None], eye, R, f_px, W, H)
        if np.isfinite(luv).all() and float(lz[0]) > 1.0:
            lx, ly = int(round(luv[0, 0])), int(round(luv[0, 1]))
            land_px = (lx, ly)
            cv2.circle(img, (lx, ly), 6, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(img, (lx, ly), 5, PAL["land_mark"], -1, cv2.LINE_AA)
            cv2.circle(img, (lx, ly), 2, (0, 0, 0), -1, cv2.LINE_AA)
            if show_label and label_text:
                _landing_label(img, lx, ly, label_text)

    if callouts:
        for c in callouts:
            p = np.array([c["x"], c["y"], scene.z_at(c["x"], c["y"]) + 0.5])
            uv, z = _project(p[None], eye, R, f_px, W, H)
            if np.isfinite(uv).all() and float(z[0]) > 1.0:
                _callout(img, int(round(uv[0, 0])), int(round(uv[0, 1])), c["text"])

    return img, land_px, dict(eye=eye, R=R, f_px=f_px, W=W, H=H)


def _landing_label(img, x, y, text):
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    scale, thick = 0.45, 1
    sizes = [cv2.getTextSize(ln, FONT, scale, thick)[0] for ln in lines]
    tw = max(s[0] for s in sizes) + 16
    th = sum(s[1] for s in sizes) + 8 * len(lines) + 8
    H, W = img.shape[:2]
    x0 = min(W - tw - 4, max(4, x + 16))
    y0 = min(H - th - 4, max(4, y - th - 12))
    cv2.rectangle(img, (x0, y0), (x0 + tw, y0 + th), PAL["label_bg"], -1)
    cv2.rectangle(img, (x0, y0), (x0 + tw, y0 + th), (0, 0, 0), 1)
    cy = y0 + 6
    for ln, (w, h) in zip(lines, sizes):
        cy += h
        cv2.putText(img, ln, (x0 + 8, cy), FONT, scale, PAL["label_tx"], thick, cv2.LINE_AA)
        cy += 6
    cv2.line(img, (x, y), (x0, y0 + th // 2), (0, 0, 0), 1, cv2.LINE_AA)


def _callout(img, x, y, text):
    scale = 0.38
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, 1)
    x0, y0 = x - tw // 2 - 5, y - th - 14
    H, W = img.shape[:2]
    x0 = max(2, min(W - tw - 12, x0)); y0 = max(2, min(H - th - 12, y0))
    cv2.rectangle(img, (x0, y0), (x0 + tw + 10, y0 + th + 8), (255, 255, 255), -1)
    cv2.rectangle(img, (x0, y0), (x0 + tw + 10, y0 + th + 8), (0, 0, 0), 1)
    cv2.putText(img, text, (x0 + 5, y0 + th + 3), FONT, scale, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.line(img, (x, y), (x0 + tw // 2 + 5, y0 + th + 8), (0, 0, 0), 1, cv2.LINE_AA)


def _hole_badge(img, hole, par, yards):
    text = "HOLE %d  |  PAR %d  |  YARDS %d" % (hole, par, yards)
    scale = 0.50
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, 1)
    pad_x, pad_y = 14, 10
    H, W = img.shape[:2]
    bw, bh = tw + 2 * pad_x, th + 2 * pad_y
    x0, y0 = W - bw - 16, 14
    cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), PAL["badge_bg"], -1)
    cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), (20, 40, 20), 1)
    cv2.putText(img, text, (x0 + pad_x, y0 + pad_y + th), FONT, scale, PAL["badge_tx"], 1, cv2.LINE_AA)


def _legend(img, player, shot_name="TEE SHOT"):
    H, W = img.shape[:2]
    lines = [player.upper(), shot_name]
    scale = 0.42
    tw = max(cv2.getTextSize(ln, FONT, scale, 1)[0][0] for ln in lines) + 36
    th = 48
    x0, y0 = 16, H - th - 16
    over = img.copy()
    cv2.rectangle(over, (x0, y0), (x0 + tw, y0 + th), PAL["legend_bg"], -1)
    cv2.addWeighted(over, 0.78, img, 0.22, 0, img)
    cv2.rectangle(img, (x0, y0), (x0 + tw, y0 + th), (60, 60, 60), 1)
    cv2.circle(img, (x0 + 14, y0 + 16), 6, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(img, (x0 + 14, y0 + 16), 5, PAL["track"], -1, cv2.LINE_AA)
    cv2.putText(img, lines[0], (x0 + 28, y0 + 20), FONT, scale, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, lines[1], (x0 + 28, y0 + 40), FONT, 0.38, (200, 200, 200), 1, cv2.LINE_AA)


def timing(cfg: FlyoverConfig):
    n_move = max(1, int(round(cfg.secs * cfg.fps)))
    n_hold = max(1, int(round(cfg.hold_secs * cfg.fps)))
    return n_move, n_hold, n_move + n_hold


def preview_callouts():
    """Hole yardages from Blue tee (not landing spots)."""
    return [
        dict(x=0.0 * YD, y=127.8 * YD, text="128 YDS", pop=0.28),          # water carry
        dict(x=-3.06 * YD, y=144.26 * YD, text="144 YDS", pop=0.48),        # front bunker
        dict(x=0.0 * YD, y=151.0 * YD, text="151 YDS", pop=0.62),           # green front
        dict(x=0.0 * YD, y=167.67 * YD, text="168 YDS", pop=0.78),          # green center
    ]


def is_sand_pixel(bgr, tol=35):
    """True if pixel is in the sand / sand-lip family (BGR), allowing distance shading."""
    b, g, r = [int(v) for v in bgr]
    # sand ~ BGR (185,225,240), lip ~ (210,235,245); shaded ~ (150,180,190)
    if g < 145 or b < 120 or r < 130:
        return False
    # reject green turf: strong G, weaker R & B
    if g > r + 25 and g > b + 25:
        return False
    # reject deep rough/trees (dark)
    if (b + g + r) < 400:
        return False
    return True


def bunker_visibility_check(scene, img, eye, target, W=1280, H=720, hfov_deg=52.0):
    """Sample projected bunker centroids on final frame; return per-bunker report."""
    R, eye = _look_at(eye, target)
    f_px = 0.5 * W / math.tan(math.radians(hfov_deg) / 2)
    out = []
    for i, c in enumerate(scene.bunker_centroids):
        uv, z = _project(c[None], eye, R, f_px, W, H)
        if not np.isfinite(uv).all() or float(z[0]) < 1.0:
            out.append(dict(index=i, visible=False, reason="behind_camera_or_nan",
                            centroid_m=[round(float(v), 2) for v in c]))
            continue
        x, y = int(round(uv[0, 0])), int(round(uv[0, 1]))
        if not (0 <= x < W and 0 <= y < H):
            out.append(dict(index=i, visible=False, reason="offscreen", px=[x, y],
                            centroid_m=[round(float(v), 2) for v in c]))
            continue
        # sample 3x3 neighbourhood
        samples = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                xx, yy = x + dx, y + dy
                if 0 <= xx < W and 0 <= yy < H:
                    samples.append(img[yy, xx])
        ok = any(is_sand_pixel(s) for s in samples)
        mean = np.mean(samples, axis=0).astype(int).tolist() if samples else None
        out.append(dict(index=i, visible=bool(ok), px=[x, y], bgr_mean=mean,
                        centroid_m=[round(float(v), 2) for v in c],
                        reason=None if ok else "not_sand_colored"))
    return out


def render(scene, cfg: FlyoverConfig, scoreboard_draw=None) -> FlyoverResult:
    n_move, n_hold, _ = timing(cfg)
    land = scene.land_xyz
    green_y = float(np.array(scene.d["green_center"])[1]) * YD
    is_preview = cfg.mode == "preview"
    show_trace = bool(cfg.show_trace) and not is_preview
    show_landing = bool(cfg.show_landing) and not is_preview
    show_legend = bool(cfg.show_legend) and not is_preview
    label = "" if is_preview else ("TEE SHOT\n%s\n%.0f YDS" % (cfg.lie_text, cfg.carry_yd))
    if is_preview:
        callout_defs = preview_callouts() if cfg.show_yardage_callouts else []
    else:
        callout_defs = [
            dict(x=0.0 * YD, y=127.8 * YD, text="128 YDS", pop=0.35),
            dict(x=-3.06 * YD, y=144.26 * YD, text="144 YDS", pop=0.55),
        ] if cfg.show_yardage_callouts else []

    # camera end for meta / visibility
    eye_end, tgt_end = camera_path(1.0, land, mode=cfg.mode, green_y=green_y)
    eye0, tgt0 = camera_path(0.0, land, mode=cfg.mode, green_y=green_y)

    frames = []
    last = None
    last_proj = None
    for i in range(n_move):
        t = i / max(1, n_move - 1)
        eye, tgt = camera_path(t, land, mode=cfg.mode, green_y=green_y)
        show_lab = (not is_preview) and (t >= cfg.label_pop_frac)
        active = [c for c in callout_defs if t >= c["pop"]] if callout_defs else None
        img, _, proj = render_frame(
            scene, eye, tgt, cfg.W, cfg.H, hfov_deg=cfg.hfov_deg,
            show_label=show_lab, label_text=label, callouts=active, show_flag=True,
            show_trace=show_trace, show_landing=show_landing,
        )
        _hole_badge(img, cfg.hole, cfg.par, cfg.card_yd)
        if show_legend:
            _legend(img, cfg.player, "TEE SHOT")
        if scoreboard_draw and cfg.show_scorebug and not is_preview:
            scoreboard_draw(img)
        frames.append(img)
        last = img
        last_proj = (eye, tgt)
    hold = last.copy() if last is not None else np.zeros((cfg.H, cfg.W, 3), np.uint8)
    for _ in range(n_hold):
        frames.append(hold.copy())

    bunk_vis = []
    if last is not None and last_proj is not None:
        bunk_vis = bunker_visibility_check(scene, last, last_proj[0], last_proj[1], cfg.W, cfg.H, hfov_deg=cfg.hfov_deg)

    meta = dict(
        n_move=n_move, n_hold=n_hold, secs=cfg.secs, hold_secs=cfg.hold_secs, mode=cfg.mode,
        label_pop_frac=cfg.label_pop_frac,
        camera=dict(
            start_eye=[float(v) for v in eye0],
            end_eye=[float(v) for v in eye_end],
            start_target=[float(v) for v in tgt0],
            end_target=[float(v) for v in tgt_end],
            note=("preview: high behind tee, glide along hole, hover high short of green"
                  if is_preview else
                  "whole-hole/post-shot path"),
        ),
        style="stylized 3D from hole-map geometry + slope terrain (NOT real imagery)",
        ball_trace=("none (preview)" if is_preview else "full path from frame 0 (fitted 3D)"),
        bunker_visibility=bunk_vis,
        show_trace=show_trace, show_landing=show_landing, show_legend=show_legend,
    )
    return FlyoverResult(frames=frames, n_move=n_move, n_hold=n_hold, start_meta=meta)


def trigger_frame(landing_frame, splash_end_frame, clip_len, fps, pad_after_splash_s=0.15):
    """Frame index for hard-cut into an in-clip flyover (unused while --flyover default off)."""
    fps = float(fps)
    after_splash = int(math.ceil(splash_end_frame + pad_after_splash_s * fps))
    after_land = int(math.ceil(landing_frame + 0.5 * fps))
    cut = max(after_splash, after_land)
    return int(min(max(cut, 0), max(0, clip_len)))
