"""Tee-to-green terrain: ground height z(r) (m, relative to the tee) as a piecewise-linear
function of horizontal distance r (m) from the tee. Flat terrain = all zeros.

The slope model is fitted (numpy LM) so camera-projected ground points at the mapped yardages
land on their observed image rows. Anchors (ariad.golf hole-11 map, image column ~506):
  water near edge  128 yd -> row 414,  bunker front 144 yd -> 382,
  bunker centre    148 yd -> 375,      bunker back  153 yd -> 366
plus a soft prior: green centre (168 yd) ~20 ft (6.1 m) below the tee.
Free parameters: horizon row (camera pitch), z at the water, z at the green centre.
"""
import math
import numpy as np

YD = 0.9144
ANCHORS = [(128, 414.0), (144, 382.0), (148, 375.0), (153, 366.0)]   # (yards, image row)
ANCHOR_COL = 506.5
GREEN_YD, GREEN_DROP_M = 168, -20 * 0.3048


class Terrain:
    def __init__(self, knots_r=(0.0, 1000.0), knots_z=(0.0, 0.0), name="flat"):
        self.r = np.asarray(knots_r, float)
        self.z = np.asarray(knots_z, float)
        self.name = name

    def __call__(self, r):
        return np.interp(r, self.r, self.z)          # constant beyond the last knot

    def describe(self):
        return dict(name=self.name, knots_yd=[round(v / YD, 1) for v in self.r],
                    knots_z_m=[round(v, 2) for v in self.z], knots_z_ft=[round(v / 0.3048, 1) for v in self.z])


def ground_point(cam, px, terrain, r_max=600.0):
    """Intersect the pixel ray with the terrain surface (first crossing)."""
    d = cam.ray(px)
    if terrain is None or terrain.name == "flat":
        if d[2] >= 0:
            return None
        return cam.C + (-cam.C[2] / d[2]) * d
    prev = None
    for s in np.arange(0.5, 2000.0, 0.25):
        p = cam.C + s * d
        r = math.hypot(p[0], p[1])
        if r > r_max:
            return None
        g = p[2] - terrain(r)
        if g <= 0:
            if prev is None:
                return p
            s0, g0 = prev
            s1 = s0 + (s - s0) * g0 / (g0 - g)
            return cam.C + s1 * d
        prev = (s, g)
    return None


def pixel_yards(cam, px, terrain):
    p = ground_point(cam, px, terrain)
    return None if p is None else math.hypot(p[0], p[1]) / YD


def slope_terrain(z_w, z_g):
    r_w, r_g = 128 * YD, GREEN_YD * YD
    return Terrain([0.0, r_w, r_g, r_g + 200], [0.0, z_w, z_g, z_g], name="slope")


def fit_slope(make_cam, use_prior=True, prior_w=2.0):
    """make_cam(horizon_row) -> PinholeCamera. Returns (terrain, horizon_row, report)."""
    def res(x):
        hz, zw, zg = x
        cam = make_cam(hz)
        ter = slope_terrain(zw, zg)
        # bearing of the anchor column: use the bunker-centre column ray's azimuth
        out = []
        for yd, row in ANCHORS:
            r = yd * YD
            # point at distance r from the tee along the line through the anchor column
            az = _anchor_az(cam, ter)
            P = np.array([r * math.sin(az), r * math.cos(az), ter(r)])
            uv, _ = cam.project(P)
            out.append(uv[0, 1] - row)
        if use_prior:
            out.append(prior_w * (zg - GREEN_DROP_M))
        return np.array(out)

    from .trajectory3d import lm
    x0 = np.array([330.0, -8.0, -6.0])
    x, r = lm(res, x0, np.array([250.0, -40.0, -40.0]), np.array([450.0, 20.0, 20.0]), iters=100)
    cam = make_cam(x[0]); ter = slope_terrain(x[1], x[2])
    resid = res(x)
    rep = dict(free_params=["horizon_row", "z_water_m", "z_green_m"], n_row_anchors=len(ANCHORS),
               prior_green_drop_ft=-20 if use_prior else None,
               horizon_row=round(float(x[0]), 1), pitch_deg=round(math.degrees(cam.pitch), 2),
               anchor_row_residuals_px=[round(float(v), 2) for v in resid[:len(ANCHORS)]],
               prior_residual_m=round(float(resid[-1] / prior_w), 2) if use_prior else None,
               terrain=ter.describe())
    return ter, float(x[0]), rep


def _anchor_az(cam, ter):
    """Horizontal bearing (from +Y) of the bunker-centre column, from where its ray meets the
    ground roughly at the anchor distance (column is ~constant across the anchors)."""
    d = cam.ray((ANCHOR_COL, 375.0))
    v = cam.C[:2] + d[:2] * 140.0
    return math.atan2(v[0], v[1])
