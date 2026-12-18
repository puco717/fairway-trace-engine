"""Overlays that lie ON the terrain surface z = terrain(r) rather than a flat z = 0 plane:
ground shadow trace under the flight, a landing ring in the local sloped tangent plane, and
yardage ticks along the tee->target line."""
import math
import numpy as np
import cv2

FLAT = None


def zfun(terrain):
    return (lambda r: np.zeros_like(np.asarray(r, float))) if terrain is None else terrain


def ground_under(ps, terrain):
    """Terrain point directly below each 3D ball position (same x, y)."""
    ps = np.atleast_2d(ps)
    r = np.hypot(ps[:, 0], ps[:, 1])
    return np.stack([ps[:, 0], ps[:, 1], zfun(terrain)(r)], 1)


def normal(terrain, xy, h=0.5):
    """Unit surface normal of z(r) at horizontal point xy (radial slope only)."""
    x, y = xy; r = math.hypot(x, y)
    if r < 1e-6:
        return np.array([0.0, 0.0, 1.0])
    z = zfun(terrain)
    dzdr = float((z(r + h) - z(max(0.0, r - h))) / (r + h - max(0.0, r - h)))
    gx, gy = dzdr * x / r, dzdr * y / r
    n = np.array([-gx, -gy, 1.0])
    return n / np.linalg.norm(n)


def ring_points(center, n, radius_m, k=48):
    a = np.cross(n, [0.0, 0.0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0.0, 0.0])
    e1 = a / np.linalg.norm(a); e2 = np.cross(n, e1)
    t = np.linspace(0, 2 * math.pi, k, endpoint=False)
    return center + radius_m * (np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * e2)


def project(cam, P):
    uv, z = cam.project(P)
    uv[z <= 0] = np.nan
    return uv


def draw_shadow(img, cam, ps, terrain, color=(30, 30, 30), alpha=0.45):
    """Ground trace under the flight; width shrinks with depth (perspective)."""
    G = ground_under(ps, terrain)
    uv = project(cam, G)
    dep = np.linalg.norm(G - cam.C, axis=1)
    over = img.copy()
    for i in range(len(uv) - 1):
        if np.isfinite(uv[i]).all() and np.isfinite(uv[i + 1]).all():
            w = int(np.clip(round(0.35 * cam.f / dep[i]), 1, 6))   # ~0.35 m wide stripe
            cv2.line(over, tuple(np.round(uv[i]).astype(int)), tuple(np.round(uv[i + 1]).astype(int)), color, w, cv2.LINE_AA)
    cv2.addWeighted(over, alpha, img, 1 - alpha, 0, img)
    return uv


def draw_landing_ring(img, cam, land, terrain, color, radius_m=1.0, thick=1):
    """Ring of radius_m lying in the local tangent plane at the ball-terrain intersection."""
    n = normal(terrain, land[:2])
    uv = project(cam, ring_points(np.asarray(land, float), n, radius_m))
    c = project(cam, np.asarray(land, float)[None])[0]
    if np.isfinite(uv).all():
        cv2.polylines(img, [np.round(uv).astype(np.int32)], True, (0, 0, 0), thick + 1, cv2.LINE_AA)
        cv2.polylines(img, [np.round(uv).astype(np.int32)], True, color, thick, cv2.LINE_AA)
        cv2.circle(img, tuple(np.round(c).astype(int)), 1, color, -1, cv2.LINE_AA)
    return c, uv, n


def tick_points(cam, terrain, az, yards, half_w_m=2.0):
    out = []
    for yd in yards:
        r = yd * 0.9144
        P = np.array([r * math.sin(az), r * math.cos(az), float(zfun(terrain)(r))])
        perp = np.array([math.cos(az), -math.sin(az), 0.0])
        A, B = P - half_w_m * perp, P + half_w_m * perp
        for Q in (A, B):
            Q[2] = float(zfun(terrain)(math.hypot(Q[0], Q[1])))
        uv = project(cam, np.stack([P, A, B]))
        out.append(dict(yd=yd, world=P, center_px=uv[0], ends_px=uv[1:]))
    return out


def draw_ticks(img, ticks, color=(255, 255, 255), min_sep_px=9):
    """Ticks closer than min_sep_px on screen to an already drawn one are skipped (the
    tee->water segment of the profile is a straight unconstrained line, so 50/100/128 yd
    pile up within ~10 rows); all ticks are still reported numerically."""
    drawn = []
    for t in sorted(ticks, key=lambda t: -t["yd"]):
        c0 = t["center_px"]
        if not np.isfinite(c0).all() or any(np.hypot(*(c0 - d)) < min_sep_px for d in drawn):
            continue
        drawn.append(c0)
        a, b = t["ends_px"]
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            continue
        for c, w in (((0, 0, 0), 3), (color, 1)):
            cv2.line(img, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), c, w, cv2.LINE_AA)
        p = (int(round(b[0])) + 4, int(round(b[1])) + 4)
        for c, w in (((0, 0, 0), 3), (color, 1)):
            cv2.putText(img, "%d" % t["yd"], p, cv2.FONT_HERSHEY_SIMPLEX, 0.4, c, w, cv2.LINE_AA)
