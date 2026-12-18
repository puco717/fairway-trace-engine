"""Static pin marker in the camera view.

Default style 'tohole' matches broadcast PGA 'TO HOLE' flag: compact two-row rectangular
label (navy header + white body) with a thin white pole to the pin point — no ring, no
badge, no flag icon. Style 'neon' keeps the earlier neon-lime badge + ground ring.

Placement: the flagstick is not resolvable in the pre-swing frames (green sits in shadow
behind tree trunks at ~170 yd), so the pin is the map's green centre (hole JSON, yards
from the tee), rotated into the sim world with the same tee->front-bunker alignment the
map uses, put on the slope terrain and projected through the camera model."""
import math
import numpy as np
import cv2
from . import ground_overlay as GO

FONT = cv2.FONT_HERSHEY_SIMPLEX
TRACK = (20, 255, 57)   # neon lime #39FF14
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
# PGA-example navy / white defaults (BGR)
NAVY = (90, 45, 20)     # dark navy header
YD = 0.9144
STYLES = ("tohole", "neon")


def _front_bunker(d):
    bs = [np.array(f["pts"]) for f in d["features"] if f["kind"] == "bunker"]
    g = d["green_center"][1]
    return min(bs, key=lambda P: abs(P[:, 0].mean()) + (0 if P[:, 1].mean() < g else 1e3))


def hole_to_world(hole, world_target_xy, terrain, hxy):
    """Hole-frame point (yd) -> world metres on the terrain. Same rotation as hole_map.align()."""
    c = _front_bunker(hole).mean(0)
    rot = math.atan2(c[0], c[1]) - math.atan2(world_target_xy[0], world_target_xy[1])
    hx, hy = hxy
    cr, sr = math.cos(rot), math.sin(rot)
    wx, wy = (hx * cr - hy * sr) * YD, (hx * sr + hy * cr) * YD   # inverse of world_to_hole
    z = float(GO.zfun(terrain)(math.hypot(wx, wy)))
    return np.array([wx, wy, z]), math.degrees(rot), math.hypot(hx, hy)


def pin_world(hole, world_target_xy, terrain):
    return hole_to_world(hole, world_target_xy, terrain, hole.get("pin", hole["green_center"]))


def _draw_neon(img, cam, P, terrain, yards, stem_px=35, ring_m=3.0, k=0.6):
    """Previous neon-lime badge + dashed stem + ground ring."""
    GO.draw_landing_ring(img, cam, P, terrain, TRACK, radius_m=ring_m, thick=2)
    base = GO.project(cam, P[None])[0]
    bx, by = int(round(base[0])), int(round(base[1]))
    tip = by - int(14 * k)
    for y in range(tip, by - 2, 6):
        cv2.line(img, (bx, y), (bx, min(by - 2, y + 3)), BLACK, 3, cv2.LINE_AA)
        cv2.line(img, (bx, y), (bx, min(by - 2, y + 3)), TRACK, 1, cv2.LINE_AA)
    top = tip - stem_px
    stem = np.array([[bx - 3, top], [bx + 3, top], [bx, tip]], np.int32)
    cv2.fillPoly(img, [stem], TRACK, cv2.LINE_AA); cv2.polylines(img, [stem], True, BLACK, 1, cv2.LINE_AA)
    cy, r = top - int(12 * k), int(round(14 * k))
    cv2.circle(img, (bx, cy), r + 2, BLACK, -1, cv2.LINE_AA)
    cv2.circle(img, (bx, cy), r, TRACK, -1, cv2.LINE_AA)
    cv2.line(img, (bx - 2, cy + 4), (bx - 2, cy - 5), BLACK, 1, cv2.LINE_AA)
    cv2.fillPoly(img, [np.array([[bx - 2, cy - 5], [bx + 4, cy - 3], [bx - 2, cy]], np.int32)], BLACK, cv2.LINE_AA)
    s = "%dy" % round(yards)
    (w, h), _ = cv2.getTextSize(s, FONT, 0.48, 1)
    org = (bx - w // 2, cy - r - 6)
    from .scoreboard import outlined_text
    outlined_text(img, s, org, 0.48, WHITE, 1)
    return dict(base=(bx, by), box=(org[0] - 2, org[1] - h - 2, org[0] + w + 2, by + 3), style="neon")


def _draw_tohole(img, cam, P, terrain, yards, header_bgr=None, body_bgr=None, pole_px=42):
    """PGA-style 'TO HOLE' two-row flag + thin white pole. No ring, no badge."""
    header = NAVY if header_bgr is None else tuple(int(v) for v in header_bgr)
    body = WHITE if body_bgr is None else tuple(int(v) for v in body_bgr)
    base = GO.project(cam, P[None])[0]
    if not np.isfinite(base).all():
        return dict(base=(0, 0), box=(0, 0, 0, 0), style="tohole")
    bx, by = int(round(base[0])), int(round(base[1]))
    n = int(round(yards))
    # measure text for label width
    (tw1, th1), _ = cv2.getTextSize("TO HOLE", FONT, 0.42, 1)
    num = str(n)
    (tw_n, th_n), _ = cv2.getTextSize(num, FONT, 0.55, 2)
    (tw_u, th_u), _ = cv2.getTextSize(" YDS", FONT, 0.40, 1)
    inner_w = max(tw1, tw_n + tw_u) + 16
    row_h = 18
    lab_h = row_h * 2
    lab_w = max(72, inner_w)
    # label sits above the pole tip
    tip_y = by - pole_px
    x0 = bx - lab_w // 2
    y0 = tip_y - lab_h
    # clamp lightly inside frame
    H, W = img.shape[:2]
    x0 = max(2, min(W - lab_w - 2, x0))
    y0 = max(2, y0)
    # header row
    cv2.rectangle(img, (x0, y0), (x0 + lab_w, y0 + row_h), header, -1)
    # body row
    cv2.rectangle(img, (x0, y0 + row_h), (x0 + lab_w, y0 + lab_h), body, -1)
    # crisp 1 px outer edge
    cv2.rectangle(img, (x0, y0), (x0 + lab_w, y0 + lab_h), BLACK, 1)
    # TO HOLE — single-pass white on navy (no outline = no ghosting)
    tx1 = x0 + (lab_w - tw1) // 2
    ty1 = y0 + (row_h + th1) // 2
    cv2.putText(img, "TO HOLE", (tx1, ty1), FONT, 0.42, WHITE, 1, cv2.LINE_AA)
    # number + YDS on white — dark navy, number thicker; single pass each
    gap = 3
    block_w = tw_n + tw_u
    tx2 = x0 + (lab_w - block_w) // 2
    ty2 = y0 + row_h + (row_h + th_n) // 2
    cv2.putText(img, num, (tx2, ty2), FONT, 0.55, header, 2, cv2.LINE_AA)
    cv2.putText(img, " YDS", (tx2 + tw_n, ty2), FONT, 0.40, header, 1, cv2.LINE_AA)
    # thin white pole from label bottom-center to pin; dark hairline behind for contrast
    top_pole = (bx, y0 + lab_h)
    bot_pole = (bx, by)
    cv2.line(img, top_pole, bot_pole, BLACK, 2, cv2.LINE_AA)
    cv2.line(img, top_pole, bot_pole, WHITE, 1, cv2.LINE_AA)
    # tiny tip mark on the green (not a ring)
    cv2.circle(img, (bx, by), 2, WHITE, -1, cv2.LINE_AA)
    cv2.circle(img, (bx, by), 2, BLACK, 1, cv2.LINE_AA)
    return dict(base=(bx, by), box=(x0, y0, x0 + lab_w, by + 3), style="tohole",
                label_box=(x0, y0, x0 + lab_w, y0 + lab_h))


def draw(img, cam, P, terrain, yards, style="tohole", stem_px=35, ring_m=3.0, k=0.6,
         header_bgr=None, body_bgr=None, pole_px=42):
    """Draw the pin marker. style='tohole' (default) or 'neon'."""
    style = (style or "tohole").lower()
    if style == "neon":
        return _draw_neon(img, cam, P, terrain, yards, stem_px=stem_px, ring_m=ring_m, k=k)
    return _draw_tohole(img, cam, P, terrain, yards, header_bgr=header_bgr, body_bgr=body_bgr, pole_px=pole_px)
