"""Secondary yardage markers in the camera view (same family as the pin marker, visually lighter):
a small ground tick in the local tangent plane at the feature point, a thin white leader up to a
small black pill reading e.g. '128y WATER' (yardage in track yellow, descriptor white).

Feature points come from the hole JSON polygons (yards, tee origin, +y to green centre):
  water carry  = far edge of the front water where it crosses the tee->pin line
  bunker front = point of the front-bunker polygon nearest the tee
  green front  = point of the green polygon nearest the tee
Each is put in the sim world with pin_marker.hole_to_world (map alignment) on the slope terrain,
then projected through the camera. Static (fixed camera)."""
import math
import numpy as np
import cv2
from . import ground_overlay as GO
from . import pin_marker as PM

FONT = cv2.FONT_HERSHEY_SIMPLEX
TRACK = (0, 215, 255)
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)


def _line_crossings(P, x0=0.0):
    ys = []
    for a, b in zip(P, np.roll(P, -1, 0)):
        if (a[0] - x0) * (b[0] - x0) <= 0 and a[0] != b[0]:
            t = (x0 - a[0]) / (b[0] - a[0]); ys.append(a[1] + t * (b[1] - a[1]))
    return sorted(ys)


def feature_points(hole):
    """Returns [(key, descriptor, hole_xy, method)]."""
    pin = np.array(hole.get("pin", hole["green_center"]), float)
    g = pin[1]
    fs = [(f["kind"], np.array(f["pts"])) for f in hole["features"] if f["closed"]]
    out = []
    # front water: the water polygon crossing the tee->pin line before the green
    for k, P in fs:
        if k == "water":
            ys = [y for y in _line_crossings(P, 0.0) if y < g]
            if ys:
                out.append(("water", "WATER", (0.0, max(ys)), "far edge on tee->pin line")); break
    fb = PM._front_bunker(hole)
    v = fb[np.argmin(np.hypot(fb[:, 0], fb[:, 1]))]
    out.append(("bunker", "BUNKER", tuple(v), "front-bunker polygon point nearest tee"))
    # green_front (151y) intentionally omitted 2026-11-06
    return out


def build(hole, world_target_xy, terrain, cam):
    ms = []
    for key, desc, hxy, how in feature_points(hole):
        P, _, yd = PM.hole_to_world(hole, world_target_xy, terrain, hxy)
        px = GO.project(cam, P[None])[0]
        ms.append(dict(key=key, desc=desc, hole_yd=[round(float(hxy[0]), 2), round(float(hxy[1]), 2)], yards=yd,
                       label="%dy" % round(yd), method=how, world=P, px=px))
    return ms


def image_anchor(pre_bgr, m, search=(-12, 30)):
    """Snap a marker to the visible edge in the pre-swing frame, same column as the model point.
    bunker: front lip = first row below the bright sand (gray > 200 -> < 190) in a 5-px column.
    water: back/far edge = top of the first dark run (gray < 80, >= 2 rows) below the model row - 25."""
    g = cv2.cvtColor(pre_bgr, cv2.COLOR_BGR2GRAY).astype(float)
    x = int(round(m["px"][0])); y0 = int(round(m["px"][1]))
    col = g[:, max(0, x - 2):x + 3].mean(1)
    if m["key"] == "bunker":
        ys = [y for y in range(y0 + search[0], y0 + search[1]) if col[y] > 200]
        if ys:
            y = max(ys) + 1
            while y < y0 + search[1] and col[y] > 190:
                y += 1
            return (float(x), float(y)), "front lip below sand (gray >200 -> <190)"
    if m["key"] == "water":
        for y in range(y0 - 25, y0 + 10):
            if col[y] < 80 and col[y + 1] < 80:
                return (float(x), float(y)), "top (far/back) edge of visible water strip (gray <80)"
    return None, None


def apply_image_anchors(ms, pre_bgr):
    for m in ms:
        if m["key"] not in ("bunker", "water"):
            continue
        a, how = image_anchor(pre_bgr, m)
        if a is not None:
            m["model_px"] = [float(v) for v in m["px"]]
            m["px"] = np.array(a); m["image_anchor"] = how
            m["centered"] = "below" if m["key"] == "bunker" else "on"
    return ms


def _box(org, w, h):
    return (org[0] - 4, org[1] - h - 4, org[0] + w + 4, org[1] + 4)


def _hit(a, b, pad=3):
    return not (a[2] + pad < b[0] or b[2] + pad < a[0] or a[3] + pad < b[1] or b[3] + pad < a[1])


def layout(ms, avoid, scale=None):
    """Flyout layout: thin leader from the hazard anchor up-and-right into open space on the
    right of the main camera view, with the yardage number at the far end. Bunker (upper) and
    water (lower) so the leaders do not cross. Labels stay clear of avoid boxes (pin marker)."""
    taken = list(avoid)
    # preferred end points (bx, by of label left-center-ish): bunker higher, water lower
    prefs = {"bunker": (700, 230), "water": (780, 390), "green_front": (800, 300)}  # more vertical separation
    order = {"bunker": 0, "water": 1, "green_front": 2}
    for m in sorted(ms, key=lambda m: order.get(m["key"], 9)):
        ax, ay = float(m["px"][0]), float(m["px"][1])
        w, h, w1 = label_size(m["label"])
        px, py = prefs.get(m["key"], (740, 300))
        best = None
        # search nearby so we clear pin/other labels and stay in the main view (<1280)
        for dy in range(-40, 80, 4):
            for dx in range(-40, 160, 8):
                ex, ey = px + dx, py + dy
                if not (560 <= ex <= 1180 and 160 <= ey <= 520):
                    continue
                # bunker end must be above water end so leaders don't cross
                if m["key"] == "water":
                    bunk = next((mm for mm in ms if mm["key"] == "bunker" and "end" in mm), None)
                    if bunk is not None and ey <= bunk["end"][1] + 40:
                        continue
                if m["key"] == "bunker":
                    wat = next((mm for mm in ms if mm["key"] == "water" and "end" in mm), None)
                    if wat is not None and ey >= wat["end"][1] - 40:
                        continue
                # label sits just past the end of the leader (to the right of the tip)
                org = (int(round(ex + 6)), int(round(ey + h / 2)))
                bb = (org[0] - 1, org[1] - h - 1, org[0] + w + 1, org[1] + 2)
                if any(_hit(bb, t, pad=4) for t in taken):
                    continue
                # leaders must not cross: check with already-placed flyouts
                cross = False
                for mm in ms:
                    if "end" not in mm or mm is m:
                        continue
                    if _segments_cross((ax, ay), (ex, ey), tuple(mm["px"]), tuple(mm["end"])):
                        cross = True; break
                if cross:
                    continue
                score = abs(ex - px) + abs(ey - py)
                if best is None or score < best[0]:
                    best = (score, ex, ey, org, bb)
        if best is None:
            ex, ey = px, py
            org = (int(round(ex + 6)), int(round(ey + h / 2)))
            bb = (org[0] - 1, org[1] - h - 1, org[0] + w + 1, org[1] + 2)
        else:
            _, ex, ey, org, bb = best
        m.update(end=(float(ex), float(ey)), org=org, box=bb, lead=0, dx=0, nudge_px=0, w1=w1,
                 flyout=True)
        taken.append(bb)
    return ms


def _segments_cross(a, b, c, d):
    def cross(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    d1 = cross(a, b, c); d2 = cross(a, b, d); d3 = cross(c, d, a); d4 = cross(c, d, b)
    return (d1 == 0 and d2 == 0) or (d1 * d2 < 0 and d3 * d4 < 0)



# Label styles (BGR). "A" is the shipped style; B/C kept for comparison renders (FT_YM_STYLE env).
# Bold flyout style (2026-11-06): larger numbers + strong outline for sky/glare readability.
STYLES = {
    "A": dict(color=(255, 255, 255), scale=0.95, y_scale=0.62, y_color=(220, 220, 220), halo_px=3, blur=1.4,
              halo_alpha=0.85, shadow=(1, 2), opacity=1.0),
    "B": dict(color=(0, 215, 255), scale=0.95, y_scale=0.62, y_color=(0, 180, 220), halo_px=3, blur=1.4,
              halo_alpha=0.85, shadow=(1, 2), opacity=1.0),  # track yellow alt
}
import os as _os
STYLE = STYLES[_os.environ.get("FT_YM_STYLE", "A")]
LABEL_SCALE = STYLE["scale"]
# Per-hazard accent: sand/tan for bunker, blue for water (line + ring)
HAZARD_COLOR = {
    "bunker": (31, 138, 255),    # line orange #FF8A1F
    "water":  (255, 155, 47),    # line blue   #2F9BFF
}
HAZARD_NUM = {
    "bunker": (96, 176, 255),    # number tint #FFB060 (lighter than line)
    "water":  (255, 192, 124),   # number tint #7CC0FF
}
HAZARD_NUM_Y = {
    "bunker": (80, 150, 220),    # dimmer 'y'
    "water":  (220, 170, 110),
}
LINE_CORE = (0, 215, 255)



def _split(label):
    return (label[:-1], label[-1]) if label.endswith("y") else (label, "")


def label_size(label, st=None):
    st = st or STYLE
    n, y = _split(label)
    (w1, h), _ = cv2.getTextSize(n, FONT, st["scale"], 1)
    (w2, _), _ = cv2.getTextSize(y, FONT, st["y_scale"], 1) if y else ((0, 0), 0)
    return w1 + 1 + w2, h, w1


def _blend(img, x0, y0, mask, color, alpha):
    h, w = mask.shape
    x1, y1 = min(img.shape[1], x0 + w), min(img.shape[0], y0 + h)
    if x0 < 0 or y0 < 0 or x1 <= x0 or y1 <= y0:
        return
    a = (mask[:y1 - y0, :x1 - x0].astype(np.float32) / 255.0 * alpha)[..., None]
    roi = img[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] = np.clip(roi * (1 - a) + np.array(color, np.float32) * a, 0, 255).astype(np.uint8)


def soft_label(img, label, org, st=None, color=None, y_color=None):
    """Larger number + smaller 'y' with strong dark halo. color/y_color override STYLE tints."""
    st = st or STYLE
    n, y = _split(label)
    w, h, w1 = label_size(label, st)
    pad = 10
    W_, H_ = w + 2 * pad, h + 2 * pad + 4
    tm = np.zeros((H_, W_), np.uint8); ym = np.zeros_like(tm)
    o = (pad, pad + h)
    cv2.putText(tm, n, o, FONT, st["scale"], 255, 2, cv2.LINE_AA)
    if y:
        cv2.putText(ym, y, (pad + w1 + 1, pad + h), FONT, st["y_scale"], 255, 1, cv2.LINE_AA)
    allm = np.maximum(tm, ym)
    k = 2 * st["halo_px"] + 1
    halo = cv2.dilate(allm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    halo = cv2.GaussianBlur(halo, (0, 0), st["blur"])
    sx, sy = st["shadow"]
    x0, y0 = org[0] - pad, org[1] - pad - h
    _blend(img, x0 + sx, y0 + sy, halo, (0, 0, 0), st["halo_alpha"])
    _blend(img, x0, y0, tm, color if color is not None else st["color"], st["opacity"])
    _blend(img, x0, y0, ym, y_color if y_color is not None else st["y_color"], st["opacity"] * 0.9)


def _bold_line(img, a, b, core=LINE_CORE, outline=BLACK, thick=1, outline_w=1):
    """Thin bright core (~2 px) with a thin dark outline so the leader still reads on sky/trees."""
    cv2.line(img, tuple(a), tuple(b), outline, thick + 2 * outline_w, cv2.LINE_AA)
    cv2.line(img, tuple(a), tuple(b), core, thick, cv2.LINE_AA)


def _anchor_marker(img, xy, key):
    """Filled dot + colored ring at the hazard tip (~half prior size; min 1 px)."""
    x, y = int(xy[0]), int(xy[1])
    accent = HAZARD_COLOR.get(key, WHITE)
    # cross tick ~half of prior +/-8 / thick 3
    cv2.line(img, (x - 4, y), (x + 4, y), BLACK, 2, cv2.LINE_AA)
    cv2.line(img, (x - 4, y), (x + 4, y), accent, 1, cv2.LINE_AA)
    # prior radii 6/5/3/1 -> ~3/2/1/1 (keep min 1 px)
    cv2.circle(img, (x, y), 3, BLACK, -1, cv2.LINE_AA)
    cv2.circle(img, (x, y), 2, accent, -1, cv2.LINE_AA)
    cv2.circle(img, (x, y), 1, WHITE, -1, cv2.LINE_AA)


def draw(img, cam, terrain, ms, scale=None, alpha=1.0):
    """Bold flyout leaders + large outlined yardage labels. alpha fades the whole overlay (0..1)."""
    if alpha <= 0.01:
        return
    base = img if alpha >= 0.99 else img.copy()
    for m in ms:
        ax, ay = int(round(m["px"][0])), int(round(m["px"][1]))
        ex, ey = (int(round(m["end"][0])), int(round(m["end"][1]))) if m.get("end") else (ax, ay)
        accent = HAZARD_COLOR.get(m["key"], WHITE)
        _bold_line(base, (ax, ay), (ex, ey), core=accent, outline=BLACK, thick=1, outline_w=1)
        _anchor_marker(base, (ax, ay), m["key"])
        soft_label(base, m["label"], m["org"],
                   color=HAZARD_NUM.get(m["key"]), y_color=HAZARD_NUM_Y.get(m["key"]))
    if alpha < 0.99:
        cv2.addWeighted(base, alpha, img, 1 - alpha, 0, img)
    else:
        img[:] = base
