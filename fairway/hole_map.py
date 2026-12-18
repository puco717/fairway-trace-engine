"""TV-style hole overview map (illustrative, NOT imagery) drawn from a generic hole-data JSON
(data/holes/*.json, produced by tools/svg_to_hole.py), with the 3D sim's ground track drawn
across it in sync with the tracer.

Hole frame: yards, origin = tee marker, +y downrange (tee -> green centre), +x right.
World (sim) frame: metres, origin = tee ball, camera-aligned. The two are tied by ONE rigid
rotation: the sim-world bearing of the measured bunker centre (image pixel of the target,
mapped onto the slope terrain) is aligned with the map's tee -> front-bunker-centroid
bearing; scale is fixed (1 yd = 0.9144 m), no fitting to the ball."""
import json, math
import numpy as np
import cv2

FONT = cv2.FONT_HERSHEY_SIMPLEX
YD = 0.9144
# Fairway Trace palette (BGR). Overlay colours match renderer/run.py: track yellow, est. white.
PAL = dict(bg=(22, 22, 22), rough=(58, 112, 66), rough_dark=(44, 90, 52), fairway=(92, 170, 110),
           fringe=(84, 160, 96), green=(110, 205, 128), water=(196, 140, 64), water_edge=(235, 200, 140),
           sand=(170, 222, 240), sand_edge=(110, 160, 190), line=(48, 96, 56), tee=(120, 190, 130),
           text=(255, 255, 255), track=(0, 215, 255), est=(255, 255, 255), yard=(255, 255, 255))


def load(path):
    with open(path) as fh:
        return json.load(fh)


class HoleMap:
    def __init__(self, data, size=(400, 720), view=None, header_h=64, ss=4):
        self.d = data; self.W, self.H = size; self.hh = header_h; self.ss = ss
        pts = np.concatenate([np.array(f["pts"]) for f in data["features"] if f["closed"]] + [np.array([[0, -6.0]])])
        x0, x1 = (-60.0, 58.0) if view is None else view[0]
        y0, y1 = (-8.0, max(195.0, pts[:, 1].max() + 4)) if view is None else view[1]
        aw, ah = self.W - 20, self.H - self.hh - 20
        self.s = min(aw / (x1 - x0), ah / (y1 - y0))          # px per yard
        self.cx = 10 + (aw - self.s * (x1 - x0)) / 2 - self.s * x0
        self.cy = self.hh + 10 + (ah - self.s * (y1 - y0)) / 2 + self.s * y1
        self.view = ((x0, x1), (y0, y1))
        self.rot = 0.0          # world -> hole rotation (rad), set by align()
        self.base = self._render_base()

    # ---------- coordinates ----------
    def to_px(self, xy, ss=1):
        xy = np.atleast_2d(np.asarray(xy, float))
        return np.stack([(self.cx + self.s * xy[:, 0]) * ss, (self.cy - self.s * xy[:, 1]) * ss], 1)

    def feature(self, kind, i=0):
        fs = [f for f in self.d["features"] if f["kind"] == kind]
        return np.array(fs[i]["pts"]) if i < len(fs) else None

    def front_bunker(self):
        """Bunker whose centroid is nearest the tee->green line before the green."""
        bs = [np.array(f["pts"]) for f in self.d["features"] if f["kind"] == "bunker"]
        g = self.d["green_center"][1]
        return min(bs, key=lambda P: abs(P[:, 0].mean()) + (0 if P[:, 1].mean() < g else 1e3))

    def align(self, world_target_xy):
        """Rotate world so the measured bunker-centre bearing matches the map's."""
        fb = self.front_bunker(); c = fb.mean(0)
        self.rot = math.atan2(c[0], c[1]) - math.atan2(world_target_xy[0], world_target_xy[1])
        return math.degrees(self.rot)

    def world_to_hole(self, P):
        P = np.atleast_2d(np.asarray(P, float))[:, :2] / YD
        c, s = math.cos(self.rot), math.sin(self.rot)
        # bearing measured from +y toward +x: rotating by +rot adds rot to the bearing
        return np.stack([P[:, 0] * c + P[:, 1] * s, -P[:, 0] * s + P[:, 1] * c], 1)

    # ---------- base art ----------
    def _poly(self, img, P, color, ss, fill=True, edge=None, ew=1):
        q = np.round(self.to_px(P, ss)).astype(np.int32)
        if fill:
            cv2.fillPoly(img, [q], color, cv2.LINE_AA)
        if edge is not None:
            cv2.polylines(img, [q], True, edge, ew * ss, cv2.LINE_AA)

    def _render_base(self):
        ss = self.ss; W, H = self.W * ss, self.H * ss
        img = np.zeros((H, W, 3), np.uint8); img[:] = PAL["bg"]
        (x0, x1), (y0, y1) = self.view
        a = self.to_px([[x0, y1], [x1, y0]], ss).astype(int)
        # rough with soft vertical light gradient
        r = np.zeros((a[1, 1] - a[0, 1], a[1, 0] - a[0, 0], 3), np.float32)
        g = np.linspace(1.08, 0.88, r.shape[0])[:, None, None]
        r[:] = np.array(PAL["rough"], np.float32); r *= g
        img[a[0, 1]:a[1, 1], a[0, 0]:a[1, 0]] = np.clip(r, 0, 255).astype(np.uint8)
        # subtle mowing stripes across the corridor
        for k, yy in enumerate(np.arange(y0, y1, 12.0)):
            if k % 2:
                sl = self.to_px([[x0, yy + 12], [x1, yy]], ss).astype(int)
                over = img.copy()
                cv2.rectangle(over, tuple(sl[0]), tuple(sl[1]), PAL["rough_dark"], -1)
                img = cv2.addWeighted(over, 0.25, img, 0.75, 0)
        # tree-line / contour strokes from the source, as faint texture
        for f in self.d["features"]:
            if f["kind"].startswith("contour"):
                q = np.round(self.to_px(np.array(f["pts"]), ss)).astype(np.int32)
                cv2.polylines(img, [q], False, PAL["line"], ss, cv2.LINE_AA)
        # drop shadows for raised/hollow features
        sh = np.zeros(img.shape[:2], np.uint8)
        for f in self.d["features"]:
            if f["closed"]:
                q = np.round(self.to_px(np.array(f["pts"]), ss) + [2 * ss, 2 * ss]).astype(np.int32)
                cv2.fillPoly(sh, [q], 255, cv2.LINE_AA)
        sh = cv2.GaussianBlur(sh, (0, 0), 3 * ss).astype(np.float32)[..., None] / 255.0
        img = (img * (1 - 0.35 * sh)).astype(np.uint8)
        # tee box
        self._poly(img, np.array([[-4, -3], [4, -3], [4, 3], [-4, 3.0]]), PAL["tee"], ss, edge=(30, 60, 36))
        order = ["fairway", "water", "green", "bunker"]
        for kind in order:
            for f in self.d["features"]:
                if f["kind"] != kind:
                    continue
                P = np.array(f["pts"])
                if kind == "water":
                    self._poly(img, P, PAL["water"], ss, edge=PAL["water_edge"], ew=1)
                elif kind == "green":
                    q = np.round(self.to_px(P, ss)).astype(np.int32)
                    cv2.polylines(img, [q], True, PAL["fringe"], 5 * ss, cv2.LINE_AA)
                    self._poly(img, P, PAL["green"], ss)
                elif kind == "bunker":
                    self._poly(img, P, PAL["sand"], ss, edge=PAL["sand_edge"], ew=1)
                else:
                    self._poly(img, P, PAL["fairway"], ss)
        base = cv2.resize(img, (self.W, self.H), interpolation=cv2.INTER_AREA)
        self._labels(base)
        return base

    def _text(self, img, s, org, scale=0.4, color=None, thick=1):
        # dilated-mask outline (same idea as scoreboard.outlined_text) — no Hershey thickness drift
        from .scoreboard import outlined_text
        color = PAL["text"] if color is None else color
        outlined_text(img, s, org, scale, color, thick, outline=max(1, thick + 1))

    def _labels(self, img):
        d = self.d
        # pin + flag
        g = self.to_px(d["green_center"])[0].astype(int)
        cv2.line(img, tuple(g), (g[0], g[1] - 16), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.fillPoly(img, [np.array([[g[0], g[1] - 16], [g[0] + 9, g[1] - 13], [g[0], g[1] - 10]])], (0, 0, 230), cv2.LINE_AA)
        cv2.circle(img, tuple(g), 2, (255, 255, 255), -1, cv2.LINE_AA)
        # yardage dots from the data (tee yards), to the side of each point
        for dot in d.get("yardage_dots", []):
            p = self.to_px(dot["xy"])[0].astype(int)
            cv2.circle(img, tuple(p), 2, (255, 255, 255), -1, cv2.LINE_AA)
            right = dot["xy"][0] >= -5
            off = (6, 4) if right else (-26, 4)
            self._text(img, "%d" % dot["from_tee_yd"], (p[0] + off[0], p[1] + off[1]), 0.36)
        # header
        cv2.rectangle(img, (0, 0), (self.W, self.hh), (0, 0, 0), -1)
        inset = self.W < 320
        self._text(img, "HOLE %d  PAR %d" % (d["hole"], d["par"]), (8, 20 if inset else 26),
                   0.45 if inset else 0.62, thick=1 if inset else 2)
        if inset:
            sub = "%d yd  down %d ft" % (round(d["tee_to_green_yd"]), -d["elevation_change_ft"]) if d.get("elevation_change_ft") else "%d yd" % round(d["tee_to_green_yd"])
            self._text(img, sub, (8, 40), 0.32)
        else:
            sub = "%s  -  %d yd tee to green%s" % (d.get("course", ""), round(d["tee_to_green_yd"]),
                                                  ("  -  down %d ft" % -d["elevation_change_ft"]) if d.get("elevation_change_ft") else "")
            self._text(img, sub, (12, 48), 0.36)
        foot = "illustrative map" if inset else "illustrative map (ariad.golf geometry)"
        cv2.putText(img, foot, (8 if inset else 12, self.H - 6), FONT, 0.28 if inset else 0.3, (170, 170, 170), 1, cv2.LINE_AA)

    # ---------- dynamic layer ----------
    def draw_flight(self, img, hole_xy, n_tracked, current=True, dash=(6, 5)):
        P = self.to_px(hole_xy)
        if len(P) >= 2:
            t = P[:max(2, n_tracked)]
            cv2.polylines(img, [np.round(t).astype(np.int32)], False, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.polylines(img, [np.round(t).astype(np.int32)], False, PAL["track"], 2, cv2.LINE_AA)
            e = P[max(0, n_tracked - 1):]
            if len(e) >= 2:            # dashed, by arc length
                seg = np.hypot(*np.diff(e, axis=0).T); s = np.concatenate([[0], np.cumsum(seg)])
                on = (s % sum(dash)) < dash[0]
                for i in range(len(e) - 1):
                    if on[i]:
                        cv2.line(img, tuple(np.round(e[i]).astype(int)), tuple(np.round(e[i + 1]).astype(int)), PAL["est"], 2, cv2.LINE_AA)
        if current and len(P):
            c = tuple(np.round(P[-1]).astype(int))
            cv2.circle(img, c, 4, (0, 0, 0), -1, cv2.LINE_AA); cv2.circle(img, c, 3, (255, 255, 255), -1, cv2.LINE_AA)

    def draw_landing(self, img, hole_xy, state=None, splash_t=None, carry_yd=None):
        c = self.to_px(hole_xy)[0]; ci = tuple(np.round(c).astype(int))
        if splash_t is not None and 0 <= splash_t <= 0.7:
            rng = np.random.default_rng(11)
            ang = rng.uniform(0, 2 * math.pi, 18); rad = rng.uniform(0.4, 1.0, 18) * (3 + 14 * splash_t)
            for a_, r_ in zip(ang, rad):
                p = (int(c[0] + r_ * math.cos(a_)), int(c[1] + 0.6 * r_ * math.sin(a_)))
                cv2.circle(img, p, 1, PAL["sand"], -1, cv2.LINE_AA)
        cv2.circle(img, ci, 6, (0, 0, 0), 2, cv2.LINE_AA); cv2.circle(img, ci, 6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(img, ci, 2, (255, 255, 255), -1, cv2.LINE_AA)
        if state:
            txt = state
            (tw, th), _ = cv2.getTextSize(txt, FONT, 0.42, 1)
            org = (min(self.W - tw - 8, ci[0] + 12), ci[1] + 4)
            cv2.rectangle(img, (org[0] - 4, org[1] - th - 5), (org[0] + tw + 4, org[1] + 5), (0, 0, 0), -1)
            cv2.putText(img, txt, org, FONT, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        if carry_yd is not None:
            self._text(img, "CARRY %.0f YD" % carry_yd, (12, self.hh + 22), 0.5, thick=1)

    def contains(self, kind_poly, hole_xy):
        from .hazards import point_in_polygon
        return point_in_polygon(hole_xy, kind_poly)


def composite_inset(frame, panel, org, alpha=0.88, pad=6, radius=12):
    """Blend a map panel into the camera frame as a broadcast-style inset with a dark translucent
    backing and soft rounded edge. org = top-left of the panel inside the frame."""
    x, y = org; h, w = panel.shape[:2]
    H, W = frame.shape[:2]
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    # dark backing
    over = frame.copy()
    cv2.rectangle(over, (x0, y0), (x1 - 1, y1 - 1), (12, 12, 12), -1)
    # soft rounded mask for the panel
    mask = np.zeros((h, w), np.uint8)
    cv2.rectangle(mask, (radius, 0), (w - radius - 1, h - 1), 255, -1)
    cv2.rectangle(mask, (0, radius), (w - 1, h - radius - 1), 255, -1)
    cv2.circle(mask, (radius, radius), radius, 255, -1, cv2.LINE_AA)
    cv2.circle(mask, (w - radius - 1, radius), radius, 255, -1, cv2.LINE_AA)
    cv2.circle(mask, (radius, h - radius - 1), radius, 255, -1, cv2.LINE_AA)
    cv2.circle(mask, (w - radius - 1, h - radius - 1), radius, 255, -1, cv2.LINE_AA)
    a = (mask.astype(np.float32) / 255.0 * alpha)[..., None]
    # first blend the dark pad
    cv2.addWeighted(over, 0.75, frame, 0.25, 0, frame)
    # then the panel itself
    roi = frame[y:y + h, x:x + w].astype(np.float32)
    frame[y:y + h, x:x + w] = np.clip(roi * (1 - a) + panel.astype(np.float32) * a, 0, 255).astype(np.uint8)
    # thin light border
    cv2.rectangle(frame, (x0, y0), (x1 - 1, y1 - 1), (80, 80, 80), 1, cv2.LINE_AA)
    return (x0, y0, x1, y1)
