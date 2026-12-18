"""Drawing helpers: solid tracer for tracked frames, dashed/faded for estimated frames."""
import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX


def put_label(img, parts, org, scale=0.8, color=(255, 255, 255), thick=2):
    """Draw text parts joined by a drawn middle dot (OpenCV fonts lack U+00B7)."""
    x, y = org
    for i, p in enumerate(parts):
        for c, t in (((0, 0, 0), thick + 3), (color, thick)):
            cv2.putText(img, p, (x, y), FONT, scale, c, t, cv2.LINE_AA)
        (w, h), _ = cv2.getTextSize(p, FONT, scale, thick)
        x += w
        if i < len(parts) - 1:
            cx = x + int(12 * scale)
            cv2.circle(img, (cx, y - int(h * 0.45)), max(2, int(4 * scale)), (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(img, (cx, y - int(h * 0.45)), max(1, int(3 * scale)), color, -1, cv2.LINE_AA)
            x += int(24 * scale)


def _ok(p, W, H, m=2000):
    return np.isfinite(p).all() and -m < p[0] < W + m and -m < p[1] < H + m


def polyline(img, pts, color, thick, aa=True):
    pts = [p for p in pts if _ok(p, img.shape[1], img.shape[0])]
    if len(pts) >= 2:
        cv2.polylines(img, [np.round(np.array(pts)).astype(np.int32)], False, color, thick, cv2.LINE_AA)


def dashed(img, pts, color, thick, dash=14, gap=10, alpha=0.65):
    over = img.copy()
    pts = [np.asarray(p, float) for p in pts if _ok(p, img.shape[1], img.shape[0])]
    acc, on = 0.0, True
    for a, b in zip(pts[:-1], pts[1:]):
        seg = np.linalg.norm(b - a)
        s = 0.0
        while s < seg:
            step = min((dash if on else gap) - acc, seg - s)
            p0 = a + (b - a) * (s / seg); p1 = a + (b - a) * ((s + step) / seg)
            if on:
                cv2.line(over, tuple(np.round(p0).astype(int)), tuple(np.round(p1).astype(int)), color, thick, cv2.LINE_AA)
            s += step; acc += step
            if acc >= (dash if on else gap) - 1e-6:
                acc, on = 0.0, not on
    cv2.addWeighted(over, alpha, img, 1 - alpha, 0, img)


def legend(img, items, org=(20, 120), scale=0.6):
    x, y = org
    pad = 8
    h = 26 * len(items) + pad
    w = 30 + max(cv2.getTextSize(t, FONT, scale, 1)[0][0] for t, _, _ in items) + 2 * pad
    over = img.copy()
    cv2.rectangle(over, (x - pad, y - 20), (x - pad + w, y - 20 + h), (0, 0, 0), -1)
    cv2.addWeighted(over, 0.55, img, 0.45, 0, img)
    for i, (t, col, style) in enumerate(items):
        yy = y + 26 * i
        if style == "dash":
            dashed(img, [(x, yy - 5), (x + 26, yy - 5)], col, 3, dash=6, gap=4, alpha=1.0)
        elif style == "dot":
            cv2.circle(img, (x + 13, yy - 5), 5, col, -1, cv2.LINE_AA)
        elif style == "x":
            cv2.drawMarker(img, (x + 13, yy - 5), col, cv2.MARKER_TILTED_CROSS, 14, 2)
        else:
            cv2.line(img, (x, yy - 5), (x + 26, yy - 5), col, 3, cv2.LINE_AA)
        cv2.putText(img, t, (x + 34, yy), FONT, scale, (255, 255, 255), 1, cv2.LINE_AA)
