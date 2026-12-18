"""Camera pitch/roll from scene verticals (tree trunks, house walls) above the fairway.

Vertical-edge orientation is measured per column band from Sobel gradients (strongest 10 %
of edges whose normal is within 10 deg of horizontal, rows 140-330, golfer columns masked).
For a pinhole camera a world vertical at normalised image x leans by roughly
    lean(x) = -roll + atan(xn * tan(pitch))      (+ = top to the right)
so a column-varying lean measures pitch (keystone) and the mean measures roll."""
import math
import numpy as np
import cv2


def measure_leans(img_bgr, rows=(140, 330), mask_cols=(270, 600), bands=8):
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(float)
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    W = g.shape[1]; out = []
    for b in range(bands):
        x0, x1 = int(b * W / bands), int((b + 1) * W / bands)
        cols = [c for c in range(x0, x1) if not (mask_cols[0] <= c < mask_cols[1])]
        if len(cols) < 40:
            continue
        sl = (slice(*rows), cols)
        GX, GY = gx[sl], gy[sl]; M = np.hypot(GX, GY)
        th = (np.degrees(np.arctan2(GY, GX)) + 90) % 180 - 90     # 0 = vertical edge, - = top left
        k = (M > np.percentile(M, 90)) & (np.abs(th) < 10)
        if k.sum() < 100:
            continue
        out.append((float(np.mean(cols)), float(np.median(th[k])), int(k.sum())))
    return out


def fit_pitch_roll(leans, W, f):
    """Least squares for (pitch, roll) in degrees; returns estimates and residual rms."""
    x = np.array([(c - W / 2) / f for c, _, _ in leans]); y = np.array([l for _, l, _ in leans])
    A = np.stack([x, -np.ones_like(x)], 1)          # lean ~ xn*pitch - roll (small angles)
    sol, *_ = np.linalg.lstsq(A, np.radians(y), rcond=None)
    res = np.degrees(A @ sol) - y
    # 1-sigma from residual scatter
    s2 = (res @ res) / max(1, len(y) - 2); cov = s2 * np.linalg.inv(A.T @ A)
    return dict(pitch_deg=float(np.degrees(sol[0])), roll_deg=float(np.degrees(sol[1])),
                pitch_sd_deg=float(math.sqrt(cov[0, 0])), roll_sd_deg=float(math.sqrt(cov[1, 1])),
                rms_deg=float(np.sqrt((res ** 2).mean())), bands=leans)
