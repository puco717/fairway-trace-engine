"""Extract the Shot Tracer app's red tracer line from its rendered video (analysis only)."""
import cv2
import numpy as np


def red_mask(bgr):
    h = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return (((h[..., 0] < 8) | (h[..., 0] > 172)) & (h[..., 1] > 150) & (h[..., 2] > 120)).astype(np.uint8)


def read_gray_small(path, size=(160, 90)):
    cap = cv2.VideoCapture(path); out = []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        out.append(im)
    return out


def frame_offset(ref_gray, st_frames, impact_ref=None):
    """Offset (ref_frame = st_frame + offset) by best global grey match on the first 40 frames."""
    R = np.array([cv2.resize(g, (160, 90)).astype(np.float32) for g in ref_gray])
    offs = []
    for i in range(0, 40, 4):
        s = cv2.resize(cv2.cvtColor(st_frames[i], cv2.COLOR_BGR2GRAY), (160, 90)).astype(np.float32)
        d = np.abs(R - s).mean((1, 2))
        offs.append(int(np.argmin(d)) - i)
    off = int(np.median(offs))
    return off, offs


def extract(st_frames, offset):
    """Returns (final_frame_index, polyline_asc, polyline_desc, tips) where tips are the
    time-stamped growth points of the line, in REFERENCE frame numbers."""
    counts = np.array([red_mask(f).sum() for f in st_frames])
    stable = np.where(counts > 0.9 * counts.max())[0]
    # last frame of the first stable run (before the phone moves)
    run_end = stable[0]
    for k in stable[1:]:
        if k != run_end + 1:
            break
        run_end = k
    final = int(run_end) - 2
    m = red_mask(st_frames[final])
    asc, desc = [], []
    for y in range(m.shape[0]):
        xs = np.nonzero(m[y])[0]
        if len(xs) == 0:
            continue
        runs = np.split(xs, np.where(np.diff(xs) > 2)[0] + 1)
        cs = [r.mean() for r in runs if len(r) >= 1]
        if not cs:
            continue
        asc.append((cs[0], y))
        if len(cs) >= 2:
            desc.append((cs[-1], y))
    # descending branch: continuous, x non-decreasing with y; stop at the first jump
    clean = []
    for x, y in desc:
        if clean and (abs(x - clean[-1][0]) > 12 or y - clean[-1][1] > 12):
            break
        clean.append((x, y))
    desc = clean
    tips, prev = [], None
    for i, f in enumerate(st_frames[:final + 1]):
        mk = red_mask(f)
        if prev is not None:
            new = mk & (1 - cv2.dilate(prev, np.ones((5, 5), np.uint8)))
            ys, xs = np.nonzero(new)
            if 3 < len(xs) < 4000 and ys.max() - ys.min() < 60:
                tips.append((i + offset, float(xs.mean()), float(ys.mean())))
        prev = mk
    # keep the monotone growth sequence (drop late re-render noise)
    tips = np.array(tips)
    keep, last_desc_y = [], -1
    for tp in tips:
        if tp[0] > offset + 90 and keep and tp[2] < last_desc_y:
            continue
        if keep and tp[0] - keep[-1][0] > 20 and tp[0] > 300:
            continue
        keep.append(tp)
        if tp[0] > offset + 90:
            last_desc_y = tp[2]
    return final, np.array(asc), np.array(desc), np.array(keep)
