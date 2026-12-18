"""Broadcast-style score bug for the camera view (top-left), driven by a round state.

All defaults are PLACEHOLDERS (no real round score is known): running score 'E' through
10 holes, shot 1 on hole 11 counted at impact. The hole is never auto-scored here: after
the landing the ball lies in the bunker, so the hole is not finished."""
from dataclasses import dataclass
import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
TRACK = (0, 215, 255)        # track yellow (BGR)
PANEL = (22, 22, 22)         # map panel background
BAR = (0, 0, 0)
WHITE = (255, 255, 255)
GREY = (120, 120, 120)


@dataclass
class RoundState:
    hole: int = 11
    par: int = 3
    tee: str = "Blue"
    card_yd: int = 165
    carry_yd: float = 148.0
    player: str = "PLAYER"          # placeholder
    to_par: int = 0                 # running score vs par BEFORE this hole (placeholder: E)
    thru: int = 10                  # holes completed (placeholder)
    strokes_before: int = 0         # strokes already taken on this hole before the clip
    club: str = ""                   # e.g. "7 IRON"; empty = not shown
    drive_yd: float = None           # tee-shot distance (yd); None = unknown / hide
    to_hole_yd: float = None         # remaining to pin after tee shot (yd)
    drive_source: str = ""           # "tracker" | "manual" | ""
    placeholder: bool = True


def fmt_to_par(v):
    return "E" if v == 0 else ("%+d" % v)


def outlined_text(img, s, org, scale, color, thick=1, outline=2):
    """Text with a black outline that stays aligned (Hershey glyph advance grows with thickness,
    so a thicker outline pass drifts right; dilate a mask of the thin text instead)."""
    (w, h), base = cv2.getTextSize(s, FONT, scale, thick)
    x, y = org; p = outline + 2
    x0, y0 = max(0, x - p), max(0, y - h - p); x1, y1 = min(img.shape[1], x + w + p), min(img.shape[0], y + base + p)
    if x1 <= x0 or y1 <= y0:
        return
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.putText(m, s, (x - x0, y - y0), FONT, scale, 255, thick, cv2.LINE_AA)
    o = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * outline + 1, 2 * outline + 1)))
    roi = img[y0:y1, x0:x1].astype(np.float32)
    roi *= (1 - o[..., None] / 255.0)
    roi += (m[..., None] / 255.0) * np.array(color, np.float32)
    img[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)


def _txt(img, s, org, scale, color, thick=1):
    outlined_text(img, s, org, scale, color, thick)


def _ctext(img, s, box, scale, color, thick=1, outline=True):
    (w, h), _ = cv2.getTextSize(s, FONT, scale, thick)
    x0, y0, x1, y1 = box
    org = (x0 + (x1 - x0 - w) // 2, y0 + (y1 - y0 + h) // 2)
    if outline:
        _txt(img, s, org, scale, color, thick)
    else:
        cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def strokes_at(rs, t_frame, impact_frame):
    """Shot count on this hole at a frame: +1 at impact. Not auto-finished."""
    return rs.strokes_before + (1 if t_frame >= impact_frame else 0)


def lie_label(hazard_name, lie):
    """Same wording as the former in-scene label (hazards.draw_lie): 'IN BUNKER - buried lie'."""
    if not lie:
        return None
    kind = (hazard_name or "BUNKER").upper()
    if "BUNKER" in kind:
        kind = "BUNKER"
    return "IN %s - %s" % (kind, lie)


def drive_row_visible(rs, strokes, ball_landed):
    """Broadcast 'DRIVE / TO HOLE' row: never on par 3; only after the tee shot has rested
    (or on later shots once strokes_before >= 1). Requires both yardage values."""
    if int(getattr(rs, "par", 3) or 3) == 3:
        return False
    if rs.drive_yd is None or rs.to_hole_yd is None:
        return False
    if rs.strokes_before >= 1:
        return True
    return bool(ball_landed) and int(strokes) >= 1


def drive_row_text(rs):
    """'DRIVE: 301 YDS   TO HOLE: 127 YDS' (broadcast style)."""
    return "DRIVE: %.0f YDS    TO HOLE: %.0f YDS" % (float(rs.drive_yd), float(rs.to_hole_yd))


def draw(img, rs, strokes, org=(16, 14), show_carry=True, lie_read=None, ball_landed=None):
    """show_carry=False before the ball has landed: row 3 reads only '<card> YD <TEE>'.
    After landing, lie_read (e.g. 'IN BUNKER - buried lie' from hazards.evaluate) is drawn as
    an extra strip under the bug; before landing the bug is unchanged.
    On par 4/5 after the tee shot rests, a DRIVE / TO HOLE row is inserted under row 3
    (never on par 3). ball_landed defaults to show_carry when omitted."""
    if ball_landed is None:
        ball_landed = show_carry
    x, y = org
    hb = 56                               # hole-number box (square)
    nw, sw = 200, 56                      # name bar, score box
    r1 = 32                               # first-row height
    row3_h = 26
    show_drive = drive_row_visible(rs, strokes, ball_landed)
    drive_h = 24 if show_drive else 0
    lie_h = 26 if lie_read else 0
    total_h = hb + row3_h + drive_h + lie_h
    bug_w = hb + nw + sw + 4
    over = img.copy()
    cv2.rectangle(over, (x, y), (x + bug_w, y + total_h), PANEL, -1)
    cv2.addWeighted(over, 0.75, img, 0.25, 0, img)
    # hole number box: track yellow, black number
    cv2.rectangle(img, (x, y), (x + hb, y + hb), TRACK, -1)
    cv2.rectangle(img, (x, y), (x + hb, y + hb), BAR, 2)
    _ctext(img, str(rs.hole), (x, y, x + hb, y + hb), 1.2, BAR, 3, outline=False)
    # name bar + running score
    nx = x + hb + 2
    cv2.rectangle(img, (nx, y), (nx + nw, y + r1), BAR, -1)
    _ctext(img, rs.player, (nx, y, nx + nw, y + r1), 0.6, WHITE, 1)
    sx = nx + nw + 2
    cv2.rectangle(img, (sx, y), (sx + sw, y + r1), WHITE, -1)
    _ctext(img, fmt_to_par(rs.to_par), (sx, y, sx + sw, y + r1), 0.7, BAR, 2, outline=False)
    # row 2: PAR | shot dots | THRU
    y2 = y + r1 + 2
    cv2.rectangle(img, (nx, y2), (nx + 62, y + hb), BAR, -1)
    _ctext(img, "PAR %d" % rs.par, (nx, y2, nx + 62, y + hb), 0.45, WHITE, 1)
    n = max(rs.par, strokes)
    for i in range(n):
        cx = nx + 80 + i * 20; cy = (y2 + y + hb) // 2
        cv2.circle(img, (cx, cy), 7, BAR, -1, cv2.LINE_AA)
        if i < strokes:
            cv2.circle(img, (cx, cy), 6, TRACK, -1, cv2.LINE_AA)
        else:
            cv2.circle(img, (cx, cy), 6, GREY, 1, cv2.LINE_AA)
    _ctext(img, "THRU %d" % rs.thru, (sx - 6, y2, sx + sw, y + hb), 0.4, WHITE, 1)
    # row 3: yardage / tee / carry (info carried over from the old header line)
    parts = ["%d YD %s" % (rs.card_yd, rs.tee.upper())]
    if getattr(rs, "club", ""):
        parts.append(rs.club)
    if show_carry:
        parts.append("%.0f YD CARRY" % rs.carry_yd)
    line = "  -  ".join(parts)
    _txt(img, line, (x + 4, y + hb + 19), 0.45, WHITE, 1)
    y_next = y + hb + row3_h
    if show_drive:
        # white strip under row 3 (Masters / PGA style DRIVE + TO HOLE)
        cv2.rectangle(img, (x, y_next), (x + bug_w, y_next + drive_h - 2), WHITE, -1)
        cv2.rectangle(img, (x, y_next), (x + bug_w, y_next + drive_h - 2), BAR, 1)
        drv = drive_row_text(rs)
        # dark text on white, single pass (no outline) to avoid ghost glyphs
        (tw, th), _ = cv2.getTextSize(drv, FONT, 0.42, 1)
        cv2.putText(img, drv, (x + 8, y_next + (drive_h + th) // 2 - 2), FONT, 0.42, BAR, 1, cv2.LINE_AA)
        y_next += drive_h
    if lie_read:
        # strip under the bug, same black bar + white text as the former floating label
        cv2.rectangle(img, (x, y_next), (x + bug_w, y_next + lie_h - 2), BAR, -1)
        cv2.rectangle(img, (x, y_next), (x + 4, y_next + lie_h - 2), TRACK, -1)   # yellow accent rail
        _txt(img, lie_read, (x + 12, y_next + 17), 0.48, WHITE, 1)
    return img
