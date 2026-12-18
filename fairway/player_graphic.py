"""Broadcast-style player info graphic (name + handicap), scoreboard-compatible.

Drawn top-left when a face is recognized. Unknown faces draw nothing.
Uses the same Hershey outline style / panel colours as fairway.scoreboard.
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from fairway.scoreboard import FONT, PANEL, BAR, WHITE, TRACK, outlined_text


def fmt_handicap(hcp: Optional[float]) -> Optional[str]:
    if hcp is None:
        return None
    v = float(hcp)
    if abs(v - round(v)) < 1e-6:
        return "HCP %d" % int(round(v))
    return "HCP %.1f" % v


def draw(img, name: str, handicap: Optional[float] = None, org=(16, 14),
         player_num: Optional[int] = None):
    """Compact player chip: yellow index (optional) + name bar + optional HCP.

    Returns the axis-aligned box drawn (x0,y0,x1,y1), or None if name empty.
    """
    if not name:
        return None
    x, y = org
    label = str(name).upper().strip()
    hcp = fmt_handicap(handicap)
    hb = 40
    name_w = max(160, cv2.getTextSize(label, FONT, 0.65, 1)[0][0] + 24)
    hcp_w = 0
    if hcp:
        hcp_w = cv2.getTextSize(hcp, FONT, 0.5, 1)[0][0] + 16
    total_w = (hb + 2 if player_num is not None else 0) + name_w + (hcp_w + 2 if hcp else 0)
    total_h = hb
    over = img.copy()
    cv2.rectangle(over, (x, y), (x + total_w, y + total_h), PANEL, -1)
    cv2.addWeighted(over, 0.75, img, 0.25, 0, img)
    cx = x
    if player_num is not None:
        cv2.rectangle(img, (cx, y), (cx + hb, y + hb), TRACK, -1)
        cv2.rectangle(img, (cx, y), (cx + hb, y + hb), BAR, 2)
        s = str(int(player_num))
        (tw, th), _ = cv2.getTextSize(s, FONT, 1.0, 2)
        cv2.putText(img, s, (cx + (hb - tw) // 2, y + (hb + th) // 2),
                    FONT, 1.0, BAR, 2, cv2.LINE_AA)
        cx += hb + 2
    cv2.rectangle(img, (cx, y), (cx + name_w, y + hb), BAR, -1)
    (tw, th), _ = cv2.getTextSize(label, FONT, 0.65, 1)
    outlined_text(img, label, (cx + 12, y + (hb + th) // 2), 0.65, WHITE, 1)
    cx += name_w
    if hcp:
        cv2.rectangle(img, (cx + 2, y), (cx + 2 + hcp_w, y + hb), WHITE, -1)
        (tw, th), _ = cv2.getTextSize(hcp, FONT, 0.5, 1)
        cv2.putText(img, hcp, (cx + 2 + (hcp_w - tw) // 2, y + (hb + th) // 2),
                    FONT, 0.5, BAR, 1, cv2.LINE_AA)
    return (x, y, x + total_w, y + total_h)


def draw_face_box(img, xyxy, color=(0, 215, 255), label: Optional[str] = None):
    """Optional thin recognition box; used in debug overlays only."""
    if not xyxy:
        return
    x0, y0, x1, y1 = [int(v) for v in xyxy]
    cv2.rectangle(img, (x0, y0), (x1, y1), color, 2, cv2.LINE_AA)
    if label:
        outlined_text(img, label, (x0, max(16, y0 - 8)), 0.5, color, 1)
