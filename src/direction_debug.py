"""
Shows how src/source_direction.py read each source, for the Pipeline tab and the docs.

For one source: four small pictures (the symbol in the drawing, turned upright, the pen
strokes with the circle found, and the marks found inside: + crossing, - stroke or arrow)
and the votes as data. The page draws the text, so it uses the app's font and theme.
Only drawing here: the answers come from the same functions read_direction uses.
"""
from collections import Counter

import cv2
import numpy as np

from .source_direction import (
    BATTERY_MIN_VOTES,
    MIN_VOTES,
    SIZE,
    _arrow_parts,
    _ink,
    _plate_side,
    _sign_parts,
    _wave,
    battery_cleanings,
    cleanings,
)

PANEL = (12, 12, 12)
GREEN = (0, 255, 127)
ORANGE = (255, 170, 60)
VIOLET = (190, 140, 255)
CYAN = (107, 199, 255)
PANELS = ("drawing", "upright", "strokes", "marks")


def _fit(img, side=SIZE):
    """Scales an RGB image into a side x side square on the panel colour."""
    h, w = img.shape[:2]
    k = side / max(h, w)
    small = cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
    out = np.full((side, side, 3), PANEL, np.uint8)
    y, x = (side - small.shape[0]) // 2, (side - small.shape[1]) // 2
    out[y:y + small.shape[0], x:x + small.shape[1]] = small
    return out


def _in_drawing(image_rgb, box, first, second):
    """The symbol with some of the drawing around it, its box, and where each wire meets it."""
    x0, y0, x1, y1 = box
    H, W = image_rgb.shape[:2]
    side = int(min(2.2 * max(x1 - x0, y1 - y0), W, H))  # a square, moved inside the image
    cx0 = int(min(max(0, (x0 + x1 - side) / 2), W - side))
    cy0 = int(min(max(0, (y0 + y1 - side) / 2), H - side))
    cx1, cy1 = cx0 + side, cy0 + side
    crop = np.ascontiguousarray(image_rgb[cy0:cy1, cx0:cx1])
    t = max(2, round(max(crop.shape[:2]) / 120))
    cv2.rectangle(crop, (int(x0 - cx0), int(y0 - cy0)), (int(x1 - cx0), int(y1 - cy0)), (0, 168, 84), t)
    for (px, py), color in ((first, CYAN), (second, ORANGE)):
        cv2.circle(crop, (int(px - cx0), int(py - cy0)), 3 * t, color, -1)
    return _fit(crop)


def _paint(base, mask, color, grow=0):
    if mask is None or not np.any(mask):
        return
    mask = mask.astype(np.uint8)
    if grow:
        mask = cv2.dilate(mask, np.ones((grow, grow), np.uint8))
    base[mask > 0] = color


def _pick(found, winner, key):
    for i, f in enumerate(found):
        if winner and f[key] == winner:
            return i
    return 0


def _winner(votes):
    top, bottom = votes["top"], votes["bottom"]
    if max(top, bottom) < MIN_VOTES or max(top, bottom) < 2.5 * min(top, bottom):
        return None
    return "top" if top > bottom else "bottom"


def source_panels(image_rgb, gray_symbol, box, first, second, cls, nodes):
    """
    The pictures and the votes for one source. image_rgb is the drawing, box and the wire
    ends are in its pixels, gray_symbol is what upright() returned, nodes are the node ids
    of the top and the bottom wire. Returns (pictures by name, data for the page).
    """
    found = []
    for mask, disc, cbox, inner, marks in cleanings(gray_symbol):
        sign, cross, minus = _sign_parts(marks, cbox, inner)
        arrow, stroke = _arrow_parts(marks, cbox)
        found.append(dict(mask=mask, disc=disc, box=cbox, inner=inner, marks=marks, sign=sign, cross=cross,
                          minus=minus, arrow=arrow, stroke=stroke, wave=_wave(marks, cbox, inner)))
    sign_votes = Counter(f["sign"] for f in found)
    arrow_votes = Counter(f["arrow"] for f in found)
    waves = sum(f["wave"] for f in found)
    sign, arrow = _winner(sign_votes), _winner(arrow_votes)
    sine = waves >= MIN_VOTES

    up = cv2.resize(gray_symbol, (SIZE, SIZE), interpolation=cv2.INTER_AREA if gray_symbol.shape[0] > SIZE else cv2.INTER_CUBIC)
    upright_panel = cv2.cvtColor(up, cv2.COLOR_GRAY2RGB)
    cv2.line(upright_panel, (SIZE // 2 - 12, 3), (SIZE // 2 + 12, 3), CYAN, 4)
    cv2.line(upright_panel, (SIZE // 2 - 12, SIZE - 4), (SIZE // 2 + 12, SIZE - 4), ORANGE, 4)

    strokes = np.full((SIZE, SIZE, 3), PANEL, np.uint8)
    marks_panel = np.full((SIZE, SIZE, 3), PANEL, np.uint8)
    shown = None
    if found:
        current = "current" in (cls or "")
        by_arrow = arrow and (sine or not sign or current or arrow_votes[arrow] > sign_votes[sign])
        shown = "arrow" if by_arrow else "plus"
        f = found[_pick(found, arrow if by_arrow else sign, "arrow" if by_arrow else "sign")]
        _paint(strokes, f["mask"], (170, 170, 170))
        contours, _ = cv2.findContours(f["disc"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(strokes, contours, -1, CYAN, 2)
        _paint(marks_panel, f["marks"], (120, 120, 120))
        if by_arrow:
            _paint(marks_panel, f["stroke"], VIOLET)
        else:
            _paint(marks_panel, f["minus"], ORANGE, 3)
            _paint(marks_panel, f["cross"], GREEN, 3)
        x, y, w, h = f["box"]
        for xx in range(x, x + w, 8):  # the line between the two halves
            cv2.line(marks_panel, (xx, y + h // 2), (min(xx + 4, x + w), y + h // 2), (90, 90, 90), 1)
    else:
        _paint(strokes, _ink(up, 15, 0.7), (170, 170, 170))

    def node(side):
        return None if side is None else nodes[0] if side == "top" else nodes[1]

    data = {
        "class": cls,
        "nodes": {"top": nodes[0], "bottom": nodes[1]},
        "circle": bool(found),
        "cleanings": len(found),
        "needed": MIN_VOTES,
        "votes": {
            "plus": {"top": sign_votes["top"], "bottom": sign_votes["bottom"]},
            "arrow": {"top": arrow_votes["top"], "bottom": arrow_votes["bottom"]},
            "sine": waves,
        },
        "sine": sine,
        # Both readings are kept: the values step says whether it's a voltage or a current source.
        "plus_node": None if sine else node(sign),
        "arrow_node": node(arrow),
        "shown": shown,
    }
    pictures = dict(zip(PANELS, (_in_drawing(image_rgb, box, first, second), upright_panel, strokes, marks_panel)))
    return pictures, data


def battery_panels(image_rgb, gray_symbol, box, first, second, cls, nodes):
    """
    The pictures and the votes for one battery: the plates found in each clean-up, and
    which end has the longer one. Same shape of data as source_panels.
    """
    found = list(battery_cleanings(gray_symbol))
    votes = Counter(_plate_side(plates) for _, plates in found)
    side = _winner_of(votes, BATTERY_MIN_VOTES)

    up = cv2.resize(gray_symbol, (SIZE, SIZE), interpolation=cv2.INTER_AREA if gray_symbol.shape[0] > SIZE else cv2.INTER_CUBIC)
    upright_panel = cv2.cvtColor(up, cv2.COLOR_GRAY2RGB)
    cv2.line(upright_panel, (SIZE // 2 - 12, 3), (SIZE // 2 + 12, 3), CYAN, 4)
    cv2.line(upright_panel, (SIZE // 2 - 12, SIZE - 4), (SIZE // 2 + 12, SIZE - 4), ORANGE, 4)

    strokes = np.full((SIZE, SIZE, 3), PANEL, np.uint8)
    plates_panel = np.full((SIZE, SIZE, 3), PANEL, np.uint8)
    # show a clean-up that agrees with the vote, or the first one
    mask, plates = next(((m, p) for m, p in found if side and _plate_side(p) == side), found[0])
    _paint(strokes, mask, (170, 170, 170))
    _paint(plates_panel, mask, (90, 90, 90))
    if len(plates) >= 2:
        ends = (plates[0], plates[-1])
        longer = max(ends, key=lambda p: p[2])
        for x, y, w, h in ends:
            color = GREEN if (x, y, w, h) == longer and side else ORANGE
            cv2.rectangle(plates_panel, (x, y), (x + w, y + h), color, 2)

    def node(s):
        return None if s is None else nodes[0] if s == "top" else nodes[1]

    data = {
        "class": cls,
        "battery": True,
        "nodes": {"top": nodes[0], "bottom": nodes[1]},
        "circle": True,
        "cleanings": len(found),
        "needed": BATTERY_MIN_VOTES,
        "votes": {"plate": {"top": votes["top"], "bottom": votes["bottom"]}},
        "sine": False,
        "plus_node": node(side),
        "arrow_node": None,
        "shown": "plates",
    }
    pictures = dict(zip(PANELS, (_in_drawing(image_rgb, box, first, second), upright_panel, strokes, plates_panel)))
    return pictures, data


def _winner_of(votes, needed):
    top, bottom = votes["top"], votes["bottom"]
    if max(top, bottom) < needed or max(top, bottom) < 2.5 * min(top, bottom):
        return None
    return "top" if top > bottom else "bottom"
