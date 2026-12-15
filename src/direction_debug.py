"""
Draws how src/source_direction.py read each source, for the Nodes tab and the docs.

One row per source: the symbol in the drawing, turned upright, the pen strokes with the
circle found, the marks it found inside (+ crossing, - stroke, arrow), and the votes.
Only drawing: the answers come from the same functions read_direction uses.
"""
from collections import Counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .source_direction import MIN_VOTES, SIZE, _arrow_parts, _ink, _sign_parts, _wave, cleanings

BG = (22, 22, 22)
PANEL = (12, 12, 12)
TEXT = (224, 224, 224)
MUTED = (150, 150, 150)
GREEN = (0, 255, 127)
ORANGE = (255, 170, 60)
VIOLET = (190, 140, 255)
CYAN = (107, 199, 255)
AMBER = (255, 204, 77)
GAP = 10
TEXT_W = 330
HEAD = 22


def _font(size, bold=False):
    for name in (("DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"), "NotoSansMono-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def _fit(img, side=SIZE):
    """Scales an RGB image into a side x side square on the panel colour."""
    h, w = img.shape[:2]
    k = side / max(h, w)
    small = cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
    out = np.full((side, side, 3), PANEL, np.uint8)
    y, x = (side - small.shape[0]) // 2, (side - small.shape[1]) // 2
    out[y:y + small.shape[0], x:x + small.shape[1]] = small
    return out


def _in_drawing(image_rgb, box, first, second, names):
    """The symbol with some of the drawing around it, its box, and where each wire meets it."""
    x0, y0, x1, y1 = box
    m = 0.6 * max(x1 - x0, y1 - y0)
    H, W = image_rgb.shape[:2]
    cx0, cy0 = int(max(0, x0 - m)), int(max(0, y0 - m))
    cx1, cy1 = int(min(W, x1 + m)), int(min(H, y1 + m))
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


def source_row(image_rgb, gray_symbol, box, first, second, name, names):
    """
    One row for one source. image_rgb is the drawing, box and the wire ends are in its pixels,
    gray_symbol is what upright() returned, names are the node ids of the top and bottom wire.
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
    if found:
        by_arrow = arrow and (sine or not sign or "current" in name or arrow_votes[arrow] > sign_votes[sign])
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

    # Both readings are kept: the values step says whether it's a voltage or a current source.
    kind = "voltage" if "voltage" in name else "current" if "current" in name else None
    if sine:
        as_v, v_color = "sine wave, no + side", CYAN
    elif sign:
        as_v, v_color = f"+ on node {names[0] if sign == 'top' else names[1]}", GREEN
    else:
        as_v, v_color = "not sure: vision model", AMBER
    if arrow:
        as_i, i_color = f"arrow to node {names[0] if arrow == 'top' else names[1]}", GREEN
    else:
        as_i, i_color = "not sure: vision model", AMBER
    side = sign if sign and not sine else arrow
    n = len(found)
    lines = [
        (name, TEXT, True),
        (f"wire at top: node {names[0]}", CYAN, False),
        (f"wire at bottom: node {names[1]}", ORANGE, False),
        ("", TEXT, False),
        (f"+ sign  top {sign_votes['top']:>2}  bottom {sign_votes['bottom']:>2}", TEXT, False),
        (f"arrow   top {arrow_votes['top']:>2}  bottom {arrow_votes['bottom']:>2}", TEXT, False),
        (f"sine    {waves:>2} of {n}, {MIN_VOTES} votes needed", TEXT, False),
        ("", TEXT, False),
        (f"V: {as_v}", MUTED if kind == "current" else v_color, True),
        (f"I: {as_i}", MUTED if kind == "voltage" else i_color, True),
    ]
    if not found:
        lines[4:7] = [("No circle found in the symbol", AMBER, False)]
        _paint(strokes, _ink(up, 15, 0.7), (170, 170, 170))
    text = Image.new("RGB", (TEXT_W, SIZE), PANEL)
    draw = ImageDraw.Draw(text)
    y = 10
    for s, c, bold in lines:
        draw.text((12, y), s, fill=c, font=_font(13, bold))
        y += 19 if s else 9

    panels = [_in_drawing(image_rgb, box, first, second, names), upright_panel, strokes, marks_panel]
    row = np.full((SIZE, 4 * SIZE + TEXT_W + 4 * GAP, 3), BG, np.uint8)
    for i, p in enumerate(panels):
        row[:, i * (SIZE + GAP):i * (SIZE + GAP) + SIZE] = p
    row[:, 4 * (SIZE + GAP):] = np.asarray(text)
    return row, side


def direction_figure(rows):
    """Stacks the rows under a title and the column names. None when there are no rows."""
    if not rows:
        return None
    width = rows[0].shape[1]
    titles = ["In the drawing", "Turned upright", "Pen strokes, circle", "Marks found", "Votes"]
    head = Image.new("RGB", (width, 2 * HEAD + 26), BG)
    draw = ImageDraw.Draw(head)
    draw.text((0, 4), "Source direction, read from the pixels", fill=TEXT, font=_font(15, True))
    legend = [("+ crossing", GREEN), ("- stroke", ORANGE), ("arrow", VIOLET), ("circle", CYAN)]
    x = width
    for label, color in reversed(legend):
        w = draw.textlength(label, font=_font(12)) + 26
        x -= w
        draw.rectangle((x, 9, x + 10, 19), fill=color)
        draw.text((x + 15, 6), label, fill=MUTED, font=_font(12))
    for i, t in enumerate(titles):
        draw.text((i * (SIZE + GAP), 2 * HEAD + 4), t, fill=MUTED, font=_font(12))
    parts = [np.asarray(head)]
    for r in rows:
        parts += [r, np.full((GAP, width, 3), BG, np.uint8)]
    out = np.vstack(parts[:-1])
    return np.pad(out, ((12, 12), (12, 12), (0, 0)), constant_values=BG[0])
