"""
Reads which end of a source has the + sign, or which way its arrow points, from the
pixels of the symbol. No model and no network call.

The symbol is turned so its two wires leave at the top and the bottom. Then "+" is
where two strokes cross, "-" is one straight stroke, and an arrow is wider at its head.
An AC source can have a sine wave instead, which is one bent stroke and has no direction.
Several ways of cleaning the crop each vote, and without a clear winner the answer is None.
"""
from collections import Counter

import cv2
import numpy as np

SIZE = 200
MIN_VOTES = 9  # of 24. Sine waves and other marks got 6 at most in testing.


def _ink(gray, window, level):
    """Pen strokes as 255, whatever the paper and lighting."""
    paper = cv2.medianBlur(cv2.dilate(gray, np.ones((window, window), np.uint8)), 31)
    dark = cv2.subtract(paper, cv2.GaussianBlur(gray, (5, 5), 0))
    dark = np.clip(dark.astype(np.float32) / max(np.percentile(dark, 98), 1) * 255, 0, 255).astype(np.uint8)
    otsu, _ = cv2.threshold(dark, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return ((dark > otsu * level) * 255).astype(np.uint8)


def _without_ruling(mask):
    """Removes the lines of ruled or squared paper: straight, thin and edge to edge."""
    lines = cv2.HoughLinesP(mask, 1, np.pi / 180, 90, minLineLength=int(0.85 * SIZE), maxLineGap=25)
    if lines is None:
        return mask
    ruling = np.zeros_like(mask)
    for x0, y0, x1, y1 in lines.reshape(-1, 4):
        if abs(int(x1) - int(x0)) < abs(int(y1) - int(y0)):
            continue  # vertical: it could be the wire, the + or the arrow
        cv2.line(ruling, (int(x0), int(y0)), (int(x1), int(y1)), 255, 5)
    rest = cv2.subtract(mask, ruling)
    # where a pen stroke crosses the line, there is ink on both sides of it: keep that part
    crossing = cv2.erode(cv2.dilate(rest, np.ones((7, 7), np.uint8)), np.ones((3, 3), np.uint8))
    return cv2.bitwise_or(rest, cv2.bitwise_and(cv2.bitwise_and(mask, ruling), crossing))


def _circle(mask):
    """The filled inside of the symbol's circle, or None."""
    for close in (5, 11):
        thick = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
        contours, tree = cv2.findContours(thick, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        holes = [(cv2.contourArea(c), i) for i, c in enumerate(contours) if tree[0][i][3] != -1]
        if holes and max(holes)[0] > 0.2 * SIZE * SIZE:
            disc = np.zeros_like(mask)
            cv2.drawContours(disc, [cv2.convexHull(contours[max(holes)[1]])], -1, 255, -1)
            return disc
    return None


def _sign(marks, box, inner):
    """
    The half with the + sign, where a vertical and a flat stroke cross. The other half must
    hold the - sign: one separate straight stroke. Its angle doesn't matter, because on a
    sideways source people draw it either along the wire or across it.
    """
    return _sign_parts(marks, box, inner)[0]


def _sign_parts(marks, box, inner):
    """_sign's answer, with the pixels of the + crossing and of the - stroke it found (or None)."""
    x, y, w, h = box
    marks = cv2.dilate(marks, np.ones((3, 3), np.uint8))
    length = max(9, int(0.13 * h))
    tall = cv2.morphologyEx(marks, cv2.MORPH_OPEN, np.ones((length, 2), np.uint8))
    flat = cv2.morphologyEx(marks, cv2.MORPH_OPEN, np.ones((2, length), np.uint8))
    tall = cv2.bitwise_and(tall, cv2.dilate(flat, np.ones((length * 2 + 1, 5), np.uint8)))
    ys, xs = np.where(tall > 0)
    keep = (xs > x + 0.15 * w) & (xs < x + 0.85 * w)
    ys, xs = ys[keep], xs[keep]
    place = (ys - y) / h - 0.5
    top, bottom = np.sum(place < -0.04), np.sum(place > 0.04)
    if max(top, bottom) < 12 or max(top, bottom) < 2.5 * min(top, bottom):
        return None, tall, None
    above = top > bottom

    n, strokes, stats, centres = cv2.connectedComponentsWithStats(marks)
    half = place < -0.04 if above else place > 0.04
    skip = set(np.unique(strokes[ys[half], xs[half]]))  # the + itself
    edge = cv2.subtract(inner, cv2.erode(inner, np.ones((7, 7), np.uint8))) > 0
    at_edge = np.bincount(strokes[edge], minlength=n)
    skip |= {i for i in range(1, n) if at_edge[i] > 0.35 * stats[i][4]}  # bits of the circle
    for i in range(1, n):
        cx, cy = (centres[i][0] - x) / w, (centres[i][1] - y) / h - 0.5
        if i in skip or not 0.2 < cx < 0.8 or (cy < 0.04 if above else cy > -0.04):
            continue
        (_, _), sides, _ = cv2.minAreaRect(np.argwhere(strokes == i).astype(np.float32))
        if max(sides) > 0.09 * h and max(sides) > 1.6 * min(sides) and stats[i][4] > 0.5 * sides[0] * sides[1]:
            return ("top" if above else "bottom"), tall, (strokes == i)
    return None, tall, None


def _arrow(marks, box):
    """The end with the arrow head: the wider end of the tallest stroke."""
    return _arrow_parts(marks, box)[0]


def _arrow_parts(marks, box):
    """_arrow's answer, with the pixels of the stroke it measured (or None)."""
    x, y, w, h = box
    n, labels, stats, centres = cv2.connectedComponentsWithStats(cv2.dilate(marks, np.ones((3, 3), np.uint8)))
    tall = [i for i in range(1, n) if stats[i][3] > 0.35 * h and 0.2 < (centres[i][0] - x) / w < 0.8]
    if not tall:
        return None, None
    stroke = labels == max(tall, key=lambda i: stats[i][3])
    ys, xs = np.where(stroke)
    third = (ys.max() - ys.min()) / 3
    a, b = np.ptp(xs[ys < ys.min() + third]), np.ptp(xs[ys > ys.max() - third])
    if max(a, b) < 1.3 * min(a, b) + 2:
        return None, stroke
    return ("top" if a > b else "bottom"), stroke


def _wave(marks, box, inner):
    """True for one long, narrow, bent stroke. + and - are two marks, and a + is as tall as it is wide."""
    x, y, w, h = box
    n, strokes, stats, centres = cv2.connectedComponentsWithStats(cv2.dilate(marks, np.ones((3, 3), np.uint8)))
    edge = cv2.subtract(inner, cv2.erode(inner, np.ones((7, 7), np.uint8))) > 0
    ys, xs = np.mgrid[:SIZE, :SIZE]
    rim = np.hypot((xs - x) / w - 0.5, (ys - y) / h - 0.5) > 0.33  # a circle drawn twice leaves an arc here
    at_edge, at_rim = (np.bincount(strokes[where], minlength=n) for where in (edge, rim))
    found = [i for i in range(1, n) if at_edge[i] <= 0.15 * stats[i][4] and at_rim[i] <= 0.7 * stats[i][4]
             and 0.15 < (centres[i][0] - x) / w < 0.85 and 0.15 < (centres[i][1] - y) / h < 0.85]
    if not found:
        return False
    found.sort(key=lambda i: -stats[i][4])
    if len(found) > 1 and stats[found[1]][4] > 0.2 * stats[found[0]][4]:
        return False
    stroke = (strokes == found[0]).astype(np.uint8)
    (_, _), sides, _ = cv2.minAreaRect(np.argwhere(stroke).astype(np.float32))
    pen = 2 * cv2.distanceTransform(stroke, cv2.DIST_L2, 5).max()
    return max(sides) > 0.42 * max(w, h) and 1.4 * pen < min(sides) < 0.62 * max(sides)


def upright(gray, box, first, second):
    """
    The symbol, turned so the wire that meets it at `first` leaves at the top.

    box is (xmin, ymin, xmax, ymax) and the two wire ends are (x, y), all in image pixels.
    Photos are never perfectly straight, so only clearly diagonal symbols are turned by
    their exact angle. The others are turned in steps of 90 degrees.
    """
    x0, y0, x1, y1 = box
    cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    angle = np.degrees(np.arctan2(second[0] - first[0], second[1] - first[1]))  # 0: first is on top
    nearest = round(angle / 90) * 90
    if abs(angle - nearest) < 25:
        angle = nearest
        if nearest % 180:
            w, h = h, w
    else:
        w = h = max(w, h)  # a circle is as wide at any angle
    w, h = max(8, int(w * 1.12)), max(8, int(h * 1.12))
    turn = cv2.getRotationMatrix2D((cx, cy), -angle, 1)
    turn[:, 2] += (w / 2 - cx, h / 2 - cy)
    return cv2.warpAffine(gray, turn, (w, h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


def cleanings(gray):
    """
    Every way of cleaning the crop: the pen strokes, the circle's inside, its box, the part
    of the inside that is read and the marks there. The symbol is first scaled to SIZE.
    """
    gray = cv2.resize(gray, (SIZE, SIZE), interpolation=cv2.INTER_AREA if gray.shape[0] > SIZE else cv2.INTER_CUBIC)
    for window in (15, 25):
        for level in (0.7, 1.0):
            raw = _ink(gray, window, level)
            for mask in (raw, _without_ruling(raw)):
                disc = _circle(mask)
                if disc is None:
                    continue
                box = cv2.boundingRect(disc)
                for rim in (7, 13, 19):
                    inner = cv2.erode(disc, np.ones((rim, rim), np.uint8))
                    yield mask, disc, box, inner, cv2.bitwise_and(mask, inner)


def _readings(gray):
    """The marks inside the circle, its box and its inside, for each way of cleaning the crop."""
    for _, _, box, inner, marks in cleanings(gray):
        yield marks, box, inner


def is_sine(gray):
    """True when the source has a sine wave in its circle, and so no + sign to find."""
    return sum(_wave(*reading) for reading in _readings(gray)) >= MIN_VOTES


def read_direction(gray, arrow=False):
    """'top' or 'bottom': the side with +, or the side an arrow points to. None if unclear."""
    votes = Counter(_arrow(marks, box) if arrow else _sign(marks, box, inner) for marks, box, inner in _readings(gray))
    top, bottom = votes["top"], votes["bottom"]
    if max(top, bottom) < MIN_VOTES or max(top, bottom) < 2.5 * min(top, bottom):
        return None
    return "top" if top > bottom else "bottom"


# --- Batteries -----------------------------------------------------------------------
# A battery is two or more plates across the wire, long and short in turn. The long plate
# is +, so with the symbol upright the + side is the end whose plate is longer.

BATTERY_MIN_VOTES = 7  # of 12


def _plates(mask, kernel):
    """
    The plates: flat strokes across the middle of the symbol, top to bottom, as
    (x, y, w, h) boxes. A flat stroke that runs edge to edge is a line of the paper.
    """
    H, W = mask.shape
    flat = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (kernel, 1)))
    flat = cv2.dilate(flat, np.ones((3, 3), np.uint8))  # joins a plate drawn in two strokes
    n, _, stats, _ = cv2.connectedComponentsWithStats(flat)
    plates = []
    for x, y, w, h, _ in stats[1:n]:
        crosses_wire = x < 0.58 * W and x + w > 0.42 * W  # hand-drawn short plates are often off-centre
        if crosses_wire and 0.15 * W <= w < 0.96 * W and h <= 0.3 * H:
            plates.append((int(x), int(y), int(w), int(h)))
    return sorted(plates, key=lambda p: p[1] + p[3] / 2)


def _plate_side(plates):
    """'top' or 'bottom': the end with the longer plate, or None when they are about the same."""
    if len(plates) < 2:
        return None
    top, bottom = plates[0][2], plates[-1][2]
    if max(top, bottom) < 1.3 * min(top, bottom):
        return None
    return "top" if top > bottom else "bottom"


def battery_cleanings(gray):
    """Every way of cleaning a battery crop: the pen strokes and the plates found in them."""
    gray = cv2.resize(gray, (SIZE, SIZE), interpolation=cv2.INTER_AREA if gray.shape[0] > SIZE else cv2.INTER_CUBIC)
    for window in (15, 25, 35):
        for level in (0.7, 1.0):
            mask = _ink(gray, window, level)
            for kernel in (SIZE // 14, SIZE // 9):
                yield mask, _plates(mask, kernel)


def battery_votes(gray):
    return Counter(_plate_side(plates) for _, plates in battery_cleanings(gray))


def read_battery(gray):
    """'top' or 'bottom': the side of an upright battery symbol with the long (+) plate. None if unclear."""
    votes = battery_votes(gray)
    top, bottom = votes["top"], votes["bottom"]
    if max(top, bottom) < BATTERY_MIN_VOTES or max(top, bottom) < 2.5 * min(top, bottom):
        return None
    return "top" if top > bottom else "bottom"
