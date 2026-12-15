"""
Shows what _get_wire_groups did at each crossover YOLO found, for the Pipeline tab.

Three small pictures per crossing: the drawing around it, the wire mask with the wires
that enter the box (opposite wires in the same colour), and the nodes after the split.
The page writes the text. Only drawing: the decisions are made in circuit_analyzer.py.
"""
import cv2
import numpy as np

SIDE = 300
PANEL = (12, 12, 12)
BOX = (0, 168, 84)
PAIRS = ((107, 199, 255), (255, 170, 60))  # cyan joins arms 1 and 3, orange arms 2 and 4


def _window(shape, box, margin=5):
    """A square around the box, moved inside the image where it can be, so no padding shows."""
    x0, y0, x1, y1 = box
    h, w = shape[:2]
    side = min(int((1 + 2 * margin) * max(x1 - x0, y1 - y0, 12)), w, h)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left = int(min(max(0, cx - side / 2), w - side))
    top = int(min(max(0, cy - side / 2), h - side))
    return left, top, left + side, top + side


def _rgb(img):
    img = np.asarray(img)
    if img.ndim == 2:
        if img.max() <= 1:
            img = img * 255
        return cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    return np.ascontiguousarray(img[..., :3]).astype(np.uint8)


def _scaled(crop, win):
    """The crop at panel scale, and a function that maps image points into it."""
    k = SIDE / max(crop.shape[:2])
    big = cv2.resize(crop, (max(1, round(crop.shape[1] * k)), max(1, round(crop.shape[0] * k))),
                     interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_NEAREST)
    out = np.full((SIDE, SIDE, 3), PANEL, np.uint8)
    oy, ox = (SIDE - big.shape[0]) // 2, (SIDE - big.shape[1]) // 2
    out[oy:oy + big.shape[0], ox:ox + big.shape[1]] = big
    return out, lambda x, y: (int(ox + (x - win[0]) * k), int(oy + (y - win[1]) * k))


def crossing_panels(photo, mask, nodes_img, report):
    """One entry per crossover box: its status, how many wires enter it, and the pictures."""
    shown = []
    mask = _rgb(mask)
    if mask.mean() > 127:  # wires should be white
        mask = 255 - mask
    for r in report:
        win = _window(mask.shape, r['box'])
        x0, y0, x1, y1 = win
        pictures = {}
        bx0, by0, bx1, by1 = r['box']
        if photo is not None:
            drawing, at = _scaled(np.ascontiguousarray(_rgb(photo)[y0:y1, x0:x1]), win)
            cv2.rectangle(drawing, at(bx0, by0), at(bx1, by1), BOX, 2)
            pictures['drawing'] = drawing
        wires, at = _scaled(np.ascontiguousarray(mask[y0:y1, x0:x1]), win)
        cv2.rectangle(wires, at(bx0, by0), at(bx1, by1), BOX, 2)
        for i, (px, py) in enumerate(r['arms']):
            color = PAIRS[i % 2] if len(r['arms']) == 4 else (255, 204, 77)
            cv2.circle(wires, at(px, py), 8, color, -1)
        pictures['wires'] = wires
        if nodes_img is not None:
            nodes, at = _scaled(np.ascontiguousarray(_rgb(nodes_img)[y0:y1, x0:x1]), win)
            cv2.rectangle(nodes, at(bx0, by0), at(bx1, by1), (90, 90, 90), 1)
            pictures['nodes'] = nodes
        conf = r.get('confidence')
        shown.append({'status': r['status'], 'arms': len(r['arms']),
                      'confidence': None if conf is None else round(float(conf), 3), 'pictures': pictures})
    return shown
