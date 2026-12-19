"""Fake pipeline for working on the page without the models (CV_MOCK=1)."""
import io
import time

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from api.pipeline_common import STAGES, PIPELINE_VERSION, detect_mode, check_netlist  # noqa: F401

STAGE_SECONDS = {"detect": 0.6, "segment": 6.0, "reclassify": 0.3, "enrich": 0.4,
                 "annotate": 0.2, "nodes": 1.0, "netlist": 0.5}


def load_analyzer():
    return True


def analyzer_status():
    return "ready"


def decode_image(data, max_side=3000):
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    return np.array(img)


def _png(img):
    b = io.BytesIO()
    img.save(b, "PNG")
    return b.getvalue()


def run_analysis(image_rgb, on_stage=None):
    t0 = time.time()
    for key, _ in STAGES:
        if on_stage:
            on_stage(key)
        time.sleep(STAGE_SECONDS[key])
    base = Image.fromarray(image_rgb)
    ann = base.copy()
    d = ImageDraw.Draw(ann)
    w, h = ann.size
    boxes = [(0.1, 0.1, 0.3, 0.3), (0.6, 0.2, 0.8, 0.4), (0.4, 0.6, 0.6, 0.8)]
    for x0, y0, x1, y1 in boxes:
        d.rectangle([x0 * w, y0 * h, x1 * w, y1 * h], outline=(0, 255, 127), width=4)
    gray = ImageOps.grayscale(base).point(lambda p: 255 if p < 128 else 0)
    images = {"original_image": _png(base), "annotated_image": _png(ann),
              "sam2_output": _png(gray.convert("RGB")), "node_visualization": _png(ann),
              "enum_img": _png(ann)}
    netlist = "V1 2 0 None\nR1 2 1 None\nR2 1 0 None\nI1 1 0 None"
    summary = {
        "elapsed": round(time.time() - t0, 2),
        "timings": dict(STAGE_SECONDS),
        "stats": {"voltage.dc": {"count": 1, "avg_conf": 0.94},
                  "resistor": {"count": 2, "avg_conf": 0.97},
                  "current.dc": {"count": 1, "avg_conf": 0.91}},
        "components": [],
        "node_count": 3,
        "netlist_valueless": netlist,
        "netlist_no_direction": netlist,
        "messages": [],
    }
    return summary, images, {"netlist": [], "valueless_netlist_text": netlist}


def match_known_values(state, known):
    return None


def run_final_netlist(state, labels=None):
    time.sleep(0.6 if labels is not None else 3)
    if labels is not None:
        lines = [f"X{l['id']} 1 0 {l['value'] or 'None'}" for l in labels] or ["V1 2 0 5"]
        final = {"netlist_text": "\n".join(lines), "vlm_output": labels, "seconds": 0.6, "messages": []}
        return final, state
    final = {"netlist_text": "V1 2 0 5\nR1 2 1 3\nR2 1 0 10\nI1 1 0 2",
             "vlm_output": [{"id": 1, "class": "voltage.dc", "value": "5"}],
             "seconds": 3.0, "messages": []}
    return final, state


def run_simulation(state, netlist_text, freq_hz=60.0, edited=False):
    netlist_text = check_netlist(netlist_text)
    mode = detect_mode(netlist_text)
    return {"mode": mode, "frequency": freq_hz if mode == "ac" else None,
            "voltages": {"1": "-12.308V", "2": "5.000V"},
            "currents": {"v1": "-5.769mA"},
            "spice": ".title detected_circuit_dc\n" + netlist_text + "\n.end",
            "plot": None, "messages": [], "used_edited_netlist": edited}
