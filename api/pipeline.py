"""Runs the CircuitVision pipeline from src/ outside Streamlit.

The step order mirrors app.py exactly; only the UI around it changes.
"""
import io
import logging
import os
import re
import threading
import time
from copy import deepcopy

import cv2
import numpy as np
from PIL import Image, ImageOps

from api import st_shim
from api.pipeline_common import STAGES, PIPELINE_VERSION, detect_mode, check_netlist  # noqa: F401

st_shim.install()

from src.analysis_pipeline import (  # noqa: E402
    run_initial_detection,
    run_segmentation_and_cropping,
    run_terminal_reclassification,
    run_llama_enrichment,
    run_node_analysis,
    run_initial_netlist_generation,
    handle_final_netlist_generation,
)
from src.utils import create_annotated_image, calculate_component_stats  # noqa: E402
from src.spice_simulator import perform_dc_spice_analysis, perform_ac_spice_analysis  # noqa: E402

log = logging.getLogger("circuitvision.api")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Images we keep from a run, in display order.
IMAGE_KEYS = [
    "original_image",
    "annotated_image",
    "yolo_raw_image",
    "sam2_output",
    "contour_image",
    "node_visualization",
    "node_mask",
    "enhanced_mask",
    "connection_points_image",
    "enum_img",
]

_analyzer = None
_analyzer_error = None
_analyzer_lock = threading.Lock()
SIM_LOCK = threading.Lock()  # ngspice shared library is not thread safe


def _model_paths():
    cfg = os.path.join(BASE_DIR, "models/configs/sam2.1_hiera_l.yaml")
    base = os.path.join(BASE_DIR, "models/SAM2/sam2.1_hiera_large.pt")
    fine = os.path.join(BASE_DIR, "models/SAM2/best_miou_model_SAM_latest.pth")
    yolo = os.path.join(BASE_DIR, "models/YOLO/best_large_model_yolo.pt")
    use_sam2 = all(os.path.exists(p) for p in (cfg, base, fine))
    # Hydra needs the config path with a leading slash, as in app.py
    return dict(
        yolo_path=yolo,
        sam2_config_path="/" + os.path.abspath(cfg),
        sam2_base_checkpoint_path=os.path.abspath(base),
        sam2_finetuned_checkpoint_path=os.path.abspath(fine),
        use_sam2=use_sam2,
    )


def load_analyzer():
    """Loads the models once. Safe to call from several threads."""
    global _analyzer, _analyzer_error
    with _analyzer_lock:
        if _analyzer is not None or _analyzer_error is not None:
            return _analyzer
        try:
            threads = int(os.environ.get("CV_TORCH_THREADS", "0") or 0)
            if threads > 0:
                import torch
                torch.set_num_threads(threads)
            from src.circuit_analyzer import CircuitAnalyzer
            t0 = time.time()
            # debug=True as in app.py: src/circuit_analyzer.py only defines some
            # node-analysis variables on the debug path.
            _analyzer = CircuitAnalyzer(**_model_paths(), debug=True)
            log.info("Models loaded in %.1fs", time.time() - t0)
        except Exception as e:  # keep the server up and report it
            log.exception("Model load failed")
            _analyzer_error = str(e)
        return _analyzer


def analyzer_status():
    if _analyzer is not None:
        return "ready"
    if _analyzer_error is not None:
        return "error"
    return "loading"


def decode_image(data: bytes, max_side: int = 3000) -> np.ndarray:
    """Bytes to an RGB numpy image, with EXIF rotation applied like app.py."""
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img)
    img = img.convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    return np.array(img)


def to_png(arr) -> bytes | None:
    """Encodes a pipeline image (RGB, gray, bool or float) as PNG bytes."""
    if arr is None:
        return None
    if isinstance(arr, Image.Image):
        arr = np.array(arr.convert("RGB"))
    arr = np.asarray(arr)
    if arr.size == 0:
        return None
    if arr.dtype == bool:
        arr = arr.astype(np.uint8) * 255
    elif arr.dtype != np.uint8:
        a = arr.astype(np.float32)
        if a.max() <= 1.0:
            a = a * 255.0
        arr = np.clip(a, 0, 255).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
    ok, buf = cv2.imencode(".png", arr)
    return buf.tobytes() if ok else None


def jsonable(obj):
    """Turns numpy types and the like into plain JSON values."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return None  # images are served separately
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def run_analysis(image_rgb: np.ndarray, on_stage=None):
    """Runs detection through the valueless netlist, in app.py's order.

    Returns (summary, images, state). `state` keeps what the final-netlist and
    simulation steps need later.
    """
    analyzer = load_analyzer()
    if analyzer is None:
        raise RuntimeError("The models could not be loaded.")

    def stage(key):
        if on_stage:
            on_stage(key)

    active_results = {
        "bboxes": None, "nodes": None, "netlist": None, "netlist_text": None,
        "original_image": image_rgb, "annotated_image": None, "component_stats": None,
        "node_visualization": None, "node_mask": None, "enhanced_mask": None,
        "contour_image": None, "corners_image": None, "sam2_output": None,
        "valueless_netlist_text": None, "enum_img": None, "detailed_timings": {},
        "image_path": None,
    }
    timings = {}
    t0 = time.time()
    with st_shim.capture({"active_results": active_results}) as ctx:
        stage("detect")
        run_initial_detection(analyzer, active_results, timings, log)

        stage("segment")
        img, bboxes, sam_mask = run_segmentation_and_cropping(analyzer, active_results, timings, log)

        stage("reclassify")
        run_terminal_reclassification(analyzer, img, bboxes, timings, log)

        stage("enrich")
        run_llama_enrichment(analyzer, img, bboxes, timings, log)

        stage("annotate")
        active_results["annotated_image"] = create_annotated_image(img, bboxes)
        active_results["component_stats"] = calculate_component_stats(bboxes)
        try:
            raw = active_results.get("bboxes_orig_coords_nms")
            if raw is not None:
                active_results["yolo_raw_image"] = create_annotated_image(image_rgb, raw)
        except Exception:
            log.exception("Could not draw raw YOLO image")

        stage("nodes")
        nodes = run_node_analysis(analyzer, img, sam_mask, bboxes, active_results, timings, log)

        stage("netlist")
        run_initial_netlist_generation(analyzer, nodes, img, bboxes, active_results, timings, log)
        messages = list(ctx.messages)

    elapsed = time.time() - t0
    stats = {
        name: {"count": s["count"], "avg_conf": round(s["total_conf"] / max(s["count"], 1), 3)}
        for name, s in (active_results.get("component_stats") or {}).items()
    }
    components = [
        {"id": i, "class": b.get("class"), "confidence": round(float(b.get("confidence", 0)), 3),
         "box": [int(b.get(k, 0)) for k in ("xmin", "ymin", "xmax", "ymax")]}
        for i, b in enumerate(bboxes or [])
    ]
    summary = {
        "elapsed": round(elapsed, 2),
        "timings": {k: round(v, 2) for k, v in timings.items()},
        "stats": stats,
        "components": components,
        "node_count": len(active_results.get("nodes") or []),
        "netlist_valueless": active_results.get("valueless_netlist_text"),
        "netlist_no_direction": active_results.get("valueless_netlist_text_no_llama_dir"),
        "messages": messages,
    }
    images = {k: to_png(active_results.get(k)) for k in IMAGE_KEYS}
    images = {k: v for k, v in images.items() if v}
    state = {
        "netlist": deepcopy(active_results.get("netlist")),
        "enum_img": active_results.get("enum_img"),
        "bbox_ids": deepcopy(active_results.get("bbox_ids")),
        "valueless_netlist_text": active_results.get("valueless_netlist_text"),
    }
    return summary, images, state


def run_final_netlist(state: dict):
    """Asks the vision model for component values (the 'Get Final Netlist' button)."""
    analyzer = load_analyzer()
    if analyzer is None:
        raise RuntimeError("The models could not be loaded.")
    if not state.get("netlist") or state.get("enum_img") is None:
        raise ValueError("No netlist to complete for this image.")
    results = {
        "netlist": deepcopy(state["netlist"]),
        "enum_img": state["enum_img"],
        "bbox_ids": deepcopy(state["bbox_ids"]),
        "detailed_timings": {},
    }
    t0 = time.time()
    with st_shim.capture({"active_results": results}) as ctx:
        handle_final_netlist_generation(analyzer, results, log)
        messages = [m for m in ctx.messages if m["level"] != "success"]
    unread = [f"{line['component_type']}{line['component_num']}" for line in results.get("netlist") or []
              if line.get("component_type") in ("V", "I") and not line.get("direction_read")]
    if unread and results.get("vlm_stage2_output"):
        messages.append({"level": "warning", "text":
                         f"No + sign or arrow could be read for {', '.join(unread)}. The first node is taken as +, "
                         "or as the side current flows in from. Swap the two nodes if your drawing differs."})
    final = {
        "netlist_text": results.get("netlist_text"),
        "vlm_output": jsonable(results.get("vlm_stage2_output")),
        "seconds": round(time.time() - t0, 2),
        "messages": messages,
    }
    new_state = dict(state, final_netlist=deepcopy(results.get("netlist")))
    return final, new_state


def run_simulation(state: dict, netlist_text: str, freq_hz: float = 60.0, edited: bool = False):
    """Runs DC or AC SPICE through src.spice_simulator and returns its output."""
    netlist_text = check_netlist(netlist_text)
    mode = detect_mode(netlist_text)
    with SIM_LOCK, st_shim.capture() as ctx:
        if mode == "dc":
            perform_dc_spice_analysis(netlist_text, log)
        else:
            nl = state.get("final_netlist") or state.get("netlist")
            if not nl:
                raise ValueError("No detected netlist for AC analysis.")
            perform_ac_spice_analysis({"netlist": nl}, load_analyzer(), float(freq_hz), log)
        blocks = list(ctx.blocks)
        messages = list(ctx.messages)

    out = {"mode": mode, "frequency": freq_hz if mode == "ac" else None,
           "voltages": None, "currents": None, "spice": None, "plot": None,
           "messages": messages, "used_edited_netlist": edited and mode == "dc"}
    jsons = [b["data"] for b in blocks if b["type"] == "json"]
    if jsons:
        out["voltages"] = jsonable(jsons[0])
    if len(jsons) > 1:
        out["currents"] = jsonable(jsons[1])
    for b in blocks:
        if b["type"] == "code" and out["spice"] is None:
            out["spice"] = b["text"]
        if b["type"] == "plot":
            out["plot"] = b["png"]
    return out
