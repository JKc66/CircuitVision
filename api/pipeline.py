"""Runs the CircuitVision pipeline from src/ outside Streamlit.

The step order mirrors app.py exactly; only the UI around it changes.
"""
import io
import logging
import os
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
    "crop_image",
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


EXIF_TAGS = {271: "Camera make", 272: "Camera model", 274: "Orientation", 305: "Software", 306: "Date taken"}
ORIENTATION = {1: "upright", 2: "mirrored", 3: "upside down", 4: "flipped vertically", 5: "mirrored and turned",
               6: "turned 90° clockwise", 7: "mirrored and turned", 8: "turned 90° anticlockwise"}


def image_info(data: bytes, used_shape=None) -> dict:
    """What the uploaded file was, for the Pipeline tab: format, size and a few EXIF tags."""
    info = {"bytes": len(data)}
    try:
        with Image.open(io.BytesIO(data)) as img:
            info.update(format=img.format, mode=img.mode, size=list(img.size))
            exif = img.getexif()
            tags = {name: str(exif[k])[:60] for k, name in EXIF_TAGS.items() if k in exif}
            o = exif.get(274)
            if o:
                tags["Orientation"] = f"{o} ({ORIENTATION.get(o, 'unknown')})"
            info["exif"] = tags
            info["rotated"] = bool(o and o != 1)
    except Exception:
        log.exception("Could not read the image details")
    if used_shape is not None:
        info["used_size"] = [int(used_shape[1]), int(used_shape[0])]
    return info


def _box(b):
    return tuple(int(round(v)) for v in b) if b is not None and len(b) == 4 else None


def crop_summary(info: dict) -> dict:
    """The crop decision in a few plain fields."""
    info = info or {}
    return {
        "applied": bool(info.get("crop_applied")),
        "reason": info.get("reason_for_no_crop"),
        "from": list(info.get("original_image_dims") or []),
        "to": list(info.get("cropped_image_dims") or []),
        "padding": info.get("padding_value"),
        "clusters": info.get("num_clusters_found"),
        "text_widened": len(info.get("text_bboxes_that_expanded_crop") or []),
        "window": list(_box(info.get("final_crop_window_abs")) or []),
    }


def crop_picture(image_rgb, raw_boxes, info):
    """The original image with every detection, the padded window and the final crop; outside it is dimmed."""
    img = np.ascontiguousarray(image_rgb).copy()
    t = max(2, round(max(img.shape[:2]) / 450))
    final = _box((info or {}).get("final_crop_window_abs"))
    if final and (info or {}).get("crop_applied"):
        x0, y0, x1, y1 = final
        dim = (img * 0.35).astype(np.uint8)
        dim[y0:y1, x0:x1] = img[y0:y1, x0:x1]
        img = dim
    for b in raw_boxes or []:
        cv2.rectangle(img, (int(b["xmin"]), int(b["ymin"])), (int(b["xmax"]), int(b["ymax"])), (150, 150, 150), max(1, t // 2))
    basis = _box((info or {}).get("crop_basis_bbox_before_padding"))
    if basis:
        cv2.rectangle(img, basis[:2], basis[2:], (255, 204, 77), t)
    for tb in (info or {}).get("text_bboxes_that_expanded_crop") or []:
        c = _box(tb.get("coords_text_box_abs"))
        if c:
            cv2.rectangle(img, c[:2], c[2:], (200, 120, 255), t)
    if final:
        cv2.rectangle(img, final[:2], final[2:], (0, 220, 110), t * 2)
    return img


def plain(v):
    """numpy values as plain Python ones, so they can go into JSON."""
    if isinstance(v, dict):
        return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    if isinstance(v, np.generic):
        return v.item()
    return v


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
        try:
            active_results["crop_image"] = crop_picture(
                image_rgb, active_results.get("bboxes_orig_coords_nms"), active_results.get("crop_debug_info"))
        except Exception:
            log.exception("Could not draw the crop image")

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
        "layout": netlist_layout(active_results.get("netlist")),
        "node_count": len(active_results.get("nodes") or []),
        "netlist_valueless": active_results.get("valueless_netlist_text"),
        "netlist_no_direction": active_results.get("valueless_netlist_text_no_llama_dir"),
        "crop": crop_summary(active_results.get("crop_debug_info")),
        "detections": len(active_results.get("bboxes_orig_coords_nms") or []),
        "messages": messages,
    }
    images = {k: to_png(active_results.get(k)) for k in IMAGE_KEYS}
    images = {k: v for k, v in images.items() if v}
    # Sources and crossings: small pictures as images, the rest as data the page writes out.
    for key, prefix in (("directions", "src"), ("crossings", "cross")):
        shown = []
        for i, item in enumerate(active_results.get(key) or []):
            item = dict(item)
            names = {}
            for panel, arr in (item.pop("pictures", None) or {}).items():
                png = to_png(arr)
                if png:
                    names[panel] = f"{prefix}{i}_{panel}"
                    images[names[panel]] = png
            shown.append(plain({**item, "images": names}))
        summary[key] = shown
    state = {
        "netlist": deepcopy(active_results.get("netlist")),
        "enum_img": active_results.get("enum_img"),
        "bbox_ids": deepcopy(active_results.get("bbox_ids")),
        "valueless_netlist_text": active_results.get("valueless_netlist_text"),
    }
    return summary, images, state


def match_known_values(state: dict, known: list):
    """
    Checked values of an example drawing, as a reply of the vision model would give them.

    The numbers on the parts can change when the pipeline changes, so parts are matched by
    where they are on the drawing. Returns None unless every part has its own match.
    """
    h, w = state["enum_img"].shape[:2]
    parts, left = state.get("bbox_ids") or [], list(known)
    if len(parts) != len(known):
        return None
    out = []
    for b in parts:
        x, y = (b["xmin"] + b["xmax"]) / 2 / w, (b["ymin"] + b["ymax"]) / 2 / h
        near = min(left, key=lambda k: abs(k["at"][0] - x) + abs(k["at"][1] - y))
        if abs(near["at"][0] - x) + abs(near["at"][1] - y) > 0.08:
            return None
        left.remove(near)
        out.append({"id": str(b["id"]), **{k: near[k] for k in ("class", "value", "direction")}})
    return out


def direction_messages(netlist: list) -> list:
    """Says which sources have a direction that the drawing doesn't show or that couldn't be read."""
    sources = [line for line in netlist if line.get("component_type") in ("V", "I")]
    unread, waves = [], []
    for line in sources:
        if not line.get("direction_read"):
            sine = line["component_type"] == "V" and line.get("sine")
            (waves if sine else unread).append(f"{line['component_type']}{line['component_num']}")
    out = []
    if unread:
        out.append({"level": "warning", "text":
                    f"No + sign or arrow could be read for {', '.join(unread)}. The first node is taken as +, "
                    "or as the side current flows in from. Swap the two nodes if your drawing differs."})
    if waves and len(sources) > 1:  # one sine source alone needs no direction
        out.append({"level": "info", "text":
                    f"{', '.join(waves)} {'is' if len(waves) == 1 else 'are'} drawn as a sine wave with no + side. "
                    "With more than one source the direction matters, so check it: the first node is taken as +."})
    return out


def direction_sources(netlist: list) -> list:
    """For each source: its final name, and whether the pixels, the vision model or nothing set its direction."""
    out = []
    for line in netlist:
        kind = line.get("component_type")
        if kind not in ("V", "E", "I", "G"):
            continue
        nodes = [line.get("node_1"), line.get("node_2")]
        pixel = line.get("plus_node") if kind in ("V", "E") else line.get("arrow_node")
        by = "pixels" if pixel in nodes else "model" if line.get("direction_read") else "none"
        if kind in ("V", "E") and line.get("sine") and by == "none":
            by = "sine"
        out.append(plain({"uid": line.get("persistent_uid"), "name": f"{kind}{line.get('component_num')}",
                          "class": line.get("class"), "nodes": nodes, "by": by}))
    return out


def netlist_layout(netlist: list) -> list:
    """Compact component boxes and terminal contacts for geometry-preserving CircuitJS1 layout."""
    out = []
    for line in netlist or []:
        kind = line.get("component_type")
        num = line.get("component_num")
        if not kind or num is None:
            continue
        contacts_raw = line.get("contacts") or {}
        contacts = {}
        for k, pt in contacts_raw.items():
            if isinstance(pt, (list, tuple)) and len(pt) == 2:
                contacts[str(k)] = [int(round(float(pt[0]))), int(round(float(pt[1])))]
        entry = {
            "name": f"{kind}{num}",
            "type": str(kind).upper(),
            "nodes": [str(line.get("node_1")), str(line.get("node_2"))],
            "box": [int(round(float(line.get(k, 0)))) for k in ("xmin", "ymin", "xmax", "ymax")],
            "contacts": contacts,
        }
        if line.get("persistent_uid"):
            entry["uid"] = line["persistent_uid"]
        out.append(plain(entry))
    return out


def run_final_netlist(state: dict, labels: list | None = None):
    """Asks the vision model for component values, unless `labels` already has them."""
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
        "known_labels": labels,
    }
    t0 = time.time()
    with st_shim.capture({"active_results": results}) as ctx:
        handle_final_netlist_generation(analyzer, results, log)
        messages = [m for m in ctx.messages if m["level"] != "success"]
    if results.get("vlm_stage2_output"):
        messages += direction_messages(results.get("netlist") or [])
    final = {
        "netlist_text": results.get("netlist_text"),
        "sources": direction_sources(results.get("netlist") or []),
        "layout": netlist_layout(results.get("netlist")),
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
