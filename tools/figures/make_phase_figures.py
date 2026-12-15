"""
Draws the four phase figures in static/Figures from one cached analysis.

    python tools/figures/make_phase_figures.py <cache/HASH> <circuitjs.png> <out-dir> [server] [<cache/CROSSING>]

<cache/HASH> is a result folder with final.json (open the result and get its values once).
<cache/CROSSING> is a result with a crossing in it (the Crossing wires example), for phase 2.
<circuitjs.png> is a screenshot of the circuit in CircuitJS1, cropped to the drawing.
The script writes one HTML page per phase and theme into <out-dir>/html, with the images
next to them. Render each page at 1000 CSS px wide and device scale 2, for example with
headless Chromium, to get static/Figures/phase<N>-<theme>.png.
"""
import html
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

FONT_DIR = Path(__file__).resolve().parents[2] / "web/node_modules/@fontsource/jetbrains-mono/files"

THEMES = {
    "dark": dict(bg="#141414", card="#1c1c1c", line="#2e2e2e", text="#e6e6e6", muted="#9a9a9a",
                 accent="#00ff7f", on_accent="#000", code="#00ff7f", img="#0d0d0d"),
    "light": dict(bg="#ffffff", card="#f5f6f4", line="#dde2de", text="#1b1f1c", muted="#5d645f",
                  accent="#008f47", on_accent="#fff", code="#007a3c", img="#ffffff"),
}

CSS = """
@font-face { font-family: JB; src: url(jb400.woff2); font-weight: 400; }
@font-face { font-family: JB; src: url(jb600.woff2); font-weight: 600; }
* { box-sizing: border-box; margin: 0; }
body { width: 1000px; background: %(bg)s; color: %(text)s; font-family: JB, monospace; padding: 22px 22px 20px; }
.head { display: flex; align-items: baseline; gap: 12px; margin-bottom: 4px; }
.tag { background: %(accent)s; color: %(on_accent)s; font-size: 11px; font-weight: 600; padding: 2px 7px; letter-spacing: .05em; }
h1 { font-size: 20px; font-weight: 600; }
.sub { color: %(muted)s; font-size: 11.5px; line-height: 1.45; margin-bottom: 14px; }
.flow { display: flex; align-items: stretch; gap: 0; }
.card { flex: 1 1 0; min-width: 0; background: %(card)s; border: 1px solid %(line)s; display: flex; flex-direction: column; }
.pic { position: relative; height: 140px; background: %(img)s; display: flex; align-items: center; justify-content: center; overflow: hidden; border-bottom: 1px solid %(line)s; }
.pic img { max-width: 100%%; max-height: 100%%; display: block; }
.code { position: relative; height: 140px; padding: 28px 12px 10px; font-size: 11.5px; line-height: 1.55; color: %(code)s; white-space: pre; overflow: hidden; border-bottom: 1px solid %(line)s; }
.code.small { font-size: 9.5px; line-height: 1.45; }
.cap { padding: 8px 10px 9px; }
.cap b { display: block; font-size: 12px; font-weight: 600; }
.cap span { display: block; color: %(muted)s; font-size: 10.5px; margin-top: 3px; line-height: 1.4; min-height: 2.8em; }
.step { position: absolute; top: 6px; left: 6px; background: %(accent)s; color: %(on_accent)s; font-size: 10px; font-weight: 600; padding: 1px 5px; }
.ex { color: %(muted)s; font-size: 10.5px; margin: -8px 0 12px; }
.arrow { flex: 0 0 18px; display: flex; align-items: center; justify-content: center; color: %(accent)s; font-size: 16px; }
.foot { margin-top: 12px; display: flex; gap: 8px; flex-wrap: wrap; }
.chip { border: 1px solid %(line)s; color: %(muted)s; font-size: 10.5px; padding: 3px 8px; }
.chip b { color: %(text)s; font-weight: 600; }
table { border-collapse: collapse; width: 100%%; font-size: 11.5px; }
td { padding: 3px 0; border-bottom: 1px solid %(line)s; }
td.n { text-align: right; color: %(code)s; }
"""


def card(body, title, text):
    return f'<div class="card">{body}<div class="cap"><b>{title}</b><span>{text}</span></div></div>'


def pic(name):
    return f'<div class="pic"><img src="{name}"></div>'


def code(text, small=False):
    return f'<div class="code{" small" if small else ""}">{html.escape(text)}</div>'


def page(theme, tag, title, sub, cards, chips, example):
    # number the steps (1.1, 1.2, ...) in the corner of each picture
    n = tag.split()[-1]
    cards = [re.sub(r'(<div class="(?:pic|code[^"]*)">)', rf'\1<span class="step">{n}.{i}</span>', c, count=1)
             for i, c in enumerate(cards, 1)]
    flow = '<div class="arrow">→</div>'.join(cards)
    foot = "".join(f'<span class="chip">{c}</span>' for c in chips)
    return (f"<!doctype html><meta charset=utf-8><style>{CSS % THEMES[theme]}</style>"
            f'<div class="head"><span class="tag">{tag}</span><h1>{title}</h1></div>'
            f'<p class="sub">{sub}</p><p class="ex">{example}</p><div class="flow">{flow}</div><div class="foot">{foot}</div>')


def main(result, circuitjs, out):
    result, out = Path(result), Path(out) / "html"
    out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((result / "summary.json").read_text())
    final = json.loads((result / "final.json").read_text())
    for name in ("original_image", "yolo_raw_image", "crop_image", "annotated_image", "sam2_output", "node_mask",
                 "contour_image", "enum_img"):
        shutil.copy(result / f"{name}.png", out / f"{name}.png")
    shutil.copy(circuitjs, out / "circuitjs.png")
    shutil.copy(FONT_DIR / "jetbrains-mono-latin-400-normal.woff2", out / "jb400.woff2")
    shutil.copy(FONT_DIR / "jetbrains-mono-latin-600-normal.woff2", out / "jb600.woff2")
    from PIL import Image

    def pair(left, right, name):
        both = Image.new("RGB", (410, 200), (12, 12, 12))
        both.paste(Image.open(left).convert("RGB").resize((200, 200)), (0, 0))
        both.paste(Image.open(right).convert("RGB").resize((200, 200)), (210, 0))
        both.save(out / name)

    # The first source: turned upright, and the marks found (src/direction_debug.py).
    pair(result / "src0_upright.png", result / "src0_marks.png", "direction.png")
    crossing = Path(sys.argv[5]) if len(sys.argv) > 5 else None
    if crossing:  # the wires entering the crossing, and the nodes after the split
        pair(crossing / "cross0_wires.png", crossing / "cross0_nodes.png", "crossing.png")

    crop = summary.get("crop") or {}
    size = lambda s: f"{s[0]}×{s[1]}" if s and len(s) == 2 else "?"
    sim = json.loads(subprocess.run(
        ["curl", "-s", "-X", "POST", "-H", "content-type: application/json",
         f"{sys.argv[4] if len(sys.argv) > 4 else 'http://localhost:8502'}/api/results/{result.name}/simulate",
         "-d", json.dumps({"netlist": final["netlist_text"], "frequency": 60, "edited": False})],
        capture_output=True, text=True, check=True).stdout)
    rows = "".join(f"<tr><td>node {k}</td><td class=n>{v}</td></tr>" for k, v in sim["voltages"].items())
    rows += "".join(f"<tr><td>I({k})</td><td class=n>{v}</td></tr>" for k, v in sim["currents"].items())
    vlm = "id class       value dir\n" + "\n".join(
        f"{i['id']:<2} {i['class']:<12} {str(i.get('value') or '-'):<5} {i.get('direction') or ''}" for i in final["vlm_output"])

    t = summary["timings"]
    sam = t.get("SAM2 Segmentation on YOLO-Cropped Image") or t.get("SAM2 Segmentation on Original Image") or 0
    pages = {
        1: ("PHASE 1", "Find the parts",
            "The photo is turned upright, YOLOv11 boxes everything on it, and the image is cropped to the circuit.",
            [card(pic("original_image.png"), "Photo in", "Any photo, scan or drawing. EXIF rotation is applied first"),
             card(pic("yolo_raw_image.png"), "Detect", "YOLOv11 boxes parts, value labels, junctions and crossings"),
             card(pic("crop_image.png"), "Crop window", "Around the main group of parts, widened for value labels"),
             card(pic("annotated_image.png"), "Cropped", "The boxes move into the crop; later steps use only this")],
            ["YOLOv11 <b>mAP50 0.93</b>", f"<b>{summary.get('detections', '?')}</b> boxes, duplicates removed (NMS)",
             f"Crop {size(crop.get('from'))} → <b>{size(crop.get('to'))}</b>", f"<b>{t.get('YOLO Component Detection', 0)}s</b> on CPU"]),
        2: ("PHASE 2", "Trace the wires",
            "SAM 2 paints the wires, the parts are cut out and every piece of wire left is a node. Crossing wires are kept apart, and each source's direction is read from the pixels.",
            [card(pic("sam2_output.png"), "Wire mask", "A fine-tuned SAM 2 paints every wire"),
             card(pic("node_mask.png"), "Parts cut out", "The part boxes are removed: what is left are wires"),
             *([card(pic("crossing.png"), "Crossings", "4 wires enter: opposite ones are joined, so two nodes")] if crossing else []),
             card(pic("contour_image.png"), "Nodes", "Each piece of wire is a node; parts join the ones they touch"),
             card(pic("direction.png"), "Source direction", "The + or arrow, read from the pixels; 24 clean-ups vote")],
            ["SAM 2: <b>98.7%</b> pixel accuracy", "Crossings: <b>7 of 7</b> right", "Direction: <b>226 of 254</b> right, none wrong",
             f"<b>{sam}s</b> on CPU"]),
        3: ("PHASE 3", "Write the netlist",
            "A netlist without values comes from the nodes. A vision model reads each numbered part's value, and the two are merged.",
            [card(pic("enum_img.png"), "Numbered parts", "Every part gets a number on the image"),
             card(code(summary["netlist_valueless"]), "Netlist, no values", "Parts between nodes, sources in order"),
             card(code(vlm, small=True), "Vision model", "Class and value per number, a direction if needed"),
             card(code(final["netlist_text"]), "SPICE netlist", "Merged and checked, ready to simulate")],
            ["Gemini 3.8 Flash or a Groq model", "<b>94%</b> of values right", "Direction: <b>pixels first</b>, model as fallback",
             "Examples: checked values"]),
        4: ("PHASE 4", "Simulate",
            "ngspice solves the netlist for the DC operating point or AC phasors, and CircuitJS1 runs the same circuit live in the page.",
            [card(code(sim["spice"].replace(".title detected_circuit_dc\n", "")), "Netlist", "Editable before a run; .cir download"),
             card(f'<div class="code"><table>{rows}</table></div>', "ngspice", "Node voltages and currents"),
             card(pic("circuitjs.png"), "CircuitJS1", "Edit it live: sliders, scopes, KiCad export")],
            ["DC or AC at one frequency", "Only plain R, L, C, V, I lines run", "<b>.cir</b> download"]),
    }
    example = {n: "Shown on the <i>Hand-drawn DC circuit</i> example" for n in pages}
    if crossing:
        example[2] += ", with the crossing from the <i>Crossing wires</i> example"
    for n, (tag, title, sub, cards, chips) in pages.items():
        for theme in THEMES:
            (out / f"phase{n}-{theme}.html").write_text(page(theme, tag, title, sub, cards, chips, example[n]))
    print(f"wrote {len(pages) * len(THEMES)} pages to {out}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
