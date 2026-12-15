# CircuitVision 🌿

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="static/images/CircuitVision-nobg_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="static/images/CircuitVision-nobg_light.png">
    <img width="60%" src="static/images/CircuitVision-nobg_dark.png" alt="CircuitVision Logo" />
  </picture>
</p>

<p align="center">
  <em>From picture to simulation. CircuitVision reads a photo or drawing of an electrical circuit, writes its SPICE netlist, simulates it with ngspice, and opens it interactively in CircuitJS1.</em>
</p>

<p align="center">
  <b><a href="https://circuitvision.jawadk.me">▶ Try the live demo</a></b> &nbsp;·&nbsp; <b><a href="https://jawadk.me/work/circuitvision/">Read the case study</a></b> &nbsp;·&nbsp; <a href="https://jawadk.me/CircuitVision/">Project page</a>
</p>

<p align="center">
    <a href="https://circuitvision.jawadk.me" target="_blank">
        <img src="https://img.shields.io/badge/Live%20Demo-circuitvision.jawadk.me-00ff7f?style=plastic" alt="Live Demo" />
    </a>
    <a href="https://github.com/JKc66/CircuitVision" target="_blank">
        <img src="https://img.shields.io/badge/GitHub-Repository-181717?style=plastic&logo=github&logoColor=white" alt="View on GitHub" />
    </a>
    <a href="https://jawadk.me/work/circuitvision/" target="_blank">
        <img src="https://img.shields.io/badge/Case%20study-jawadk.me-1b1f1c?style=plastic" alt="Case study" />
    </a>
</p>

<p align="center">
  <a href="https://github.com/JKc66/CircuitVision/blob/main/LICENSE" target="_blank">
    <img alt="License: Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-green.svg" />
  </a>
  <a href="https://github.com/JKc66/CircuitVision/issues" target="_blank">
    <img alt="Issues" src="https://img.shields.io/github/issues/JKc66/CircuitVision" />
  </a>
  <a href="https://deepwiki.com/JKc66/CircuitVision"><img src="https://img.shields.io/badge/DeepWiki-Ask%20DeepWiki-2088FF?logo=gitbook&logoColor=white" alt="Ask DeepWiki" /></a>
</p>

<div align="center">
<table border="0" cellpadding="10" cellspacing="0">
<tr>
<td align="center" valign="top">
    <a href="https://github.com/mah-sam" title="Mahmoud Sameh's GitHub profile">
        <img src="https://avatars.githubusercontent.com/u/82774404?v=4" width="100" alt="Mahmoud Sameh" style="border-radius: 50%;"/>
        <br />
        <sub><b>Mahmoud Sameh</b></sub>
    </a>
</td>
<td align="center" valign="top">
    <a href="https://github.com/JKc66" title="Jawad Khan's GitHub profile">
        <img src="https://avatars.githubusercontent.com/u/137785809?v=4" width="100" alt="Jawad Khan" style="border-radius: 50%;"/>
        <br />
        <sub><b>Jawad Khan</b></sub>
    </a>
</td>
</tr>
</table>
</div>

## Contents

- [Overview](#overview)
- [What's new in December 2026](#whats-new-in-december-2026)
- [How it works](#how-it-works) · [Case study](https://jawadk.me/work/circuitvision/)
- [The demo](#the-demo)
- [Run it](#run-it)
- [Configuration and limits](#configuration-and-limits)
- [Current limitations](docs/LIMITATIONS.md)
- [Fixes](docs/FIXES.md)
- [API](#api)
- [Project layout](#project-layout)
- [Example circuits](#example-circuits)
- [Training code](#training-code)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)

## Overview

CircuitVision turns images of **electrical circuits** (hand-drawn, photographed or from schematics) into SPICE netlists, gives you the circuit's operating point, and lets you edit and simulate the circuit interactively in **CircuitJS1**. It reads IEEE/ANSI and IEC symbols alike. It chains **fine-tuned and custom-adapted models** with plain image processing: **YOLOv11** finds the components, an **adapted SAM 2 (Segment Anything Model 2)** traces the wires, custom node analysis connects them, **OpenCV** reads which way each source points, and a **Gemini** vision model reads the component values.

The goal is to automate the tedious manual transcription of circuits, so engineers, students and hobbyists can digitise, understand and simulate them quickly.

## What's new in December 2026

The project was rebuilt this month. The details and how each fix was tested are in [docs/FIXES.md](docs/FIXES.md) and the [changelog](CHANGELOG.md).

- **A new web app.** The Streamlit app is gone. A FastAPI server with a job queue, a disk cache, share links and rate limits now runs the pipeline, and the page is written in SolidJS 2.0. It runs directly on the VM under PM2, with no Docker.
- **Crossing wires.** Two wires drawn across each other without a dot used to become one node. Now they are kept apart where YOLO finds the crossing: 7 of 7 test photos were wrong before and are right now. YOLO still misses some crossings. [How it works](#crossing-wires).
- **Source direction from the pixels.** The + sign or arrow inside each source is read with image processing (226 of 254 readings right, none wrong), and so is a battery's longer plate (70 of 98, none wrong). The vision model is only the fallback. Sine-wave AC sources are recognised too. [How it works](#source-direction).
- **See every step.** The *Pipeline* tab shows each stage for your own image: the EXIF data, YOLO boxes, the crop window, the SAM 2 mask, the node masks, every crossing and every source with its votes, and the netlist.
- **CircuitJS1 and `.cir`.** The circuit opens in an interactive Falstad CircuitJS1 viewer, and you can download a standard SPICE file.
- **Better value reading.** Gemini 3.8 Flash through OpenRouter (or a Groq model) read 94% of values right on photos by 17 different writers. The examples use checked values and never call the model.
- **Smaller fixes.** A wire no longer attaches to a part it doesn't touch, `1M` is written as `1Meg` (SPICE reads `M` as milli), and the phasor plot uses each phasor's real angle.
- **On phones.** An *Open camera* button, a layout that fits without sideways scrolling, and finger-sized buttons.
- **Light mode**, set by the system or the button in the header.
- **Nine examples**, including hand-drawn ones, a flipped source, a sideways source, a Wheatstone bridge and crossing wires.

## How it works

Four phases, each narrowing the problem for the next. Each figure shows every step of its phase, numbered. The figures are real output from the *Hand-drawn DC circuit* example (the crossing in phase 2 is from the *Crossing wires* example). A longer write-up with more images is in the **[case study](https://jawadk.me/work/circuitvision/)**.

### 1. Find the parts

<picture>
  <source media="(prefers-color-scheme: light)" srcset="static/Figures/phase1-light.webp">
  <img width="100%" src="static/Figures/phase1-dark.webp" alt="Phase 1 in four steps: the photo, YOLOv11 boxes on every part and label, the crop window around the circuit, and the cropped image with its boxes">
</picture>

A **YOLOv11** model fine-tuned on electrical-circuit datasets boxes every component, value label, junction and crossing, reaching **mAP-50 of 0.9313**. It reads both symbol standards: its training data, [CGHD](https://github.com/DFKI/cghd), has IEEE/ANSI and IEC/DIN symbols, so a zigzag and a box resistor are both a resistor ([limitations](docs/LIMITATIONS.md#3-symbol-standards)). Non-maximum suppression by confidence removes duplicate boxes. The image is then cropped to the main group of parts, widened so nearby value labels stay in, and every box is moved into the cropped image.

### 2. Trace the wires

<picture>
  <source media="(prefers-color-scheme: light)" srcset="static/Figures/phase2-light.webp">
  <img width="100%" src="static/Figures/phase2-dark.webp" alt="Phase 2 in five steps: the SAM 2 wire mask, the parts cut out, a crossing split into two nodes, the nodes in colour, and a source's + sign found by image processing">
</picture>

A fine-tuned **SAM 2** paints the wires; it reaches **98.7% pixel accuracy** after training on only 267 CGHD masks. The parts are cut out of the mask, each piece of wire left is a node, and a part joins the nodes that touch its box. A wire has to end near a part's box to join it.

#### Crossing wires

Two wires drawn across each other without a dot are one blob in the wire mask, so they used to become one node and parts went missing from the netlist. YOLO also boxes crossings. Where it finds one and exactly four wires enter the box, the box is cut out of the mask and opposite wires are joined again, so each wire keeps its own node. A junction dot on the crossing means the wires do connect. If splitting would leave a wire that reaches fewer than two parts, the wires must meet there, and the split is undone. On 7 photos with crossings, all 7 were wrong before and all 7 are right now. The split only happens where YOLO finds the crossing, and it finds about 58% of them, so a missed one still merges two wires ([limitations](docs/LIMITATIONS.md)). The code is `_get_wire_groups` in `src/circuit_analyzer.py`.

<p align="center">
  <img width="100%" src="docs/images/crossings-before-after.jpg" alt="Seven photos with crossing wires, before and after the fix: each colour is one node">
</p>

<sub>Each colour is one node: before (top) and after (bottom). Photos: <a href="https://zenodo.org/records/17469897">CGHD v16</a>, CC BY 4.0, with node colours added.</sub>

The *Pipeline* tab shows every crossing in your image: the drawing, the four wires entering the box (one wire cyan, the other orange) and the nodes after the split. This is the *Crossing wires* example:

<picture>
  <source media="(prefers-color-scheme: light)" srcset="docs/images/pipeline-crossing-light.webp">
  <img width="100%" src="docs/images/pipeline-crossing-dark.webp" alt="Pipeline tab, crossing wires: the crossing in the drawing, the four wires entering its box, and the two separate nodes after the split">
</picture>

#### Source direction

Image processing comes first and the vision model second. Flipping a source flips the sign of the answer, so each source's node order has to match the drawing. `src/source_direction.py` reads it from the pixels, with no model and no API call, in about 40 ms per source:

1. The symbol is cropped and turned so its two wires leave at the top and the bottom.
2. The pen strokes are separated from the paper, ruled lines are removed, and the circle is found.
3. **+** is where two strokes cross, **−** is one separate straight stroke on the other side, and an **arrow** is wider at its head. A sine wave is one long bent stroke, and has no + side.
4. 24 clean-ups of the crop each vote. With no clear winner the answer is "not sure".

**Batteries** have no circle: their + is the longer end plate. The battery is turned upright the same way, the flat strokes across its wire are found in 12 clean-ups, and the end with the clearly longer plate wins the vote. On 49 hand-drawn CGHD batteries, each read both ways up (98 readings), 70 were right, 28 not sure and none wrong.

<picture>
  <source media="(prefers-color-scheme: light)" srcset="docs/images/pipeline-battery-light.webp">
  <img width="100%" src="docs/images/pipeline-battery-dark.webp" alt="Pipeline tab, a battery: the symbol in the drawing, turned upright, its strokes, the long plate boxed in green and the short one in orange, and a 12 to 0 vote for + on the top wire">
</picture>

The pixel reader looks for signs and arrows inside the circle, so an IEC source with its + written beside the symbol is left to the vision model.

When the pixels aren't sure, and always for diodes, the direction comes from the vision model's answer in the value request. If neither can read it, the result names the source and takes its first node as +. On 127 hand-drawn sources (254 readings) the pixel reader got 226 right, 28 not sure and none wrong; see [FIXES.md](docs/FIXES.md#source-direction). Every analysis shows how each source was read in the *Pipeline* tab: the symbol in the drawing, turned upright, its strokes and circle, the marks found (for a battery, its end plates), and how the clean-ups voted. Both readings are kept, as a voltage source and as a current source, because only the value step says which the part is. After the values are read, each card says whether the pixels or the vision model set the direction:

<picture>
  <source media="(prefers-color-scheme: light)" srcset="docs/images/pipeline-sources-light.webp">
  <img width="100%" src="docs/images/pipeline-sources-dark.webp" alt="Pipeline tab, source directions: for the 5 V source the + crossing is found at the top, for the 2 A source the arrow points down; vote bars and the verdict 'Set from the pixels'">
</picture>

### 3. Write the netlist

<picture>
  <source media="(prefers-color-scheme: light)" srcset="static/Figures/phase3-light.webp">
  <img width="100%" src="static/Figures/phase3-dark.webp" alt="Phase 3 in four steps: the numbered image, the netlist without values, the vision model's answer, and the final SPICE netlist">
</picture>

1. A *valueless* netlist is written from the parts and how they connect, with the sources already in the order read above.
2. An image with each part numbered is sent to a vision model (Gemini 3.8 Flash through OpenRouter by default, or a Groq model), which reads each part's type and value (10 kΩ, 100 µF, 12 V…), cross-checks YOLO's classes, and gives a direction for the parts the pixels couldn't read. The two are merged into a SPICE-ready netlist. The examples use checked values from `examples/values.json` and never call the model.

### 4. Simulate

<picture>
  <source media="(prefers-color-scheme: light)" srcset="static/Figures/phase4-light.webp">
  <img width="100%" src="static/Figures/phase4-dark.webp" alt="Phase 4 in three steps: the netlist, the node voltages and currents from ngspice, and the same circuit running in CircuitJS1">
</picture>

**ngspice** (through PySpice) solves the DC operating point, or AC phasors at one frequency. You can also download a standard `.cir` file, or open the circuit in an embedded **Falstad CircuitJS1**, with live scopes, sliders, schematic editing and KiCad/SPICE export.

**Pipeline order.** The server runs these stages, which the wait screen shows one by one: finding components (YOLO), tracing the wires (crop, then SAM 2), checking terminals, an optional Gemini direction hint (only with `GEMINI_API_KEY`), labelling parts, connecting nodes (keeping crossing wires apart), and writing the netlist (including the pixel direction reading). Values are read later, when you ask for them. The *Pipeline* tab of every result shows each stage's images and timings. The figures above are drawn by `tools/figures/make_phase_figures.py`.

## The demo

The web demo at **[circuitvision.jawadk.me](https://circuitvision.jawadk.me)** is a FastAPI server (`api/`) with a Solid.js page (`web/`).

- **Upload or pick an example.** Drop, paste or choose a JPG, PNG or WebP image up to 8 MB. EXIF rotation is applied first, as phones often store photos sideways.
- **Watch it work.** A wait screen shows each pipeline stage with its timing, a progress bar, your place in the queue with an ETA, and a short quiz while SAM 2 traces the wires (about 16 s on a 4-core ARM CPU).
- **Upload from a phone.** *Open camera* takes the photo in the page.
- **Look inside.** The results have five tabs: *Overview* (the photo and the detections, confidence and time per step), *Pipeline* (one card per stage with its images and facts: image details and EXIF, YOLO boxes, the crop window, the SAM 2 mask, the node masks, each crossing, how each source's direction was read, and the numbered image), *Netlist* (valueless netlist, then **Get component values** for the final netlist, plus `.cir` download), *Simulation* (DC or AC, chosen automatically; you can edit the netlist before running it) and *CircuitJS1* (opens the digitized circuit in an interactive Falstad CircuitJS1 viewer where you can tweak values, add/remove parts, attach scopes, and export to KiCad or SPICE).
- **Share.** Every result has a link; results are cached on disk by image hash, so a repeat or an example opens instantly.
- **Light or dark.** The page follows the system theme; the button in the header switches it and remembers the choice.

`src/` is the pipeline from the original Streamlit app, with later fixes. `api/st_shim.py` stands in for the `streamlit` module so the pipeline's `st.*` calls are captured instead of drawn, and `api/pipeline.py` runs the steps in the same order as the original app.

## Run it

You need the model weights and an OpenRouter API key.

```bash
python download_models.py          # fills models/YOLO and models/SAM2 (~1.7 GB)
echo "OPENROUTER_API_KEY=..." > .env
```

### Run directly on the VM

Needs Python 3.12, [uv](https://docs.astral.sh/uv/) and ngspice (`apt install ngspice libngspice0`). No container, image build or build cache.

```bash
uv sync --frozen
.venv/bin/uvicorn api.server:app --host 127.0.0.1 --port 8502
```

The server reads `.env`, listens on `127.0.0.1:8502`, and caches results in `./cache`. The first start loads the models (about 20 s) and then analyses the example circuits once, so they open instantly. To keep it running with auto-restarts and logs, use the included PM2 file:

```bash
pm2 start ecosystem.config.js && pm2 save
pm2 logs circuitvision
```

It sets the port, CPU threads and ngspice path. Secrets stay in `.env`.

`requirements.txt` is generated from `uv.lock` for pip users (`uv export --frozen --no-hashes --no-dev --no-emit-project`).

### Working on the page

`web/dist` is committed, so running the server needs no Node. To change the page:

```bash
CV_MOCK=1 uv run uvicorn api.server:app --port 8710   # canned results, no models needed
cd web && npm ci && npm run dev                        # Vite dev server, proxies /api to 8710
npm run build                                          # writes web/dist
```

## Configuration and limits

The demo runs one analysis at a time from a queue. Everything below is set by environment variables (defaults shown):

| Variable | Default | Meaning |
|---|---|---|
| `OPENROUTER_API_KEY` | *(required)* | Value reading (the "Get component values" step) |
| `CV_VALUE_MODEL` | `google/gemini-3.8-flash` | Model that reads the values. An OpenRouter id, or `groq:<id>` for Groq |
| `GROQ_API_KEY` | *(optional)* | Only for a `groq:` model |
| `GEMINI_API_KEY` | *(optional)* | An extra Gemini direction hint before node analysis; skipped when unset. Directions are read from the pixels either way |
| `CV_TORCH_THREADS` | `4` in `ecosystem.config.js` | CPU threads for torch; set to your core count |
| `CV_IP_HEADER` | `cf-connecting-ip,x-forwarded-for` | Headers holding the visitor's IP, first match wins |
| `CV_MAX_UPLOAD_MB` | `8` | Upload size limit |
| `CV_QUEUE_MAX` | `6` | Analyses waiting in the queue before new ones are turned away |
| `CV_IP_ANALYZE_PER_HOUR` | `8` | New analyses per visitor per hour |
| `CV_GLOBAL_ANALYZE_PER_HOUR` | `60` | New analyses on the whole demo per hour |
| `CV_IP_NETLIST_PER_HOUR` | `8` | Value-reading (LLM) calls per visitor per hour |
| `CV_GLOBAL_LLM_PER_DAY` | `150` | Value-reading calls on the whole demo per day |
| `CV_IP_SIM_PER_HOUR` | `60` | Simulations per visitor per hour |
| `CV_WARM_EXAMPLES` | `1` | Analyse uncached examples at start-up |
| `CV_MOCK` | unset | `1` serves canned results without models |

Cached results and examples don't count against the limits.

**Simulation safety.** The simulator accepts only plain two-terminal element lines (`R`, `C`, `L`, `V`, `I`), at most 80 lines. Dot commands such as `.control`, `.include` or `.exec`, continuation lines and anything else are refused before ngspice sees them, because an ngspice `.control` block can run shell commands.

**Behind a proxy.** Keep the server on 127.0.0.1 behind a reverse proxy. The visitor IP comes from `CV_IP_HEADER`, so the proxy must set it. Cloudflare sets `CF-Connecting-IP`; with only Caddy or nginx in front, use `CV_IP_HEADER=x-forwarded-for`.

## API

| Method and path | What it does |
|---|---|
| `GET /api/health` | Model status (`loading`, `ready`, `error`) and queue length |
| `GET /api/examples` | Example gallery with credits and whether each is cached |
| `POST /api/analyze` | Form field `file` (image) or `example_id`. Returns `{cached, result}` or `{cached:false, job}` |
| `GET /api/jobs/{id}` | Job status: queue position and ETA, current stage, per-stage times, result when done |
| `GET /api/results/{hash}` | A cached result: netlists, components, timings, image URLs, and what was read at each crossing (`crossings`) and source (`directions`) |
| `GET /api/results/{hash}/img/{name}.png` | Pipeline images (annotated detections, SAM 2 mask, node map…) |
| `POST /api/results/{hash}/final` | Reads component values with the vision model and returns the final netlist (cached) |
| `POST /api/results/{hash}/simulate` | JSON `{netlist, frequency, edited}`. DC operating point or AC analysis |

## Project layout

```
api/            FastAPI server, queue, cache, limits, Streamlit stand-in
  server.py       routes, rate limits, job queue, disk cache
  pipeline.py     runs src/ in the original app's step order
  st_shim.py      fake `streamlit` module that captures st.* output
web/            Solid.js + Vite page (including `circuitjs.js` for CircuitJS1 XML & `.cir` export; `web/dist` is the built page)
src/            the CircuitVision pipeline (detection, SAM 2, nodes, netlist, SPICE)
  source_direction.py  reads the + sign, arrow or sine wave inside each source, and a battery's long plate
  direction_debug.py   pictures and votes of that reading, for the Pipeline tab
  crossing_debug.py    pictures of each crossing YOLO found, for the Pipeline tab
examples/       example gallery (examples.json + images)
tools/          generate_examples.py (Circuits 1 PNGs), prepare_examples.py (Wikimedia Commons candidates), figures/ (README phase figures)
models/         configs/ is tracked; weights come from download_models.py
static/         images and figures for the README (Figures/ is drawn by tools/figures)
docs/           current limitations, and fixes with how they were tested
index.html      the project page at jawadk.me/CircuitVision/ (assets in site/)
ecosystem.config.js  PM2 process file
```

## Example circuits

The gallery lives in `examples/examples.json` and covers core Circuits 1 topics:

| Example | Description |
|---|---|
| Hand-drawn DC circuit | 5 V source, 3 Ω & 10 Ω resistors, and 2 A current source drawn on paper |
| DC series-parallel resistors | Hand-drawn 12 V source driving 4 Ω in series with 6 Ω ∥ 12 Ω |
| Two-source DC superposition | Hand-drawn 12 V and 6 V sources feeding a 4 Ω / 6 Ω / 2 Ω tee network |
| AC steady-state RLC circuit | Hand-drawn on lined paper: 10∠0° V source driving 100 Ω, 50j Ω, and -40j Ω |
| Three-mesh AC circuit | Hand-drawn: 50∠-45° V source with 50 Ω, 40 Ω, j50 Ω, j75 Ω, -j40 Ω and -j50 Ω |
| Flipped source | 10 V source with + at the bottom, 2 kΩ, 3 kΩ, and a 4 mA source pointing up (AI-generated drawing) |
| Sideways source | 12 V source plus a 6 V source lying in the top wire, with 4 Ω, 6 Ω and 3 Ω (AI-generated drawing) |
| Wheatstone bridge | 10 V source across a 100/200/300/400 Ω bridge with 50 Ω in the middle (AI-generated drawing) |
| Crossing wires | 12 V and 6 V loops whose wires cross without a dot, with 4, 6, 2 and 3 Ω; they share only the ground wire (drawn by `tools/generate_examples.py`) |

Every example has checked values in `examples/values.json`, so opening one never calls the vision model. Use `python tools/generate_examples.py` if you want clean computer-drawn reference PNGs, or `tools/prepare_examples.py` to fetch and test Wikimedia Commons candidates.

## Training code

* **SAM 2 training**: custom training notebook for Segment Anything Model 2, tailored to circuit segmentation.
  [![Open in Kaggle](https://img.shields.io/badge/Open%20in%20Kaggle-20BEFF?logo=kaggle&logoColor=fff)](https://www.kaggle.com/code/mah01sam/training-sam-2/notebook?scriptVersionId=237405492)
* **YOLOv11 training**: end-to-end training and inference pipeline for circuit components.
  [![Open in Kaggle](https://img.shields.io/badge/Open%20in%20Kaggle-20BEFF?logo=kaggle&logoColor=fff)](https://www.kaggle.com/code/mah01sam/yolov11-training-and-project-pipeline)

## Acknowledgements

We extend our deepest gratitude to our supervisor, Prof. Adel Abdennour, for his exceptional guidance, support, and invaluable insights throughout this Senior Design Project.

## Citation

If you find CircuitVision useful in your research or work, please cite it as follows:

```bibtex
@misc{CircuitVision,
  author = {Sameh, Mahmoud and Khan, Jawad},
  title = {CircuitVision: AI-Powered Electrical Circuit Analysis & Netlist Generation},
  year = {2025},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/JKc66/CircuitVision}}
}
```
