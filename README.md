# CircuitVision 🌿

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="static/images/CircuitVision-nobg_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="static/images/CircuitVision-nobg_light.png">
    <img width="60%" src="static/images/CircuitVision-nobg_dark.png" alt="CircuitVision Logo" />
  </picture>
</p>

<p align="center">
  <em>From picture to simulation. CircuitVision reads a photo or drawing of an electrical circuit, writes its SPICE netlist and simulates it.</em>
</p>

<p align="center">
    <a href="https://circuitvision.jawadk.me" target="_blank">
        <img src="https://img.shields.io/badge/Live%20Demo-circuitvision.jawadk.me-00ff7f?style=plastic" alt="Live Demo" />
    </a>
    <a href="https://github.com/JKc66/CircuitVision" target="_blank">
        <img src="https://img.shields.io/badge/GitHub-Repository-181717?style=plastic&logo=github&logoColor=white" alt="View on GitHub" />
    </a>
</p>

<p align="center">
  <a href="https://github.com/JKc66/CircuitVision/blob/main/LICENSE" target="_blank">
    <img alt="License: Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-green.svg" />
  </a>
  <a href="https://github.com/JKc66/CircuitVision/issues" target="_blank">
    <img alt="Issues" src="https://img.shields.io/github/issues/JKc66/CircuitVision" />
  </a>
  <a href="https://deepwiki.com/JKc66/CircuitVision" target="_blank">
    <img alt="Ask DeepWiki" src="https://deepwiki.com/badge.svg" />
  </a>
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
- [How it works](#how-it-works)
- [The demo](#the-demo)
- [Run it](#run-it)
- [Configuration and limits](#configuration-and-limits)
- [API](#api)
- [Project layout](#project-layout)
- [Example circuits](#example-circuits)
- [Legacy Streamlit app](#legacy-streamlit-app)
- [Training code](#training-code)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)

## Overview

CircuitVision turns images of **electrical circuits** (hand-drawn, photographed or from schematics) into SPICE netlists and gives you the circuit's operating point. It chains **fine-tuned and custom-adapted models**: **YOLOv11** finds the components, an **adapted SAM 2 (Segment Anything Model 2)** traces the wires, custom node analysis connects them, and a **Gemini** vision model reads the component values.

The goal is to automate the tedious manual transcription of circuits, so engineers, students and hobbyists can digitise, understand and simulate them quickly.

## How it works

<p align="center">
  <b>Phase 1: Component Detection</b><br>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="static/Figures/Darkmode_CircuitVision2x_phase1.png">
    <source media="(prefers-color-scheme: light)" srcset="static/Figures/Lightmode_CircuitVision2x_phase1.png">
    <img width="100%" src="static/Figures/Darkmode_CircuitVision2x_phase1.png" alt="Phase 1: Component Detection">
  </picture>
  <b>Phase 2: Topology Analysis</b><br>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="static/Figures/Darkmode_CircuitVision2x_phase2.png">
    <source media="(prefers-color-scheme: light)" srcset="static/Figures/Lightmode_CircuitVision2x_phase2.png">
    <img width="100%" src="static/Figures/Darkmode_CircuitVision2x_phase2.png" alt="Phase 2: Topology Analysis">
  </picture>
  <b>Phase 3: Netlist Generation</b><br>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="static/Figures/Darkmode_CircuitVision2x_phase3.png">
    <source media="(prefers-color-scheme: light)" srcset="static/Figures/Lightmode_CircuitVision2x_phase3.png">
    <img width="100%" src="static/Figures/Darkmode_CircuitVision2x_phase3.png" alt="Phase 3: Netlist Generation">
  </picture>
  <b>Phase 4: Simulation</b><br>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="static/Figures/Darkmode_CircuitVision2x_phase4.png">
    <source media="(prefers-color-scheme: light)" srcset="static/Figures/Lightmode_CircuitVision2x_phase4.png">
    <img width="100%" src="static/Figures/Darkmode_CircuitVision2x_phase4.png" alt="Phase 4: Simulation">
  </picture>
</p>

**Component detection (fine-tuned YOLOv11).** A YOLOv11 model fine-tuned on electrical-circuit datasets finds the components, reaching **mAP-50 of 0.9313**. Non-maximum suppression removes duplicate boxes, and boxes are re-mapped after cropping.

**Cropping and segmentation (YOLO + SAM 2).** The image is first cropped to the area covered by the detected components, which removes background noise. A fine-tuned **SAM 2** then produces a binary mask of the wires; it reaches **98.7% accuracy** on circuit segmentation after training on only 267 images.

**Node and connection analysis.** A custom algorithm takes the wire mask (with component areas removed) and the boxes, finds the connected traces and corners, and turns them into nodes, with fallbacks for hard images.

**Netlist generation in two stages.**
1. A *valueless* netlist is written from the detected components and how they connect.
2. An image with each component numbered is sent to a Gemini vision model (through OpenRouter), which reads each component's type and value (10 kΩ, 100 µF, 12 V…) and cross-checks YOLO's classes. The result is filtered into a SPICE-ready netlist.

**Simulation.** DC operating point or AC analysis at a chosen frequency, run with ngspice through PySpice.

## The demo

The web demo at **[circuitvision.jawadk.me](https://circuitvision.jawadk.me)** is a FastAPI server (`api/`) with a Solid.js page (`web/`).

- **Upload or pick an example.** Drop, paste or choose a JPG, PNG or WebP image up to 8 MB. EXIF rotation is applied first, as phones often store photos sideways.
- **Watch it work.** A wait screen shows each pipeline stage with its timing, a progress bar, your place in the queue with an ETA, and a short quiz while SAM 2 traces the wires (about 16 s on a 4-core ARM CPU).
- **Look inside.** The results have four tabs: *Overview* (detections, component table, timings), *Nodes* (SAM 2 mask, contours, node map and other debug images), *Netlist* (valueless netlist, then **Get component values** for the final netlist) and *Simulation* (DC or AC, chosen automatically; you can edit the netlist before running it).
- **Share.** Every result has a link; results are cached on disk by image hash, so a repeat or an example opens instantly.

`src/` is the same pipeline code the original Streamlit app uses, unchanged. `api/st_shim.py` stands in for the `streamlit` module so the pipeline's `st.*` calls are captured instead of drawn, and `api/pipeline.py` runs the steps in the same order as `app.py`.

## Run it

You need the model weights and an OpenRouter API key.

```bash
python download_models.py          # fills models/YOLO and models/SAM2 (~1.7 GB)
echo "OPENROUTER_API_KEY=..." > .env
```

### Docker (recommended)

```bash
docker compose up -d --build       # http://127.0.0.1:8502
```

The image holds the code and dependencies; `./models` is mounted read-only and results are cached in `./cache`. The first start loads the models (about 20 s) and then analyses the example circuits once, so they open instantly.

### Without Docker

Needs Python 3.12, [uv](https://docs.astral.sh/uv/) and ngspice (`apt install ngspice libngspice0-dev`).

```bash
uv sync
uv run uvicorn api.server:app --host 127.0.0.1 --port 8502
```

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
| `GEMINI_API_KEY` | *(optional)* | Extra direction hints for sources; skipped when unset |
| `CV_TORCH_THREADS` | `4` in compose | CPU threads for torch; set to your core count |
| `CV_IP_HEADER` | `cf-connecting-ip,x-forwarded-for` | Headers holding the visitor's IP, first match wins |
| `CV_MAX_UPLOAD_MB` | `8` | Upload size limit |
| `CV_QUEUE_MAX` | `6` | Analyses waiting in the queue before new ones are turned away |
| `CV_IP_ANALYZE_PER_HOUR` | `8` | New analyses per visitor per hour |
| `CV_GLOBAL_ANALYZE_PER_HOUR` | `60` | New analyses on the whole demo per hour |
| `CV_IP_NETLIST_PER_HOUR` | `8` | Value-reading (LLM) calls per visitor per hour |
| `CV_GLOBAL_LLM_PER_DAY` | `150` | Value-reading calls on the whole demo per day |
| `CV_IP_SIM_PER_HOUR` | `60` | Simulations per visitor per hour |
| `CV_PORT` | `8502` | Host port in `docker-compose.yml` (bound to 127.0.0.1) |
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
| `GET /api/results/{hash}` | A cached result: netlists, components, timings and image URLs |
| `GET /api/results/{hash}/img/{name}.png` | Pipeline images (annotated detections, SAM 2 mask, node map…) |
| `POST /api/results/{hash}/final` | Reads component values with the vision model and returns the final netlist (cached) |
| `POST /api/results/{hash}/simulate` | JSON `{netlist, frequency, edited}`. DC operating point or AC analysis |

## Project layout

```
api/            FastAPI server, queue, cache, limits, Streamlit stand-in
  server.py       routes, rate limits, job queue, disk cache
  pipeline.py     runs src/ in app.py's step order
  st_shim.py      fake `streamlit` module that captures st.* output
web/            Solid.js + Vite page (web/dist is the built page)
src/            the CircuitVision pipeline (detection, SAM 2, nodes, netlist, SPICE)
examples/       example gallery (examples.json + images)
tools/          prepare_examples.py: fetch and test example candidates
models/         configs/ is tracked; weights come from download_models.py
app.py          the original Streamlit app (legacy)
static/         images and figures for the README and the legacy app
```

## Example circuits

The gallery lives in `examples/examples.json`. Images from Wikimedia Commons are used under their licences:

| Example | Source and licence |
|---|---|
| Hand-drawn DC circuit | CircuitVision team |
| Battery and three resistors | [DC circuit 3 resistors 1 voltage source.svg](https://commons.wikimedia.org/wiki/File:DC_circuit_3_resistors_1_voltage_source.svg), Guy vandegrift, CC0 |
| Series RC with an AC source | [AC Source-R-C-Branches.svg](https://commons.wikimedia.org/wiki/File:AC_Source-R-C-Branches.svg), Pierre5018, CC BY-SA 4.0 |
| Two sources, three resistors | [Superposition Example.svg](https://commons.wikimedia.org/wiki/File:Superposition_Example.svg), Ea91b3dd, CC BY-SA 3.0 |

To try new candidates: add Commons file names to `CANDIDATES` in `tools/prepare_examples.py`, then run `python tools/prepare_examples.py fetch` (keeps only public-domain, CC0, CC BY and CC BY-SA files, with credit lines) and `python tools/prepare_examples.py test` (runs each through the real pipeline). Add the good ones to `examples.json`; after a restart they are analysed once and cached.

## Legacy Streamlit app

The original Streamlit app (`app.py`, `.streamlit/`, `packages.txt`) still works from the same image:

```bash
docker compose --profile legacy up -d web     # http://127.0.0.1:8501
# or: uv run streamlit run app.py
```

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
