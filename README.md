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
  <b><a href="https://circuitvision.jawadk.me"><img src="static/icons/play.svg" width="16" height="16" alt="" align="absmiddle"></a>&nbsp;<a href="https://circuitvision.jawadk.me">Try the live demo</a></b> &nbsp;·&nbsp; <b><a href="https://jawadk.me/work/circuitvision/">Read the case study</a></b> &nbsp;·&nbsp; <a href="https://jawadk.me/CircuitVision/">Project page</a>
</p>

<p align="center">
    <a href="https://circuitvision.jawadk.me" target="_blank">
        <img src="https://img.shields.io/badge/Live%20Demo-circuitvision.jawadk.me-00ff7f?style=plastic" alt="Live Demo" />
    </a>
    <a href="https://jawadk.me/CircuitVision/" target="_blank">
        <img src="https://img.shields.io/badge/Project%20page-jawadk.me%2FCircuitVision-1b1f1c?style=plastic" alt="Project page" />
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

- [Overview](#overview) · [What's new](#whats-new-in-december-2026)
- [How it works](#how-it-works): [find the parts](#1-find-the-parts), [trace the wires](#2-trace-the-wires), [write the netlist](#3-write-the-netlist), [simulate](#4-simulate)
- [The demo](#the-demo) · [Run it](#run-it) · [Example circuits](#example-circuits)
- [Training code](#training-code) · [Team](#team) · [Citation](#citation)
- Docs: [limitations](docs/LIMITATIONS.md), [fixes and how they were tested](docs/FIXES.md), [running and developing](docs/DEVELOPMENT.md), [changelog](CHANGELOG.md)

## Overview

CircuitVision turns images of **electrical circuits** (hand-drawn, photographed or from schematics) into SPICE netlists, gives you the circuit's operating point, and lets you edit and simulate the circuit interactively in **CircuitJS1**. It reads IEEE/ANSI and IEC symbols alike. It chains **fine-tuned and custom-adapted models** with plain image processing: **YOLOv11** finds the components, an **adapted SAM 2 (Segment Anything Model 2)** traces the wires, custom node analysis connects them, **OpenCV** reads which way each source points, and a **Gemini** vision model reads the component values.

The goal is to automate the tedious manual transcription of circuits, so engineers, students and hobbyists can digitise, understand and simulate them quickly.

## What's new in December 2026

The project was rebuilt this month. The details and how each fix was tested are in [docs/FIXES.md](docs/FIXES.md) and the [changelog](CHANGELOG.md).

- **A new web app.** The Streamlit app is gone. A FastAPI server with a job queue, a disk cache, share links and rate limits now runs the pipeline, and the page is written in SolidJS 2.0. It runs directly on the VM under PM2, with no Docker.
- **Crossing wires.** Two wires drawn across each other without a dot used to become one node. Now they are kept apart where YOLO finds the crossing: 7 of 7 test photos were wrong before and are right now. YOLO still misses some crossings. [How it works](#crossing-wires).
- **Source direction from the pixels.** The + sign or arrow inside each source is read with image processing (226 of 254 readings right, none wrong), and so is a battery's longer plate (70 of 98, none wrong). The vision model is only the fallback. Sine-wave AC sources are recognised too. [How it works](#source-direction).
- **See every step.** The *Pipeline* tab shows each stage for your own image: the EXIF data, YOLO boxes, the crop window, the SAM 2 mask, the node masks, every crossing and every source with its votes, and the netlist.
- **CircuitJS1 and `.cir`.** The circuit opens in an interactive Falstad CircuitJS1 viewer, laid out like your drawing, and you can download a standard SPICE file. [How it works](#4-simulate).
- **Better value reading.** Gemini 3.8 Flash through OpenRouter (or a Groq model) read 94% of values right on photos by 17 different writers. The examples use checked values and never call the model.
- **Smaller fixes.** A wire no longer attaches to a part it doesn't touch, `1M` is written as `1Meg` (SPICE reads `M` as milli), and the phasor plot uses each phasor's real angle.
- **Your own OpenRouter key.** Optional: values are then read from your browser with your key, outside the demo's quota. The key stays in your browser.
- **Phones and light mode.** An *Open camera* button, a layout that fits phones, and a light theme.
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

**The CircuitJS1 schematic looks like your drawing.** Each part goes where it sits in the photo. Parts drawn a little crooked are straightened, parts that share a wire are lined up, and bridges stay diagonal. Wires leave each part the way it points and join one straight rail. The result is checked against the netlist, and if anything would connect differently a generic layout is used instead.

<p align="center">
  <img width="100%" src="docs/images/circuitjs-layout-before-after.webp" alt="Three hand-drawn circuits: the photo, the generic ladder CircuitJS1 used to show, and the new schematic laid out like the drawing">
</p>


## The demo

Try it at **[circuitvision.jawadk.me](https://circuitvision.jawadk.me)**: upload a JPG, PNG or WebP up to 8 MB, take a photo with *Open camera*, or open one of the nine examples. While it works, a wait screen shows each stage, your place in the queue and a short quiz. The result has five tabs:

| Tab | What it shows |
|---|---|
| *Overview* | The photo, YOLO's boxes, and the confidence and time of each step |
| *Pipeline* | Every stage for your image: EXIF, boxes, crop, wire mask, nodes, each crossing and each source's direction |
| *Netlist* | The netlist without values, then **Get component values** for the final one, and a `.cir` download |
| *Simulation* | DC or AC, chosen for you; the netlist can be edited first |
| *CircuitJS1* | The circuit in Falstad CircuitJS1, laid out like the drawing, to change values, add parts, attach scopes or export |

Every result has a share link, and a repeat or an example opens instantly from the cache.

## Run it

You need Python 3.12, [uv](https://docs.astral.sh/uv/), ngspice (`apt install ngspice libngspice0`), the model weights and an OpenRouter API key.

```bash
python download_models.py          # fills models/YOLO and models/SAM2 (~1.7 GB)
echo "OPENROUTER_API_KEY=..." > .env
uv sync --frozen
.venv/bin/uvicorn api.server:app --host 127.0.0.1 --port 8502
```

Configuration, rate limits, the API, PM2, working on the page and the code layout are in [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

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

## Team

A Senior Design Project in the Electrical Engineering Department at the Islamic University of Madinah, Aug 2024 – May 2025. It won 1st place at the university's AI Hackathon in Nov 2024, and was rebuilt in December 2026.

- **[Mahmoud Sameh](https://github.com/mah-sam)**: the models, YOLOv11 and SAM 2. [LinkedIn](https://www.linkedin.com/in/mah-sam) · [website](https://mahmoud-sameh.me)
- **[Jawad Khan](https://github.com/JKc66)**: the pipeline and the web app. [LinkedIn](https://www.linkedin.com/in/jkc66/) · [website](https://jawadk.me)
- **[Prof. Adel Abdennour](https://iu.edu.sa/f-m400681-0)**, Electrical Engineering, Islamic University of Madinah: our supervisor ([LinkedIn](https://www.linkedin.com/in/adel-benabdennour-66055224b/)). We thank him for his guidance and support throughout this Senior Design Project.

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
