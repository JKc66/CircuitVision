# Changelog

Newest first. How each fix from December 2026 was tested is in [docs/FIXES.md](docs/FIXES.md). When a change makes old cached results wrong, `PIPELINE_VERSION` in `api/pipeline_common.py` goes up and every image is analysed again.

## 19 December 2026

**The CircuitJS1 schematic**
- It is laid out like the drawing. Before, every circuit became a generic ladder built from the netlist alone. Crooked parts are straightened, parts on one wire line up, bridges stay diagonal, and wires run as straight rails. See [docs/FIXES.md](docs/FIXES.md#19-december-2026).
- Results carry a `layout` field: each part's box and where its wires touch it. Older cached results get it when they are opened.

**The app**
- Use your own OpenRouter key to read values, from the *API key* button in the header. The key stays in your browser and the request goes straight to OpenRouter.
- Values read with your own key are saved with the result if it has none yet, so its share link opens complete. Example values are never replaced.
- A photo that was only re-saved or resized opens the existing result instead of running again. One changed digit counts as a new circuit.

**The server**
- Limits on uploads and simulations per hour and on image size, and rate-limit counters are cleaned up.
- Cached runs of the examples from older pipeline versions are removed at start-up.

## 15 December 2026

**Reading the drawing**
- Battery polarity is read from the pixels: the longer end plate is +. 70 of 98 readings right on hand-drawn CGHD batteries, none wrong. The vision model is only the fallback.
- The docs now say that IEEE/ANSI and IEC/DIN symbols are both read, as CGHD contains both.

**The app**
- New *Pipeline* tab, one card per stage with its images, facts and time: image details and EXIF, YOLO boxes, the crop window, the SAM 2 mask, the nodes, each crossing, each source's direction, and the numbered parts.
- Source directions and crossings are drawn by the page in its own font and theme, with each vote shown as a bar. After the values are read, each source says whether the pixels or the vision model set its direction.
- Light mode, set by the system or the header button.
- New *Crossing wires* example.

**Docs and pages**
- The README phase figures are redrawn from a real run, with every step of each phase numbered.
- The README has a "What's new" section and links the live demo, the [case study](https://jawadk.me/work/circuitvision/) and the [project page](https://jawadk.me/CircuitVision/).
- `index.html` is the project page at jawadk.me/CircuitVision/.
- Running and developing the app moved to [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

`PIPELINE_VERSION` 8.

## 14 December 2026

**Fixes**
- Wires no longer attach to a part they don't touch.
- Crossing wires stay two nodes where YOLO finds the crossing.
- `1M` is written as `1Meg`, because SPICE reads `M` as milli.
- The phasor plot uses each phasor's real angle.
- Failed value requests are no longer cached.

**Reading the drawing**
- Source direction is read from the + sign or arrow with image processing (226 of 254 readings right, none wrong), and the vision model is only the fallback.
- Sine-wave AC sources are recognised.

**Values**
- Gemini 3.8 Flash through OpenRouter, or a Groq model (`CV_VALUE_MODEL`).
- The examples use checked values from `examples/values.json` and never call a model.

**The app**
- CircuitJS1 viewer and `.cir` download.
- *Open camera* on phones, and a layout that fits phones.
- A "What it can read" section.
- Footer links.
- Images shimmer until they load and are sent as WebP.
- Upgraded to SolidJS 2.0 and Vite 8.

**Examples:** hand-drawn photos, a three-mesh AC circuit, a flipped source, a sideways source and a Wheatstone bridge.

## 12 December 2026: version 2

**New stack**
- The Streamlit app is replaced by a FastAPI server, with a job queue, a disk cache, share links and rate limits.
- The page is written in Solid.js.
- The server runs directly on the VM under PM2, with no Docker.

**Removed:** the legacy Streamlit app and its unused files.

## June 2025

- Streamlit app polish: tabbed results, dark mode, a loader, timing tables and a footer.
- README figures and logo.

## May 2025: version 1

The first full pipeline, built for the Senior Design Project.

**Detection**
- YOLO boxes, with non-maximum suppression by confidence.
- Photos are turned upright from their EXIF data.

**Wires and nodes**
- A fine-tuned SAM 2 paints the wires.
- Node analysis finds wire ends from the pixels. It replaced Harris corner detection.

**Cropping**
- The image is cropped to the main cluster of YOLO boxes, junctions included.
- The crop is widened to keep nearby value labels.
- Every box is moved into the crop.

**Values**
- A two-stage netlist: first the parts and nodes, then Gemini reads each numbered part's type and value.
- Lines with missing values are removed.
- AC sources that YOLO calls a terminal are handled.

**Simulation:** DC and AC analysis with ngspice through PySpice.

**The app**
- A Streamlit app that analyses as soon as an image is uploaded.
- Example images.
- Debug views of each step.
