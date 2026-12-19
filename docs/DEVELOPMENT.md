# Running and developing CircuitVision

How to run your own server, change the page, and what the server exposes. What the app does is in the [README](../README.md).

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
| `CV_MAX_IMAGE_PIXELS` | `25000000` | Largest image accepted, in pixels |
| `CV_IP_UPLOAD_PER_HOUR` | `30` | Uploads per visitor per hour |
| `CV_QUEUE_MAX` | `6` | Analyses waiting in the queue before new ones are turned away |
| `CV_IP_ANALYZE_PER_HOUR` | `8` | New analyses per visitor per hour |
| `CV_GLOBAL_ANALYZE_PER_HOUR` | `60` | New analyses on the whole demo per hour |
| `CV_IP_NETLIST_PER_HOUR` | `8` | Value-reading (LLM) calls per visitor per hour |
| `CV_GLOBAL_LLM_PER_DAY` | `150` | Value-reading calls on the whole demo per day |
| `CV_IP_SIM_PER_HOUR` | `60` | Simulations per visitor per hour |
| `CV_GLOBAL_SIM_PER_HOUR` | `300` | Simulations on the whole demo per hour |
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
| `GET /api/results/{hash}` | A cached result: netlists, components, timings, image URLs, what was read at each crossing (`crossings`) and source (`directions`), and where each part and its wires sit (`layout`) |
| `GET /api/results/{hash}/img/{name}.png` | Pipeline images (annotated detections, SAM 2 mask, node map…) |
| `POST /api/results/{hash}/final` | Reads component values with the vision model and returns the final netlist (cached) |
| `POST /api/results/{hash}/apply-labels` | Merges values read in the browser with the visitor's own key. Saved if the result has none yet (`saved`) |
| `POST /api/results/{hash}/simulate` | JSON `{netlist, frequency, edited}`. DC operating point or AC analysis |

## How the server runs the pipeline

`src/` is the pipeline from the original Streamlit app, with later fixes. `api/st_shim.py` stands in for the `streamlit` module so the pipeline's `st.*` calls are captured instead of drawn, and `api/pipeline.py` runs the steps in the same order as the original app.

**Pipeline order.** The server runs these stages, which the wait screen shows one by one: finding components (YOLO), tracing the wires (crop, then SAM 2), checking terminals, an optional Gemini direction hint (only with `GEMINI_API_KEY`), labelling parts, connecting nodes (keeping crossing wires apart), and writing the netlist (including the pixel direction reading). Values are read later, when you ask for them. The *Pipeline* tab of every result shows each stage's images and timings. The README figures are drawn by `tools/figures/make_phase_figures.py`.

## Code layout

```
api/            FastAPI server, queue, cache, limits, Streamlit stand-in
  server.py       routes, rate limits, job queue, disk cache
  pipeline.py     runs src/ in the original app's step order
  st_shim.py      fake `streamlit` module that captures st.* output
web/            Solid.js + Vite page (`circuitjs.js` writes the CircuitJS1 XML and `.cir`, `geometryLayout.js` lays the schematic out like the drawing; `web/dist` is the built page)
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
