# CircuitVision demo v2 (FastAPI + Solid.js)

- `api/` FastAPI server. Reuses `src/` unchanged through a small Streamlit stand-in (`api/st_shim.py`).
  One analysis runs at a time; results are cached on disk by image hash, so repeats and examples are instant.
- `web/` Solid.js page in the same look. Build: `cd web && npm ci && npm run build` (outputs `web/dist`, served by FastAPI).
- `examples/` example gallery (`examples.json`). `tools/prepare_examples.py fetch|test` pulls freely licensed
  circuits from Wikimedia Commons and runs them through the pipeline to choose good ones.

Limits (env vars, defaults): CV_IP_ANALYZE_PER_HOUR=8, CV_IP_NETLIST_PER_HOUR=8, CV_IP_SIM_PER_HOUR=60,
CV_GLOBAL_ANALYZE_PER_HOUR=60, CV_GLOBAL_LLM_PER_DAY=150, CV_QUEUE_MAX=6, CV_MAX_UPLOAD_MB=8.
Simulation accepts only plain R/C/L/V/I lines (no dot commands), so a visitor can't run ngspice control scripts.

Local UI work without models: `CV_MOCK=1 uvicorn api.server:app --port 8710` and `cd web && npm run dev`.
