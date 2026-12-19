"""CircuitVision demo server: FastAPI API plus the built Solid.js page.

Run:  uvicorn api.server:app --host 127.0.0.1 --port 8502
"""
import hashlib
import json
import logging
import os
import pickle
import queue
import re
import shutil
import threading
import time
import uuid
from collections import deque, OrderedDict

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict, Field

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Before anything reads the environment. Variables that are already set win.
load_dotenv(os.path.join(BASE_DIR, ".env"))

logging.basicConfig(level=os.environ.get("CV_LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("circuitvision.server")

CACHE_DIR = os.environ.get("CV_CACHE_DIR", os.path.join(BASE_DIR, "cache"))
WEB_DIR = os.path.join(BASE_DIR, "web", "dist")
EXAMPLES_DIR = os.path.join(BASE_DIR, "examples")

# Mock mode serves canned results, for working on the page without the models.
MOCK = os.environ.get("CV_MOCK") == "1"
if MOCK:
    from api import mock_pipeline as pipeline
else:
    from api import pipeline

# --- limits (all can be changed with environment variables) -----------------
def _env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default

MAX_UPLOAD_BYTES = _env_int("CV_MAX_UPLOAD_MB", 8) * 1024 * 1024
MAX_IMAGE_PIXELS = _env_int("CV_MAX_IMAGE_PIXELS", 25_000_000)
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
QUEUE_MAX = _env_int("CV_QUEUE_MAX", 6)
IP_UPLOAD_PER_HOUR = _env_int("CV_IP_UPLOAD_PER_HOUR", 30)
IP_ANALYZE_PER_HOUR = _env_int("CV_IP_ANALYZE_PER_HOUR", 8)
IP_NETLIST_PER_HOUR = _env_int("CV_IP_NETLIST_PER_HOUR", 8)
IP_SIM_PER_HOUR = _env_int("CV_IP_SIM_PER_HOUR", 60)
GLOBAL_SIM_PER_HOUR = _env_int("CV_GLOBAL_SIM_PER_HOUR", 300)
GLOBAL_ANALYZE_PER_HOUR = _env_int("CV_GLOBAL_ANALYZE_PER_HOUR", 60)
GLOBAL_LLM_PER_DAY = _env_int("CV_GLOBAL_LLM_PER_DAY", 150)
# Header that holds the visitor's IP. Behind Cloudflare use cf-connecting-ip;
# behind Caddy alone, x-forwarded-for (Caddy overwrites it by default).
IP_HEADERS = [h.strip().lower() for h in
              os.environ.get("CV_IP_HEADER", "cf-connecting-ip,x-forwarded-for").split(",") if h.strip()]

HASH_RE = re.compile(r"^[a-f0-9]{64}$")
IMG_RE = re.compile(r"^[a-z0-9_]{1,40}$")
LABEL_CLASS_RE = re.compile(r"^[a-z0-9._]{1,40}$")
LABEL_DIRS = {"top", "bottom", "left", "right"}


# --- rate limiting -----------------------------------------------------------
class Limiter:
    """Sliding-window counters kept in memory, with periodic cleanup of expired keys."""

    def __init__(self):
        self._hits = {}
        self._expires = {}
        self._last_sweep = time.time()
        self._lock = threading.Lock()

    def _sweep(self, now):
        if now - self._last_sweep < 300 and len(self._hits) < 512:
            return
        self._last_sweep = now
        stale = [k for k, exp in self._expires.items() if exp <= now]
        for k in stale:
            self._hits.pop(k, None)
            self._expires.pop(k, None)

    def check(self, key, limit, window):
        """Returns seconds to wait if over the limit, else records a hit and returns 0."""
        now = time.time()
        with self._lock:
            self._sweep(now)
            q = self._hits.setdefault(key, deque())
            while q and q[0] <= now - window:
                q.popleft()
            if len(q) >= limit:
                return int(q[0] + window - now) + 1
            q.append(now)
            self._expires[key] = max(self._expires.get(key, 0), now + window)
            return 0

    def undo(self, key):
        with self._lock:
            q = self._hits.get(key)
            if q:
                q.pop()
                if not q:
                    self._hits.pop(key, None)
                    self._expires.pop(key, None)

limiter = Limiter()


def client_ip(request: Request) -> str:
    for h in IP_HEADERS:
        v = request.headers.get(h)
        if v:
            return v.split(",")[0].strip()[:64]
    return request.client.host if request.client else "unknown"


def limit_or_429(key, limit, window, what):
    wait = limiter.check(key, limit, window)
    if wait:
        mins = max(1, round(wait / 60))
        raise HTTPException(429, detail=f"Too many {what} for now. Try again in about {mins} min.",
                            headers={"Retry-After": str(wait)})


# --- result cache ------------------------------------------------------------
class Cache:
    """Results on disk, keyed by sha256 of the image, plus a small memory LRU."""

    def __init__(self, root, mem_items=32):
        self.root = root
        os.makedirs(root, exist_ok=True)
        self.mem = OrderedDict()
        self.mem_items = mem_items
        self.lock = threading.Lock()

    def _dir(self, h):
        return os.path.join(self.root, h)

    def has(self, h):
        return os.path.exists(os.path.join(self._dir(h), "summary.json"))

    def save(self, h, summary, images, state):
        d = self._dir(h)
        os.makedirs(d, exist_ok=True)
        for name, png in images.items():
            with open(os.path.join(d, f"{name}.png"), "wb") as f:
                f.write(png)
        with open(os.path.join(d, "state.pkl"), "wb") as f:
            pickle.dump(state, f)
        summary = dict(summary, images=sorted(images.keys()))
        tmp = os.path.join(d, "summary.json.tmp")
        with open(tmp, "w") as f:
            json.dump(summary, f)
        os.replace(tmp, os.path.join(d, "summary.json"))
        orig_png = images.get("original_image")
        if orig_png:
            try:
                _index_fingerprint_bytes(h, orig_png)
            except Exception:
                log.exception("Could not index fingerprint for %s", h)

    def summary(self, h):
        with self.lock:
            if h in self.mem:
                self.mem.move_to_end(h)
                return self.mem[h]
        p = os.path.join(self._dir(h), "summary.json")
        if not os.path.exists(p):
            return None
        with open(p) as f:
            s = json.load(f)
        fp = os.path.join(self._dir(h), "final.json")
        if os.path.exists(fp):
            with open(fp) as f:
                s["final"] = json.load(f)
        with self.lock:
            self.mem[h] = s
            while len(self.mem) > self.mem_items:
                self.mem.popitem(last=False)
        return s

    def state(self, h):
        p = os.path.join(self._dir(h), "state.pkl")
        if not os.path.exists(p):
            return None
        with open(p, "rb") as f:
            return pickle.load(f)  # only files this server wrote

    def save_final(self, h, final, state):
        d = self._dir(h)
        with open(os.path.join(d, "state.pkl"), "wb") as f:
            pickle.dump(state, f)
        with open(os.path.join(d, "final.json"), "w") as f:
            json.dump(final, f)
        with self.lock:
            self.mem.pop(h, None)

    def image_path(self, h, name):
        return os.path.join(self._dir(h), f"{name}.png")

cache = Cache(CACHE_DIR)


# --- job queue -----------------------------------------------------------------
class Job:
    def __init__(self, h, image_bytes, label):
        self.id = uuid.uuid4().hex
        self.hash = h
        self.image_bytes = image_bytes
        self.label = label
        self.status = "queued"
        self.stage = None
        self.stage_started = None
        self.stages_done = {}
        self.created = time.time()
        self.started = None
        self.finished = None
        self.error = None

jobs = {}
jobs_by_hash = {}
job_queue = queue.Queue()
jobs_lock = threading.Lock()
recent_durations = deque([26.0], maxlen=10)


def queue_position(job):
    with jobs_lock:
        waiting = [j for j in jobs.values() if j.status == "queued"]
    waiting.sort(key=lambda j: j.created)
    return next((i for i, j in enumerate(waiting) if j.id == job.id), -1)


def worker():
    while True:
        job = job_queue.get()
        job.status = "running"
        job.started = time.time()

        def on_stage(key):
            now = time.time()
            if job.stage:
                job.stages_done[job.stage] = round(now - job.stage_started, 2)
            job.stage = key
            job.stage_started = now

        try:
            img = pipeline.decode_image(job.image_bytes)
            summary, images, state = pipeline.run_analysis(img, on_stage=on_stage)
            if job.stage:
                job.stages_done[job.stage] = round(time.time() - job.stage_started, 2)
            summary["label"] = job.label
            if hasattr(pipeline, "image_info"):
                summary["image"] = pipeline.image_info(job.image_bytes, img.shape)
            cache.save(job.hash, summary, images, state)
            fill_example(job.hash)
            job.status = "done"
            recent_durations.append(time.time() - job.started)
        except Exception as e:
            log.exception("Analysis failed")
            job.status = "error"
            job.error = "The analysis failed on this image. Try a clearer photo or one of the examples."
            if os.environ.get("CV_DEBUG_ERRORS") == "1":
                job.error += f" ({e})"
        finally:
            job.finished = time.time()
            job.image_bytes = None
            with jobs_lock:
                jobs_by_hash.pop(job.hash, None)
                # forget finished jobs after 30 minutes
                cutoff = time.time() - 1800
                for jid in [k for k, j in jobs.items() if j.finished and j.finished < cutoff]:
                    jobs.pop(jid, None)
            job_queue.task_done()


def fill_example(h):
    """
    Adds the component values to an example from examples/values.json, so the examples never
    need the paid vision model. Does nothing for other images. Returns the final netlist or None.
    """
    ex = next((e for e in EXAMPLES if e["hash"] == h), None)
    if ex is None or not ex.get("values") or not cache.has(h):
        return None
    lock = _acquire_final_lock(h)
    try:
        done = cache.summary(h).get("final")
        if done:
            return done
        try:
            state = cache.state(h)
            labels = pipeline.match_known_values(state, ex["values"])
            if not labels:
                log.error("The parts of example %s don't match examples/values.json", ex["id"])
                return None
            final, new_state = pipeline.run_final_netlist(state, labels)
            cache.save_final(h, final, new_state)
            return final
        except Exception:
            log.exception("Could not fill in example %s", ex["id"])
            return None
    finally:
        _release_final_lock(h, lock)


def warm_examples():
    """Analyses the examples that aren't in the cache yet and fills in the rest."""
    for ex in EXAMPLES:
        if cache.has(ex["hash"]):
            fill_example(ex["hash"])
        else:
            with open(os.path.join(EXAMPLES_DIR, ex["file"]), "rb") as f:
                enqueue(ex["hash"], f.read(), ex["title"])


final_locks = {}
final_lock_refs = {}
final_locks_guard = threading.Lock()


def _acquire_final_lock(h):
    with final_locks_guard:
        lock = final_locks.get(h)
        if lock is None:
            lock = threading.Lock()
            final_locks[h] = lock
        final_lock_refs[h] = final_lock_refs.get(h, 0) + 1
    lock.acquire()
    return lock


def _release_final_lock(h, lock):
    lock.release()
    with final_locks_guard:
        refs = final_lock_refs.get(h, 1) - 1
        if refs <= 0:
            final_lock_refs.pop(h, None)
            final_locks.pop(h, None)
        else:
            final_lock_refs[h] = refs

# --- app ---------------------------------------------------------------------
app = FastAPI(title="CircuitVision", docs_url=None, redoc_url=None, openapi_url=None)


def load_examples():
    p = os.path.join(EXAMPLES_DIR, "examples.json")
    if not os.path.exists(p):
        return []
    with open(p) as f:
        items = json.load(f)
    with open(os.path.join(EXAMPLES_DIR, "values.json")) as f:
        values = json.load(f)
    out = []
    for it in items:
        fp = os.path.join(EXAMPLES_DIR, it["file"])
        if not os.path.exists(fp):
            continue
        with open(fp, "rb") as f:
            data = f.read()
        it = dict(it, hash=image_hash(data), values=values.get(it["id"]))
        out.append(it)
    return out


def image_hash(data: bytes) -> str:
    return hashlib.sha256(pipeline.PIPELINE_VERSION.encode() + b"\0" + data).hexdigest()


EXAMPLES = []


# --- duplicate-image detection (catches re-encodes, resizes, stripped EXIF) ---
fp_index = {}  # hash -> (aspect_ratio, 64x64 uint8 grayscale array)
fp_lock = threading.Lock()
fp_loaded = False


def _image_fingerprint(img_rgb: np.ndarray):
    im = Image.fromarray(img_rgb).convert("L")
    w, h = im.size
    ratio = w / max(1, h)
    g64 = np.asarray(im.resize((64, 64), Image.Resampling.LANCZOS), dtype=np.uint8)
    return (ratio, g64)


def _index_fingerprint_bytes(h: str, img_bytes: bytes):
    img = pipeline.decode_image(img_bytes)
    fp = _image_fingerprint(img)
    with fp_lock:
        fp_index[h] = fp


def _ensure_fp_index():
    global fp_loaded
    with fp_lock:
        if fp_loaded:
            return
        fp_loaded = True
    if not os.path.isdir(CACHE_DIR):
        return
    loaded = {}
    for name in os.listdir(CACHE_DIR):
        if not HASH_RE.match(name):
            continue
        p = os.path.join(CACHE_DIR, name, "original_image.png")
        if not os.path.exists(p):
            continue
        try:
            with Image.open(p) as im:
                rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
            loaded[name] = _image_fingerprint(rgb)
        except Exception:
            log.exception("Could not fingerprint cached image %s", name)
    with fp_lock:
        loaded.update(fp_index)
        fp_index.clear()
        fp_index.update(loaded)


def find_duplicate_hash(img_rgb: np.ndarray) -> str | None:
    """Returns an existing cached hash if img_rgb is visually identical (re-encode/resize)."""
    _ensure_fp_index()
    ratio, g64 = _image_fingerprint(img_rgb)
    g64_f = g64.astype(np.float32)
    with fp_lock:
        items = list(fp_index.items())
    best_h = None
    best_mae = 999.0
    for h, (r2, ref) in items:
        if abs(ratio - r2) > 0.02:
            continue
        diff = np.abs(g64_f - ref.astype(np.float32))
        mae = float(np.mean(diff))
        if mae > 4.0:
            continue
        p99 = float(np.percentile(diff, 99))
        if p99 > 15.0:
            continue
        # One changed digit barely moves the average but shows in a few cells (13+ levels);
        # re-encoding and resizing never move a cell that far (9 at most in our tests).
        if float(diff.max()) > 10.0:
            continue
        if mae < best_mae and cache.has(h):
            best_mae = mae
            best_h = h
    return best_h


def prune_stale_examples(examples_list):
    """Removes old cached runs of built-in examples superseded by a new PIPELINE_VERSION."""
    cur_hashes = {e["hash"] for e in examples_list}
    ex_titles = {e["title"] for e in examples_list}
    if not cur_hashes or not os.path.isdir(CACHE_DIR):
        return 0
    removed = 0
    thumbs_dir = os.path.join(CACHE_DIR, "thumbs")
    for name in os.listdir(CACHE_DIR):
        if not HASH_RE.match(name) or name in cur_hashes:
            continue
        d = os.path.join(CACHE_DIR, name)
        sf = os.path.join(d, "summary.json")
        if not os.path.isdir(d) or not os.path.exists(sf):
            continue
        try:
            with open(sf) as f:
                label = json.load(f).get("label")
        except (OSError, ValueError):
            continue
        if label not in ex_titles:
            continue
        try:
            shutil.rmtree(d)
            thumb = os.path.join(thumbs_dir, f"{name}.webp")
            if os.path.exists(thumb):
                os.remove(thumb)
            removed += 1
        except OSError:
            log.exception("Could not remove stale example cache %s", name)
    if removed:
        log.info("Removed %d stale example cache dir(s)", removed)
    return removed


@app.on_event("startup")
def startup():
    global EXAMPLES
    EXAMPLES = load_examples()
    prune_stale_examples(EXAMPLES)
    threading.Thread(target=worker, daemon=True, name="pipeline-worker").start()
    threading.Thread(target=pipeline.load_analyzer, daemon=True, name="model-loader").start()
    if os.environ.get("CV_WARM_EXAMPLES", "1") == "1":
        threading.Thread(target=warm_examples, daemon=True, name="example-warmer").start()


def enqueue(h, data, label):
    with jobs_lock:
        existing = jobs_by_hash.get(h)
        if existing:
            return existing
        job = Job(h, data, label)
        jobs[job.id] = job
        jobs_by_hash[h] = job
    job_queue.put(job)
    return job


# Photos are 10 to 20 times smaller as WebP. Line drawings and masks are already small as PNG.
WEBP_IMAGES = {"annotated_image", "crop_image", "enum_img", "original_image", "yolo_raw_image"}
# The classes that enumerate_components doesn't number (CircuitAnalyzer.non_components).
UNNUMBERED = {"text", "junction", "crossover", "vss", "explanatory", "circuit"}


def webp_copy(src, dst, max_width=None):
    """Writes a WebP copy of an image once, and returns its path."""
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            if max_width and im.width > max_width:
                im = im.resize((max_width, round(im.height * max_width / im.width)), Image.LANCZOS)
            tmp = f"{dst}.{uuid.uuid4().hex}.tmp"
            im.save(tmp, "WEBP", quality=82)
        os.replace(tmp, dst)
    return dst


def image_size(path):
    try:
        with Image.open(path) as im:  # reads the header only
            return list(im.size)
    except OSError:
        return None


layout_cache = OrderedDict()
layout_cache_lock = threading.Lock()


def _backfill_layout(h, s):
    """Populates layout from state.pkl for cached runs saved before layout metadata existed."""
    needs_summary = "layout" not in s
    final = s.get("final")
    needs_final = isinstance(final, dict) and "layout" not in final
    if not needs_summary and not needs_final:
        return s
    cache_key = (h, bool(final))
    with layout_cache_lock:
        hit = layout_cache.get(cache_key)
        if hit is not None:
            layout_cache.move_to_end(cache_key)
            base_layout, final_layout = hit
        else:
            base_layout = None
            final_layout = None
            try:
                st = cache.state(h)
                if st and hasattr(pipeline, "netlist_layout"):
                    base_layout = pipeline.netlist_layout(st.get("netlist"))
                    if st.get("final_netlist"):
                        final_layout = pipeline.netlist_layout(st.get("final_netlist"))
            except Exception:
                log.exception("Could not backfill layout for %s", h)
            layout_cache[cache_key] = (base_layout, final_layout)
            while len(layout_cache) > 64:
                layout_cache.popitem(last=False)
    if needs_summary and base_layout:
        s["layout"] = base_layout
    if needs_final and final_layout:
        s["final"] = dict(final, layout=final_layout)
    return s


def result_payload(h):
    s = cache.summary(h)
    if s is None:
        return None
    s = dict(s)
    s = _backfill_layout(h, s)
    s["hash"] = h
    names = s.get("images", [])
    s["image_urls"] = {k: f"/api/results/{h}/img/{k}.{'webp' if k in WEBP_IMAGES else 'png'}" for k in names}
    # Lets the page hold each image's space before it loads.
    s["image_sizes"] = {k: image_size(cache.image_path(h, k)) for k in names}
    # The parts as numbered on enum_img, which is what the vision model is asked about.
    parts = [c for c in s.get("components", []) if c["class"] not in UNNUMBERED]
    s["parts"] = [{"n": i, "class": c["class"], "box": c["box"]} for i, c in enumerate(parts, 1)]
    return s


def job_payload(job):
    p = {"id": job.id, "status": job.status, "hash": job.hash, "label": job.label,
         "stage": job.stage, "stages_done": job.stages_done,
         "stages": [{"key": k, "label": l} for k, l in pipeline.STAGES],
         "models": pipeline.analyzer_status()}
    if job.status == "queued":
        pos = queue_position(job)
        p["position"] = pos
        avg = sum(recent_durations) / len(recent_durations)
        p["eta"] = round(avg * (pos + 1 + (1 if _busy() else 0)))
    if job.status == "running":
        p["elapsed"] = round(time.time() - job.started, 1)
        p["expected"] = round(sum(recent_durations) / len(recent_durations), 1)
    if job.status == "done":
        p["result"] = result_payload(job.hash)
    if job.status == "error":
        p["error"] = job.error
    return p


def _busy():
    with jobs_lock:
        return any(j.status == "running" for j in jobs.values())


@app.get("/api/health")
def health():
    return {"models": pipeline.analyzer_status(), "queue": job_queue.qsize(), "mock": MOCK}


@app.get("/api/prompt")
def value_prompt():
    """Returns the value-reader prompt and default OpenRouter model for BYOK browser calls."""
    from src.utils import PROMPT, VALUE_MODEL
    default_model = VALUE_MODEL if ":" not in VALUE_MODEL else "google/gemini-3.8-flash"
    return {"prompt": PROMPT, "default_model": default_model}


@app.get("/api/examples")
def examples():
    return [{"id": e["id"], "title": e["title"], "note": e.get("note", ""),
             "credit": e.get("credit", ""), "image": f"/api/examples/{e['id']}.webp?v={e['hash'][:8]}",
             "cached": cache.has(e["hash"])} for e in EXAMPLES]


@app.get("/api/examples/{example_id}.webp")
def example_thumb(example_id: str):
    ex = next((e for e in EXAMPLES if e["id"] == example_id), None)
    if ex is None:
        raise HTTPException(404)
    p = webp_copy(os.path.join(EXAMPLES_DIR, ex["file"]),
                  os.path.join(CACHE_DIR, "thumbs", f"{ex['hash']}.webp"), max_width=800)
    return FileResponse(p, media_type="image/webp",
                        headers={"Cache-Control": "public, max-age=604800, immutable"})


@app.post("/api/analyze")
async def analyze(request: Request, file: UploadFile | None = File(None), example_id: str | None = Form(None)):
    ip = client_ip(request)
    if example_id:
        ex = next((e for e in EXAMPLES if e["id"] == example_id), None)
        if not ex:
            raise HTTPException(404, "Unknown example.")
        if cache.has(ex["hash"]):
            return {"cached": True, "result": result_payload(ex["hash"])}
        with open(os.path.join(EXAMPLES_DIR, ex["file"]), "rb") as f:
            data = f.read()
        job = enqueue(ex["hash"], data, ex["title"])
        return {"cached": False, "job": job_payload(job)}

    if file is None:
        raise HTTPException(400, "Send an image or pick an example.")
    limit_or_429(f"up:{ip}", IP_UPLOAD_PER_HOUR, 3600, "uploads from you")
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"That image is over {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    if len(data) < 100:
        raise HTTPException(400, "That file is empty.")

    h = image_hash(data)
    if cache.has(h):
        return {"cached": True, "result": result_payload(h)}
    with jobs_lock:
        existing = jobs_by_hash.get(h)
    if existing:
        return {"cached": False, "job": job_payload(existing)}

    try:
        decoded_img = pipeline.decode_image(data)  # reject anything that isn't an image
    except Exception:
        raise HTTPException(415, "That file doesn't look like an image (try JPG or PNG).")

    dup = find_duplicate_hash(decoded_img)
    if dup:
        return {"cached": True, "result": result_payload(dup)}

    if job_queue.qsize() >= QUEUE_MAX:
        raise HTTPException(503, "The demo is busy right now. Try again in a minute, or open an example.")
    limit_or_429(f"an:{ip}", IP_ANALYZE_PER_HOUR, 3600, "analyses from you")
    try:
        limit_or_429("an:global", GLOBAL_ANALYZE_PER_HOUR, 3600, "analyses on the demo")
    except HTTPException:
        limiter.undo(f"an:{ip}")
        raise
    label = os.path.basename(file.filename or "upload")[:80]
    job = enqueue(h, data, label)
    return {"cached": False, "job": job_payload(job)}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(404, "That analysis has expired. Run it again.")
    return job_payload(job)


@app.get("/api/results/{h}")
def get_result(h: str):
    if not HASH_RE.match(h):
        raise HTTPException(404)
    r = result_payload(h)
    if r is None:
        raise HTTPException(404, "No result for that image yet.")
    return r


@app.get("/api/results/{h}/img/{name}.{ext}")
def get_image(h: str, name: str, ext: str):
    if not HASH_RE.match(h) or not IMG_RE.match(name) or ext not in ("png", "webp"):
        raise HTTPException(404)
    p = cache.image_path(h, name)
    if not os.path.exists(p):
        raise HTTPException(404)
    if ext == "webp":
        p = webp_copy(p, p[:-len("png")] + "webp")
    return FileResponse(p, media_type=f"image/{ext}",
                        headers={"Cache-Control": "public, max-age=86400, immutable"})


@app.post("/api/results/{h}/final")
def final_netlist(h: str, request: Request):
    if not HASH_RE.match(h):
        raise HTTPException(404)
    s = cache.summary(h)
    if s is None:
        raise HTTPException(404, "Analyse the image first.")
    if s.get("final"):
        return _backfill_layout(h, dict(s))["final"]
    known = fill_example(h)
    if known:
        return _backfill_layout(h, {"final": known})["final"]
    lock = _acquire_final_lock(h)
    try:  # two clicks on the same image make one model call
        s = cache.summary(h)
        if s.get("final"):
            return s["final"]
        ip = client_ip(request)
        limit_or_429(f"llm:{ip}", IP_NETLIST_PER_HOUR, 3600, "netlist requests from you")
        try:
            limit_or_429("llm:global", GLOBAL_LLM_PER_DAY, 86400, "netlist requests on the demo today")
        except HTTPException:
            limiter.undo(f"llm:{ip}")
            raise
        state = cache.state(h)
        try:
            final, new_state = pipeline.run_final_netlist(state)
        except Exception:
            log.exception("Final netlist failed")
            raise HTTPException(502, "The value reader didn't answer. Try again in a moment.")
        if final.get("vlm_output"):  # a failed read isn't kept, so it can be tried again
            cache.save_final(h, final, new_state)
        return final
    finally:
        _release_final_lock(h, lock)


class LabelItem(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)
    id: str | int
    component_class: str = Field(alias="class")
    value: str | int | float | None = None
    direction: str | None = None


class ApplyLabelsRequest(BaseModel):
    labels: list[LabelItem]


def _normalize_labels(items: list[LabelItem]) -> list[dict]:
    if len(items) > 100:
        raise HTTPException(400, "Too many labels (max 100).")
    out = []
    for item in items:
        cid = str(item.id).strip()
        if not cid.isdigit() or len(cid) > 6:
            raise HTTPException(400, f"Invalid component id: {cid[:16]}")
        cls = item.component_class.strip().lower()
        if not LABEL_CLASS_RE.match(cls):
            raise HTTPException(400, f"Invalid component class: {cls[:40]}")
        val = None
        if item.value is not None:
            s = str(item.value).strip()
            if s.lower() not in ("", "null", "none"):
                if len(s) > 64 or any(ord(ch) < 32 for ch in s):
                    raise HTTPException(400, f"Invalid value for component {cid}.")
                val = s
        direction = None
        if item.direction is not None:
            d = str(item.direction).strip().lower()
            if d and d not in ("null", "none"):
                if d not in LABEL_DIRS:
                    direction = None
                else:
                    direction = d
        out.append({"id": cid, "class": cls, "value": val, "direction": direction})
    return out


@app.post("/api/results/{h}/apply-labels")
def apply_labels(h: str, body: ApplyLabelsRequest, request: Request):
    """Merges client-read (BYOK) component labels into the netlist and saves them to the shared cache if none exists yet."""
    if not HASH_RE.match(h):
        raise HTTPException(404)
    state = cache.state(h)
    if state is None:
        raise HTTPException(404, "Analyse the image first.")
    labels = _normalize_labels(body.labels)
    ip = client_ip(request)
    limit_or_429(f"sim:{ip}", IP_SIM_PER_HOUR, 3600, "netlist updates from you")
    try:
        limit_or_429("sim:global", GLOBAL_SIM_PER_HOUR, 3600, "netlist updates on the demo")
    except HTTPException:
        limiter.undo(f"sim:{ip}")
        raise
    lock = _acquire_final_lock(h)
    try:
        s = cache.summary(h) or {}
        is_example = any(e["hash"] == h for e in EXAMPLES)
        state = cache.state(h) or state
        try:
            final, new_state = pipeline.run_final_netlist(state, labels=labels)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except Exception:
            log.exception("Applying BYOK labels failed")
            raise HTTPException(500, "Could not apply those labels to the netlist.")
        saved = False
        if final.get("vlm_output") and not s.get("final") and not is_example:
            cache.save_final(h, final, new_state)
            saved = True
        return dict(final, saved=saved)
    finally:
        _release_final_lock(h, lock)


class SimRequest(BaseModel):
    netlist: str
    frequency: float = 60.0
    edited: bool = False


sim_cache = OrderedDict()
sim_cache_lock = threading.Lock()


@app.post("/api/results/{h}/simulate")
def simulate(h: str, body: SimRequest, request: Request):
    if not HASH_RE.match(h):
        raise HTTPException(404)
    state = cache.state(h)
    if state is None:
        raise HTTPException(404, "Analyse the image first.")
    freq = min(max(float(body.frequency), 0.01), 1e9)
    key = hashlib.sha256(f"{h}|{body.netlist}|{freq}".encode()).hexdigest()
    with sim_cache_lock:
        if key in sim_cache:
            sim_cache.move_to_end(key)
            return sim_cache[key]
    ip = client_ip(request)
    limit_or_429(f"sim:{ip}", IP_SIM_PER_HOUR, 3600, "simulations from you")
    try:
        limit_or_429("sim:global", GLOBAL_SIM_PER_HOUR, 3600, "simulations on the demo")
    except HTTPException:
        limiter.undo(f"sim:{ip}")
        raise
    try:
        out = pipeline.run_simulation(state, body.netlist, freq, body.edited)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if out.get("plot"):
        import base64
        out["plot"] = "data:image/png;base64," + base64.b64encode(out["plot"]).decode()
    with sim_cache_lock:
        sim_cache[key] = out
        sim_cache.move_to_end(key)
        while len(sim_cache) > 200:
            sim_cache.popitem(last=False)
    return out


# --- static files --------------------------------------------------------------
if os.path.isdir(EXAMPLES_DIR):
    app.mount("/examples", StaticFiles(directory=EXAMPLES_DIR), name="examples")

if os.path.isdir(WEB_DIR):
    app.mount("/assets", StaticFiles(directory=os.path.join(WEB_DIR, "assets")), name="assets")

    @app.api_route("/{path:path}", methods=["GET", "HEAD"])
    def spa(path: str):
        if path.startswith("api/"):
            raise HTTPException(404)
        candidate = os.path.normpath(os.path.join(WEB_DIR, path))
        if path and candidate.startswith(WEB_DIR) and os.path.isfile(candidate):
            return FileResponse(candidate)
        return FileResponse(os.path.join(WEB_DIR, "index.html"),
                            headers={"Cache-Control": "no-cache"})
