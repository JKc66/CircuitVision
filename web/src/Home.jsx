import { createMemo, createSignal, createUniqueId, For, Loading, onSettled, Repeat, Show } from "solid-js";
import { getExamples } from "./api";
import Hero from "./Hero";
import Limits from "./Limits";
import LoadingImage from "./LoadingImage";

const STEPS = [
  {
    num: "01",
    title: "Detect",
    text: "YOLOv11 finds every part.",
    icon: () => (
      <>
        <path d="M4 9V5h4M16 5h4v4M20 15v4h-4M8 19H4v-4" />
        <rect x="8.5" y="8.5" width="7" height="7" />
      </>
    ),
  },
  {
    num: "02",
    title: "Trace",
    text: "SAM 2 maps the wires.",
    icon: () => (
      <>
        <circle cx="5" cy="17" r="2" />
        <circle cx="19" cy="7" r="2" />
        <path d="M7 17h5V7h5" />
      </>
    ),
  },
  {
    num: "03",
    title: "Connect",
    text: "Nodes form a SPICE netlist.",
    icon: () => (
      <>
        <path d="M5 7h14M5 12h10M5 17h12" />
      </>
    ),
  },
  {
    num: "04",
    title: "Simulate",
    text: "Vision reads values; ngspice & CircuitJS1 run it.",
    icon: () => (
      <>
        <path d="M3 12h4l2.5-6 4 12 2.5-6H21" />
      </>
    ),
  },
];

const SkeletonCard = () => (
  <div class="ex-card" aria-hidden="true">
    <div class="ex-thumb shimmer" />
    <div class="ex-text"><i class="bar shimmer" /><i class="bar short shimmer" /></div>
  </div>
);

const CameraIcon = () => (
  <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
    <path d="M4 7h3l2-2h6l2 2h3a1 1 0 0 1 1 1v10a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V8a1 1 0 0 1 1-1z" />
    <circle cx="12" cy="13" r="3.5" />
  </svg>
);

const TOUCH = window.matchMedia("(pointer: coarse)").matches;
const MOBILE =
  /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent) ||
  (navigator.maxTouchPoints > 1 && /Macintosh/i.test(navigator.userAgent));
const NATIVE_CAMERA = MOBILE || !navigator.mediaDevices?.getUserMedia;

export default function Home(props) {
  const examples = createMemo(() => getExamples().catch(() => []));
  const [drag, setDrag] = createSignal(false);
  const [cameraOpen, setCameraOpen] = createSignal(false);
  const fileInputId = createUniqueId();
  const camInputId = createUniqueId();
  let input;
  let cameraInput;

  const onPaste = (e) => {
    const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
    if (item) props.onFile(item.getAsFile());
  };
  onSettled(() => {
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  });

  const openCamera = (e) => {
    e?.stopPropagation();
    if (NATIVE_CAMERA) {
      cameraInput.click();
      return;
    }
    setCameraOpen(true);
  };

  const onActionKeyDown = (target) => (e) => {
    if (!props.busy && (e.key === "Enter" || e.key === " ")) {
      e.preventDefault();
      target()?.click();
    }
  };

  return (
    <div class="home">
      <div class="home-top">
        <Hero />

        <section
          class={["dropzone", { drag: drag(), busy: props.busy }]}
          onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
          onDragLeave={() => setDrag(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDrag(false);
            props.onFile(e.dataTransfer.files?.[0]);
          }}
          onClick={(e) => {
            if (TOUCH || e.target.closest(".drop-actions")) return;
            input.click();
          }}
        >
          <div class="drop-icon" aria-hidden="true">
            <svg viewBox="0 0 48 48" width="40" height="40" fill="none" stroke="currentColor" stroke-width="2">
              <path d="M6 30v10h36V30" />
              <path d="M24 32V8M15 17l9-9 9 9" />
            </svg>
          </div>
          <p class="drop-title">{TOUCH ? "Add a circuit photo" : "Drop a circuit image here"}</p>
          <p class="drop-sub">
            {TOUCH ? "Pick a file or take a photo of a drawing" : "Drop, paste, pick a file, or snap a hand-drawn circuit"} (JPG, PNG, WebP up to 8 MB).
          </p>
          <div class="drop-actions">
            <label
              for={fileInputId}
              class="btn primary small btn-icon"
              role="button"
              tabindex={props.busy ? -1 : 0}
              aria-disabled={props.busy || undefined}
              onClick={(e) => {
                e.stopPropagation();
                if (props.busy) e.preventDefault();
              }}
              onKeyDown={onActionKeyDown(() => input)}
            >
              <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
                <path d="M4 17v2a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-2" />
                <path d="M12 15V4M7 9l5-5 5 5" />
              </svg>
              <span>Choose image</span>
            </label>
            <Show
              when={NATIVE_CAMERA}
              fallback={
                <button
                  type="button"
                  class="btn secondary small btn-icon"
                  disabled={props.busy}
                  onClick={openCamera}
                >
                  <CameraIcon />
                  <span>Open camera</span>
                </button>
              }
            >
              <label
                for={camInputId}
                class="btn secondary small btn-icon"
                role="button"
                tabindex={props.busy ? -1 : 0}
                aria-disabled={props.busy || undefined}
                onClick={(e) => {
                  e.stopPropagation();
                  if (props.busy) e.preventDefault();
                }}
                onKeyDown={onActionKeyDown(() => cameraInput)}
              >
                <CameraIcon />
                <span>Open camera</span>
              </label>
            </Show>
          </div>
        </section>
      </div>

      <input
        ref={input}
        id={fileInputId}
        class="file-input"
        type="file"
        accept="image/png,image/jpeg,image/webp"
        tabindex="-1"
        aria-hidden="true"
        disabled={props.busy}
        onChange={(e) => { props.onFile(e.currentTarget.files?.[0]); e.currentTarget.value = ""; }}
      />
      <input
        ref={cameraInput}
        id={camInputId}
        class="file-input"
        type="file"
        accept="image/*"
        capture="environment"
        tabindex="-1"
        aria-hidden="true"
        disabled={props.busy}
        onChange={(e) => { props.onFile(e.currentTarget.files?.[0]); e.currentTarget.value = ""; }}
      />

      <section class="examples">
        <div class="section-head">
          <h2>Or try an example</h2>
          <span class="muted">Pre-loaded circuits (~5s).</span>
        </div>
        <Loading fallback={<div class="gallery" aria-busy="true"><Repeat count={9}>{() => <SkeletonCard />}</Repeat></div>}>
          <div class="gallery">
            <For each={examples() || []}>
              {(ex) => (
                <button class="ex-card" disabled={props.busy} onClick={() => props.onExample(ex)}>
                  <div class="ex-thumb">
                    <LoadingImage src={ex.image} alt={ex.title} />
                    <Show when={ex.cached}><span class="badge">~5s</span></Show>
                  </div>
                  <div class="ex-text">
                    <strong>{ex.title}</strong>
                    <span>{ex.note}</span>
                    <Show when={ex.credit}><small>{ex.credit}</small></Show>
                  </div>
                </button>
              )}
            </For>
          </div>
        </Loading>
      </section>

      <section class="how" aria-labelledby="how-heading">
        <div class="section-head">
          <h2 id="how-heading">How it works</h2>
          <span class="muted">Photo to simulation in 4 steps. <a href="https://jawadk.me/work/circuitvision/" target="_blank" rel="noopener">Read the case study</a></span>
        </div>
        <ol class="how-grid">
          <For each={STEPS}>
            {(s) => (
              <li class="step">
                <div class="step-head">
                  <span class="step-num">{s.num}</span>
                  <svg class="step-icon" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="square" stroke-linejoin="miter" aria-hidden="true">
                    {s.icon()}
                  </svg>
                </div>
                <div class="step-body">
                  <h3>{s.title}</h3>
                  <p>{s.text}</p>
                </div>
              </li>
            )}
          </For>
        </ol>
      </section>

      <Limits />

      <Show when={cameraOpen()}>
        <CameraModal
          onClose={() => setCameraOpen(false)}
          onCapture={(file) => { setCameraOpen(false); props.onFile(file); }}
          onFallback={() => { setCameraOpen(false); input.click(); }}
        />
      </Show>
    </div>
  );
}

function CameraModal(props) {
  const [facing, setFacing] = createSignal("environment");
  const [ready, setReady] = createSignal(false);
  const [camErr, setCamErr] = createSignal(null);
  let videoRef;
  let stream = null;
  let seq = 0;

  const stopStream = () => {
    if (stream) {
      for (const track of stream.getTracks()) track.stop();
      stream = null;
    }
    if (videoRef) videoRef.srcObject = null;
  };

  const startStream = async (mode) => {
    const id = ++seq;
    stopStream();
    setReady(false);
    setCamErr(null);
    try {
      const s = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: mode }, width: { ideal: 1920 }, height: { ideal: 1080 } },
        audio: false,
      });
      if (id !== seq) {
        for (const t of s.getTracks()) t.stop();
        return;
      }
      stream = s;
      if (videoRef) {
        videoRef.srcObject = s;
        videoRef.play().catch(() => {});
      }
    } catch (err) {
      if (id !== seq) return;
      const msg =
        err?.name === "NotAllowedError"
          ? "Camera permission was denied. Allow access in your browser or choose an image file instead."
          : "No camera is available on this device. Choose an image file instead.";
      setCamErr(msg);
    }
  };

  const flipCamera = () => {
    const next = facing() === "environment" ? "user" : "environment";
    setFacing(next);
    startStream(next);
  };

  const capture = () => {
    if (!videoRef || !videoRef.videoWidth || !videoRef.videoHeight) return;
    const canvas = document.createElement("canvas");
    canvas.width = videoRef.videoWidth;
    canvas.height = videoRef.videoHeight;
    canvas.getContext("2d").drawImage(videoRef, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(
      (blob) => {
        if (!blob) return;
        stopStream();
        props.onCapture(new File([blob], "camera-circuit.jpg", { type: "image/jpeg" }));
      },
      "image/jpeg",
      0.92
    );
  };

  const onKeyDown = (e) => {
    if (e.key === "Escape") {
      stopStream();
      props.onClose();
    }
  };

  onSettled(() => {
    window.addEventListener("keydown", onKeyDown);
    startStream(facing());
    return () => {
      seq += 1;
      window.removeEventListener("keydown", onKeyDown);
      stopStream();
    };
  });

  return (
    <div
      class="cam-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Capture circuit photo"
      onClick={() => { stopStream(); props.onClose(); }}
    >
      <div class="cam-modal" onClick={(e) => e.stopPropagation()}>
        <div class="cam-head">
          <strong>Take a circuit photo</strong>
          <button
            type="button"
            class="link"
            aria-label="Close camera"
            onClick={() => { stopStream(); props.onClose(); }}
          >
            ✕
          </button>
        </div>

        <Show
          when={!camErr()}
          fallback={
            <div class="cam-err">
              <p class="note error">{camErr()}</p>
              <div class="cam-foot">
                <button type="button" class="btn primary small" onClick={props.onFallback}>
                  Choose image instead
                </button>
                <button type="button" class="btn secondary small" onClick={() => { stopStream(); props.onClose(); }}>
                  Cancel
                </button>
              </div>
            </div>
          }
        >
          <div class="cam-view">
            <video
              ref={videoRef}
              class="cam-video"
              autoplay
              playsinline
              muted
              onLoadedMetadata={() => setReady(videoRef?.videoWidth > 0)}
            />
            <span class="corner tl" aria-hidden="true" />
            <span class="corner tr" aria-hidden="true" />
            <span class="corner bl" aria-hidden="true" />
            <span class="corner br" aria-hidden="true" />
          </div>
          <p class="muted small cam-tip">Hold your circuit flat and well-lit inside the frame.</p>
          <div class="cam-foot">
            <button type="button" class="btn secondary small" onClick={flipCamera}>Flip camera</button>
            <div class="cjs-actions">
              <button type="button" class="btn secondary small" onClick={() => { stopStream(); props.onClose(); }}>
                Cancel
              </button>
              <button type="button" class="btn primary small" disabled={!ready()} onClick={capture}>
                Capture &amp; analyse
              </button>
            </div>
          </div>
        </Show>
      </div>
    </div>
  );
}
