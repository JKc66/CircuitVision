import { createSignal, createMemo, createEffect, onCleanup, For, Show } from "solid-js";
import { QUESTIONS, shuffled } from "./quiz";
import LoadingImage from "./LoadingImage";

// Share of a typical run each stage takes (SAM 2 dominates on CPU).
const WEIGHTS = { detect: 0.03, segment: 0.8, reclassify: 0.02, enrich: 0.03, annotate: 0.02, nodes: 0.06, netlist: 0.04 };

const HINTS = {
  detect: "YOLOv11 is spotting resistors, sources and the other parts.",
  segment: "SAM 2 is tracing every wire. This is the longest step.",
  reclassify: "Checking which terminals are really sources.",
  enrich: "Working out which way each source points.",
  annotate: "Drawing labels on the parts it found.",
  nodes: "Grouping the wires into electrical nodes.",
  netlist: "Writing the SPICE netlist.",
};

function fmt(s) {
  return `${s.toFixed(1)}s`;
}

export default function WaitScreen(props) {
  const [now, setNow] = createSignal(performance.now());
  const tick = setInterval(() => setNow(performance.now()), 100);
  onCleanup(() => clearInterval(tick));

  // Track when the current stage started, on this device.
  const [stageStart, setStageStart] = createSignal(performance.now());
  let lastStage = null;
  createEffect(() => {
    const s = props.job?.stage;
    if (s !== lastStage) {
      lastStage = s;
      setStageStart(performance.now());
    }
  });

  const status = () => props.job?.status || "queued";
  const stages = () => props.job?.stages || [];
  const done = () => props.job?.stages_done || {};
  const expected = () => props.job?.expected || 26;

  const progress = createMemo(() => {
    if (status() === "queued") return 0.02;
    let p = 0;
    for (const s of stages()) {
      if (done()[s.key] !== undefined) p += WEIGHTS[s.key] || 0;
    }
    const cur = props.job?.stage;
    if (cur && done()[cur] === undefined) {
      const w = WEIGHTS[cur] || 0.05;
      const spent = (now() - stageStart()) / 1000;
      const share = Math.min(0.95, spent / Math.max(0.5, expected() * w));
      p += w * share;
    }
    return Math.min(0.99, Math.max(0.02, p));
  });

  const stageState = (key) => {
    if (done()[key] !== undefined) return "done";
    if (props.job?.stage === key && status() === "running") return "active";
    return "todo";
  };

  return (
    <div class="wait">
      <div class="wait-main">
        <div class="scan-frame">
          <Show when={props.preview} fallback={<div class="scan-placeholder" />}>
            <LoadingImage src={props.preview} alt="Your circuit" eager />
          </Show>
          <div class="scan-grid" />
          <div class="scan-line" />
          <div class="reticle" />
          <span class="corner tl" /><span class="corner tr" /><span class="corner bl" /><span class="corner br" />
        </div>

        <div class="wait-side">
          <h2>
            <Show when={status() === "queued"} fallback={<>Analysing <span class="dots" /></>}>
              In line <span class="dots" />
            </Show>
          </h2>

          <Show when={status() === "queued"}>
            <p class="muted">
              {props.job?.position > 0
                ? `You're number ${props.job.position + 1} in line, about ${props.job.eta}s to go.`
                : `You're next, about ${props.job?.eta ?? 30}s to go.`}
            </p>
          </Show>
          <Show when={props.job?.models === "loading"}>
            <p class="muted">The models are warming up, so this first run takes a little longer.</p>
          </Show>

          <div class="progress" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow={Math.round(progress() * 100)}>
            <div class="progress-fill" style={{ width: `${progress() * 100}%` }} />
          </div>

          <ol class="stages">
            <For each={stages()}>
              {(s) => (
                <li class={stageState(s.key)}>
                  <span class="stage-mark" aria-hidden="true" />
                  <span class="stage-label">{s.label}</span>
                  <span class="stage-time">
                    <Show when={stageState(s.key) === "done"}>{fmt(done()[s.key])}</Show>
                    <Show when={stageState(s.key) === "active"}>{fmt((now() - stageStart()) / 1000)}</Show>
                  </span>
                </li>
              )}
            </For>
          </ol>
          <p class="hint">{HINTS[props.job?.stage] || "Getting your image ready."}</p>
          <button class="btn secondary small" onClick={props.onCancel}>Start over</button>
        </div>
      </div>

      <div class="wait-extra">
        <CurrentFlow />
        <Quiz />
      </div>
    </div>
  );
}

function CurrentFlow() {
  const path = "M40 150 V40 H300 V150 Z";
  return (
    <div class="card flow">
      <svg viewBox="0 0 340 190" role="img" aria-label="Current flowing around a simple circuit">
        <path d={path} class="wire" />
        {/* battery on the left */}
        <rect x="28" y="82" width="24" height="26" class="gap" />
        <line x1="22" y1="86" x2="58" y2="86" class="part" />
        <line x1="30" y1="100" x2="50" y2="100" class="part thick" />
        <text x="62" y="98" class="lbl">9V</text>
        {/* resistor on top */}
        <rect x="140" y="30" width="60" height="20" class="gap" />
        <polyline points="140,40 146,30 156,50 166,30 176,50 186,30 196,50 200,40" class="part" />
        <text x="150" y="22" class="lbl">1kΩ</text>
        {/* resistor on the right */}
        <rect x="290" y="70" width="20" height="60" class="gap" />
        <polyline points="300,70 290,76 310,86 290,96 310,106 290,116 310,126 300,130" class="part" />
        <text x="250" y="104" class="lbl">2kΩ</text>
        <For each={[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]}>
          {(i) => (
            <circle r="3.5" class="electron">
              <animateMotion dur="5s" repeatCount="indefinite" begin={`-${i * 0.5}s`} path={path} />
            </circle>
          )}
        </For>
      </svg>
      <p class="muted small">Current: 9 V / 3 kΩ = 3 mA</p>
    </div>
  );
}

function Quiz() {
  const qs = shuffled(QUESTIONS);
  const [i, setI] = createSignal(0);
  const [picked, setPicked] = createSignal(null);
  const [score, setScore] = createSignal(0);
  const q = () => qs[i() % qs.length];

  const pick = (idx) => {
    if (picked() !== null) return;
    setPicked(idx);
    if (idx === q().c) setScore(score() + 1);
  };
  const next = () => {
    setPicked(null);
    setI(i() + 1);
  };

  return (
    <div class="card quiz">
      <div class="quiz-head">
        <span>Quick quiz while you wait</span>
        <span class="muted">{score()} / {i() + (picked() !== null ? 1 : 0)}</span>
      </div>
      <p class="quiz-q">{q().q}</p>
      <div class="quiz-answers">
        <For each={q().a}>
          {(a, idx) => (
            <button
              class="answer"
              classList={{
                right: picked() !== null && idx() === q().c,
                wrong: picked() === idx() && idx() !== q().c,
              }}
              onClick={() => pick(idx())}
            >
              {a}
            </button>
          )}
        </For>
      </div>
      <Show when={picked() !== null}>
        <div class="quiz-foot">
          <span class="muted">{q().why}</span>
          <button class="btn secondary small" onClick={next}>Next</button>
        </div>
      </Show>
    </div>
  );
}
