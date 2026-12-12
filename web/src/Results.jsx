import { createSignal, createMemo, For, Show, Switch, Match } from "solid-js";
import * as api from "./api";

const TABS = [
  ["overview", "Overview"],
  ["nodes", "Nodes"],
  ["netlist", "Netlist"],
  ["sim", "Simulation"],
];

const IMAGE_TITLES = {
  original_image: "Your image",
  annotated_image: "Detected components",
  yolo_raw_image: "Raw YOLO detections",
  sam2_output: "SAM 2 wire mask",
  contour_image: "Wire contours",
  node_visualization: "Final node connections",
  node_mask: "Emptied mask",
  enhanced_mask: "Enhanced mask",
  connection_points_image: "Connection points",
  enum_img: "Image sent to the vision model",
};

const MAG_PHASE = /^[+-]?\d*\.?\d+\s*:\s*[+-]?\d*\.?\d+$/;
function detectMode(text) {
  for (const raw of (text || "").split("\n")) {
    const s = raw.trim();
    if (!s || !/^[a-z]/i.test(s)) continue;
    const up = s.toUpperCase();
    if (up[0] === "V" || up[0] === "I") {
      if (up.includes(" AC ")) return "ac";
      if (s.split(/\s+/).slice(3).some((p) => MAG_PHASE.test(p))) return "ac";
    }
  }
  return "dc";
}

const pretty = (cls) => (cls || "").replace(/[._]/g, " ");

export default function Results(props) {
  const [tab, setTab] = createSignal("overview");
  const [zoom, setZoom] = createSignal(null);
  const [final, setFinal] = createSignal(props.result.final || null);
  const [copied, setCopied] = createSignal(false);
  const r = () => props.result;
  const url = (k) => r().image_urls?.[k];

  const componentCount = createMemo(() =>
    Object.values(r().stats || {}).reduce((n, s) => n + s.count, 0)
  );

  const share = async () => {
    try {
      await navigator.clipboard.writeText(window.location.href);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      /* clipboard blocked */
    }
  };

  const Figure = (p) => (
    <Show when={url(p.k)}>
      <figure class="figure">
        <button class="img-btn" onClick={() => setZoom(p.k)} aria-label={`Enlarge ${IMAGE_TITLES[p.k]}`}>
          <img src={url(p.k)} alt={IMAGE_TITLES[p.k]} loading="lazy" />
        </button>
        <figcaption>{IMAGE_TITLES[p.k]}</figcaption>
      </figure>
    </Show>
  );

  return (
    <div class="results">
      <div class="results-head">
        <div>
          <h1>{r().label || "Your circuit"}</h1>
          <div class="chips">
            <span class="chip">{componentCount()} components</span>
            <span class="chip">{r().node_count} nodes</span>
            <span class="chip">analysed in {r().elapsed}s</span>
          </div>
        </div>
        <div class="head-actions">
          <button class="btn secondary" onClick={share}>{copied() ? "Link copied" : "Copy link"}</button>
          <button class="btn primary" onClick={props.onNew}>Analyse another</button>
        </div>
      </div>

      <Show when={(r().messages || []).length}>
        <div class="notes">
          <For each={r().messages}>{(m) => <p class={`note ${m.level}`}>{m.text}</p>}</For>
        </div>
      </Show>

      <div class="tabs" role="tablist">
        <For each={TABS}>
          {([key, label]) => (
            <button role="tab" aria-selected={tab() === key} classList={{ active: tab() === key }} onClick={() => setTab(key)}>
              {label}
            </button>
          )}
        </For>
      </div>

      <div class="tab-body">
        <Switch>
          <Match when={tab() === "overview"}>
            <div class="grid2">
              <Figure k="original_image" />
              <Figure k="annotated_image" />
            </div>
            <div class="card">
              <h3>Components found</h3>
              <table class="table">
                <thead><tr><th>Type</th><th>Count</th><th>Confidence</th></tr></thead>
                <tbody>
                  <For each={Object.entries(r().stats || {})}>
                    {([cls, s]) => (
                      <tr>
                        <td>{pretty(cls)}</td>
                        <td>{s.count}</td>
                        <td>
                          <div class="conf"><div style={{ width: `${Math.round(s.avg_conf * 100)}%` }} /></div>
                          <span class="muted small">{Math.round(s.avg_conf * 100)}%</span>
                        </td>
                      </tr>
                    )}
                  </For>
                </tbody>
              </table>
            </div>
            <details class="card">
              <summary>Time per step</summary>
              <table class="table">
                <tbody>
                  <For each={Object.entries(r().timings || {})}>
                    {([k, v]) => <tr><td>{k}</td><td>{v}s</td></tr>}
                  </For>
                </tbody>
              </table>
              <Figure k="yolo_raw_image" />
            </details>
          </Match>

          <Match when={tab() === "nodes"}>
            <div class="grid2">
              <Figure k="sam2_output" />
              <Figure k="node_visualization" />
            </div>
            <details class="card">
              <summary>More debug images</summary>
              <div class="grid2">
                <Figure k="contour_image" />
                <Figure k="connection_points_image" />
                <Figure k="node_mask" />
                <Figure k="enhanced_mask" />
              </div>
            </details>
          </Match>

          <Match when={tab() === "netlist"}>
            <NetlistTab result={r()} final={final()} setFinal={setFinal} goSim={() => setTab("sim")} Figure={Figure} />
          </Match>

          <Match when={tab() === "sim"}>
            <SimTab result={r()} final={final()} goNetlist={() => setTab("netlist")} />
          </Match>
        </Switch>
      </div>

      <Show when={zoom()}>
        <div class="lightbox" onClick={() => setZoom(null)} role="dialog" aria-label={IMAGE_TITLES[zoom()]}>
          <img src={url(zoom())} alt={IMAGE_TITLES[zoom()]} />
          <span class="lightbox-cap">{IMAGE_TITLES[zoom()]} · click to close</span>
        </div>
      </Show>
    </div>
  );
}

function CodeBlock(props) {
  const [copied, setCopied] = createSignal(false);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(props.text || "");
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      /* clipboard blocked */
    }
  };
  return (
    <div class="code">
      <div class="code-head">
        <span>{props.title}</span>
        <button class="link" onClick={copy}>{copied() ? "Copied" : "Copy"}</button>
      </div>
      <pre>{props.text || "(empty)"}</pre>
    </div>
  );
}

function NetlistTab(props) {
  const [loading, setLoading] = createSignal(false);
  const [err, setErr] = createSignal(null);

  const getFinal = async () => {
    setLoading(true);
    setErr(null);
    try {
      props.setFinal(await api.getFinalNetlist(props.result.hash));
    } catch (e) {
      setErr(e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <>
      <div class="grid2">
        <CodeBlock title="Initial netlist (no values yet)" text={props.result.netlist_valueless} />
        <Show
          when={props.final}
          fallback={
            <div class="code empty-final">
              <div class="code-head"><span>Final netlist</span></div>
              <div class="final-cta">
                <Show when={!loading()} fallback={<><div class="reader-anim" aria-hidden="true"><span /><span /><span /></div><p class="muted">Reading the component values…</p></>}>
                  <p class="muted">A vision model reads each value (like 10 Ω or 5 V) from the image.</p>
                  <button class="btn primary" onClick={getFinal}>Get component values</button>
                </Show>
                <Show when={err()}><p class="note error">{err()}</p></Show>
              </div>
            </div>
          }
        >
          <CodeBlock title="Final netlist" text={props.final.netlist_text} />
        </Show>
      </div>
      <Show when={props.final}>
        <For each={props.final.messages || []}>{(m) => <p class={`note ${m.level}`}>{m.text}</p>}</For>
        <button class="btn secondary spaced" onClick={props.goSim}>Simulate it</button>
      </Show>
      <details class="card">
        <summary>Debug: vision model</summary>
        <props.Figure k="enum_img" />
        <Show when={props.final?.vlm_output}>
          <CodeBlock title="Vision model output" text={JSON.stringify(props.final.vlm_output, null, 2)} />
        </Show>
      </details>
      <Show when={props.result.netlist_no_direction && props.result.netlist_no_direction !== props.result.netlist_valueless}>
        <details class="card">
          <summary>Debug: netlist without source directions</summary>
          <CodeBlock title="Without directions" text={props.result.netlist_no_direction} />
        </details>
      </Show>
    </>
  );
}

function SimTab(props) {
  const start = () => props.final?.netlist_text || props.result.netlist_valueless || "";
  const [text, setText] = createSignal(start());
  const [freq, setFreq] = createSignal(60);
  const [out, setOut] = createSignal(null);
  const [err, setErr] = createSignal(null);
  const [running, setRunning] = createSignal(false);
  const mode = () => detectMode(text());
  const edited = () => text().trim() !== start().trim();
  const hasNone = () => /\bNone\b/.test(text());

  const run = async () => {
    setRunning(true);
    setErr(null);
    try {
      setOut(await api.simulate(props.result.hash, text(), Number(freq()) || 60, edited()));
    } catch (e) {
      setErr(e.message);
      setOut(null);
    } finally {
      setRunning(false);
    }
  };

  const Table = (p) => (
    <Show when={p.data && Object.keys(p.data).length}>
      <div class="card">
        <h3>{p.title}</h3>
        <table class="table">
          <tbody>
            <For each={Object.entries(p.data)}>{([k, v]) => <tr><td>{k}</td><td class="num">{v}</td></tr>}</For>
          </tbody>
        </table>
      </div>
    </Show>
  );

  return (
    <>
      <Show when={!props.final}>
        <p class="note info">
          This netlist has no values yet.{" "}
          <button class="link" onClick={props.goNetlist}>Get the component values first</button>, or type them in below.
        </p>
      </Show>
      <div class="sim-grid">
        <div class="card">
          <div class="sim-head">
            <h3>Netlist</h3>
            <span class="chip">{mode() === "ac" ? "AC analysis" : "DC operating point"}</span>
          </div>
          <textarea
            class="editor"
            spellcheck={false}
            value={text()}
            onInput={(e) => setText(e.currentTarget.value)}
            rows={Math.min(14, Math.max(5, text().split("\n").length + 1))}
          />
          <Show when={mode() === "ac"}>
            <label class="field">
              <span>Frequency (Hz)</span>
              <input type="number" min="0.01" step="10" value={freq()} onInput={(e) => setFreq(e.currentTarget.value)} />
            </label>
            <p class="muted small">AC runs on the detected netlist, so edits here apply to DC runs only.</p>
          </Show>
          <div class="sim-actions">
            <button class="btn primary" disabled={running() || hasNone()} onClick={run}>
              {running() ? "Simulating…" : "Run SPICE analysis"}
            </button>
            <Show when={edited()}>
              <button class="link" onClick={() => setText(start())}>Reset</button>
            </Show>
          </div>
          <Show when={hasNone()}><p class="muted small">Replace each "None" with a value to simulate.</p></Show>
          <Show when={err()}><p class="note error">{err()}</p></Show>
        </div>

        <div class="sim-out">
          <Show when={out()} fallback={<div class="card muted sim-empty">Results show up here.</div>}>
            <For each={out().messages || []}>{(m) => <p class={`note ${m.level}`}>{m.text}</p>}</For>
            <Table title="Node voltages" data={out().voltages} />
            <Table title="Branch currents" data={out().currents} />
            <Show when={out().plot}>
              <figure class="figure"><img src={out().plot} alt="Phasor diagram" /><figcaption>Voltage and current phasors</figcaption></figure>
            </Show>
            <Show when={out().spice}>
              <details class="card"><summary>SPICE netlist that ran</summary><pre class="pre">{out().spice}</pre></details>
            </Show>
          </Show>
        </div>
      </div>
    </>
  );
}
