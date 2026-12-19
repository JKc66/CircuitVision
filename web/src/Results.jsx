import { createSignal, createMemo, onSettled, For, Show, Switch, Match } from "solid-js";
import * as api from "./api";
import * as byok from "./byok";
import LoadingImage from "./LoadingImage";
import ValueReader from "./ValueReader";
import { buildCircuitJsXml, buildSpiceFile } from "./circuitjs";

const TABS = [
  ["overview", "Overview"],
  ["pipeline", "Pipeline"],
  ["netlist", "Netlist"],
  ["sim", "Simulation"],
  ["circuitjs", "CircuitJS1"],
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
  crop_image: "Crop window",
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

function downloadText(filename, content) {
  const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

const TOUCH = window.matchMedia("(pointer: coarse)").matches;

// The pipeline's own step names, shortened for the page.
const STEP_NAMES = {
  "YOLO Component Detection": "Detect parts (YOLO)",
  "YOLO-based Image Cropping": "Crop",
  "SAM2 Segmentation on YOLO-Cropped Image": "Trace wires (SAM 2)",
  "SAM2 Segmentation on Original Image": "Trace wires (SAM 2)",
  "Terminal Reclassification": "Check terminals",
  "VLM Direction Enrichment": "Direction hint (Gemini)",
  "Node Analysis": "Connect nodes",
  "Netlist Generation": "Netlist and directions",
};
const stepName = (k) => STEP_NAMES[k] || k;
const kb = (n) => (n > 1024 * 1024 ? `${(n / 1024 / 1024).toFixed(1)} MB` : `${Math.round(n / 1024)} KB`);
const human = (s) => (s || "").replace(/_/g, " ");
const secs = (v) => (v < 0.01 ? "<0.01s" : `${v}s`);
const pretty = (cls) => (cls || "").replace(/[._]/g, " ");

export default function Results(props) {
  const [tab, setTab] = createSignal("overview");
  const [zoom, setZoom] = createSignal(null);
  const [copied, setCopied] = createSignal(false);
  const r = () => props.result;
  const [final, setFinal] = createSignal(() => (r().hash, r().final || null));
  const baseNetlist = () => final()?.netlist_text || r().netlist_valueless || "";
  const [userEdited, setUserEdited] = createSignal(() => (r().hash, false));
  const [editedText, setEditedText] = createSignal("");
  const [freq, setFreq] = createSignal(() => (r().hash, 60));
  const netlistText = () => (userEdited() ? editedText() : baseNetlist());

  const onTextChange = (val) => {
    setUserEdited(true);
    setEditedText(val);
  };

  const resetText = () => {
    setUserEdited(false);
  };

  const edited = () => netlistText().trim() !== baseNetlist().trim();

  const url = (k) => r().image_urls?.[k];

  const maxTime = createMemo(() => Math.max(0.01, ...Object.values(r().timings || {})));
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
          <LoadingImage src={url(p.k)} size={r().image_sizes?.[p.k]} alt={IMAGE_TITLES[p.k]} />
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
            <button role="tab" aria-selected={tab() === key} class={{ active: tab() === key }} onClick={() => setTab(key)}>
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
            <div class="grid2 overview-facts">
              <div class="card">
                <h3>Components found</h3>
                <ul class="bars">
                  <For each={Object.entries(r().stats || {}).sort((a, b) => b[1].count - a[1].count)}>
                    {([cls, s]) => (
                      <li>
                        <span class="bar-label">{pretty(cls)} <b>×{s.count}</b></span>
                        <span class="bar-track"><span style={{ width: `${Math.round(s.avg_conf * 100)}%` }} /></span>
                        <span class="bar-val">{Math.round(s.avg_conf * 100)}%</span>
                      </li>
                    )}
                  </For>
                </ul>
                <p class="muted small bars-note">Bars show YOLO's average confidence.</p>
              </div>
              <div class="card">
                <h3>Time per step</h3>
                <ul class="bars">
                  <For each={Object.entries(r().timings || {})}>
                    {([k, v]) => (
                      <li>
                        <span class="bar-label">{stepName(k)}</span>
                        <span class="bar-track"><span style={{ width: `${Math.max(1.5, (v / maxTime()) * 100)}%` }} /></span>
                        <span class="bar-val">{secs(v)}</span>
                      </li>
                    )}
                  </For>
                </ul>
                <p class="muted small bars-note">
                  Every step's images are in the{" "}
                  <button class="link" onClick={() => setTab("pipeline")}>Pipeline</button> tab.
                </p>
              </div>
            </div>
          </Match>

          <Match when={tab() === "pipeline"}>
            <PipelineTab result={r()} final={final()} Figure={Figure} />
          </Match>

          <Match when={tab() === "netlist"}>
            <NetlistTab
              result={r()}
              final={final()}
              setFinal={(next) => { setFinal(next); setUserEdited(false); }}
              text={netlistText()}
              freq={freq()}
              goSim={() => setTab("sim")}
              goCircuitJs={() => setTab("circuitjs")}
              Figure={Figure}
            />
          </Match>

          <Match when={tab() === "sim"}>
            <SimTab
              result={r()}
              final={final()}
              text={netlistText()}
              onTextChange={onTextChange}
              resetText={resetText}
              edited={edited()}
              freq={freq()}
              onFreqChange={setFreq}
              goNetlist={() => setTab("netlist")}
            />
          </Match>

          <Match when={tab() === "circuitjs"}>
            <CircuitJsTab
              result={r()}
              final={final()}
              text={netlistText()}
              freq={freq()}
              onFreqChange={setFreq}
              goNetlist={() => setTab("netlist")}
              goSim={() => setTab("sim")}
            />
          </Match>
        </Switch>
      </div>

      <Show when={zoom()}>
        <div class="lightbox" onClick={() => setZoom(null)} role="dialog" aria-label={IMAGE_TITLES[zoom()]}>
          <img src={url(zoom())} alt={IMAGE_TITLES[zoom()]} />
          <span class="lightbox-cap">{IMAGE_TITLES[zoom()]} · {TOUCH ? "tap" : "click"} to close</span>
        </div>
      </Show>
    </div>
  );
}

function Stage(props) {
  return (
    <section class={["stage-card", { wide: props.wide }]}>
      <div class="stage-info">
        <div class="stage-title">
          <span class="step-num">{props.num}</span>
          <h3>{props.title}</h3>
          <Show when={props.time != null}><span class="muted small stage-sec">{secs(props.time)}</span></Show>
        </div>
        <p class="muted small">{props.text}</p>
        <Show when={props.facts?.filter(Boolean).length}>
          <ul class="facts">
            <For each={props.facts.filter(Boolean)}>{(f) => <li>{f}</li>}</For>
          </ul>
        </Show>
        {props.extra}
      </div>
      <div class="stage-imgs">{props.children}</div>
    </section>
  );
}

function PipelineTab(props) {
  const r = () => props.result;
  const t = (...keys) => {
    const v = keys.map((k) => r().timings?.[k]).filter((x) => x != null);
    return v.length ? Math.round(v.reduce((a, b) => a + b, 0) * 100) / 100 : null;
  };
  const img = () => r().image || {};
  const crop = () => r().crop || {};
  const exif = () => Object.entries(img().exif || {});
  const size = (s) => (s?.length === 2 ? `${s[0]}×${s[1]}` : null);
  const F = props.Figure;
  const crossings = () => r().crossings || [];
  const order = () =>
    ["input", "detect", "crop", "wires", crossings().length && "crossings", "nodes", (r().directions || []).length && "directions", "netlist"].filter(Boolean);
  const num = (k) => String(order().indexOf(k) + 1).padStart(2, "0");
  return (
    <div class="pipeline">
      <Stage
        num={num("input")}
        title="Input"
        text="The photo as uploaded. Phones often store photos sideways, so the EXIF orientation is applied first."
        facts={[
          img().format && `${img().format} · ${size(img().size)}${img().bytes ? ` · ${kb(img().bytes)}` : ""}`,
          img().used_size && size(img().used_size) !== size(img().size) && `Scaled to ${size(img().used_size)}`,
          img().format && (img().rotated ? "Turned upright from its EXIF data" : "No EXIF rotation needed"),
        ]}
        extra={
          <Show when={exif().length}>
            <details class="mini">
              <summary>EXIF data</summary>
              <table class="table compact">
                <tbody><For each={exif()}>{([k, v]) => <tr><td>{k}</td><td>{v}</td></tr>}</For></tbody>
              </table>
            </details>
          </Show>
        }
      >
        <F k="original_image" />
      </Stage>
      <Stage
        num={num("detect")}
        title="Detect parts"
        time={t("YOLO Component Detection", "Terminal Reclassification")}
        text="YOLOv11 boxes every part, label, junction and crossing. Duplicate boxes are removed by confidence."
        facts={[r().detections && `${r().detections} boxes on the full image`]}
      >
        <F k="yolo_raw_image" />
      </Stage>
      <Stage
        num={num("crop")}
        title="Crop"
        time={t("YOLO-based Image Cropping")}
        text="The image is cut to the main group of parts, widened for nearby value labels, so the next steps see less background."
        facts={[
          crop().applied ? `${size(crop().from)} → ${size(crop().to)}` : r().crop && `Not cropped: ${human(crop().reason) || "no reason given"}`,
          crop().applied && crop().padding != null && `${crop().padding} px padding`,
          crop().applied && `${crop().text_widened} value label${crop().text_widened === 1 ? "" : "s"} widened it`,
        ]}
        extra={
          <Show when={r().image_urls?.crop_image}>
            <p class="legend small">
              <i class="sw amber" />parts <i class="sw violet" />labels that widened it <i class="sw green" />crop
            </p>
          </Show>
        }
      >
        <F k="crop_image" />
      </Stage>
      <Stage
        num={num("wires")}
        title="Trace the wires"
        time={t("SAM2 Segmentation on YOLO-Cropped Image", "SAM2 Segmentation on Original Image")}
        text="A fine-tuned SAM 2 paints every wire. This is nearly all of the run time on the CPU."
      >
        <F k="sam2_output" />
        <F k="contour_image" />
      </Stage>
      <Show when={crossings().length}>
        <Stage
          num={num("crossings")}
          title="Crossing wires"
          wide
          text="Two wires drawn across each other without a dot are one blob in the wire mask. Where YOLO boxed a crossing and exactly four wires enter it, the box is cut out and opposite wires are joined again, so each wire keeps its own node."
          extra={
            <p class="legend small">
              <i class="sw cyan" />one wire <i class="sw orange" />the other wire <i class="sw green" />crossing box
            </p>
          }
        >
          <div class="probe-list">
            <For each={crossings()}>{(c, i) => <CrossingCard c={c} i={i()} result={r()} />}</For>
          </div>
        </Stage>
      </Show>
      <Stage
        num={num("nodes")}
        title="Connect nodes"
        time={t("Node Analysis")}
        text="The parts are cut out of the wire mask. Each piece of wire left is a node, and a part joins the nodes that touch its box."
        facts={[
          `${r().node_count} nodes`,
          r().crossings && (crossings().length ? `${crossings().filter((c) => c.status === "apart").length} of ${crossings().length} crossings kept apart` : "No crossing wires found"),
        ]}
      >
        <F k="node_mask" />
        <F k="enhanced_mask" />
        <F k="connection_points_image" />
        <F k="node_visualization" />
      </Stage>
      <Show when={(r().directions || []).length}>
        <Stage
          num={num("directions")}
          title="Source directions"
          wide
          text="Each source is turned so its wires leave at the top and the bottom. A + is where two strokes cross, a − is one straight stroke, and an arrow is wider at its head. A battery's + is its longer end plate. 24 clean-ups of a source (12 of a battery) vote; without a clear winner the vision model decides, when you get the values."
          extra={
            <p class="legend small">
              <i class="sw cyan" />top wire, circle <i class="sw orange" />bottom wire, − stroke <i class="sw green" />+ crossing, long plate <i class="sw violet" />arrow
            </p>
          }
        >
          <div class="probe-list">
            <For each={r().directions}>{(d) => <SourceCard d={d} result={r()} final={props.final} />}</For>
          </div>
        </Stage>
      </Show>
      <Stage
        num={num("netlist")}
        title="Write the netlist"
        time={t("Netlist Generation")}
        text="One line per part between its two nodes. The numbered image is what the vision model reads the values from."
        extra={
          <Show when={r().netlist_no_direction && r().netlist_no_direction !== r().netlist_valueless}>
            <details class="mini">
              <summary>Netlist before directions</summary>
              <pre class="pre small-pre">{r().netlist_no_direction}</pre>
            </details>
          </Show>
        }
      >
        <F k="enum_img" />
        <pre class="pre netlist-pre">{r().netlist_valueless}</pre>
      </Stage>
    </div>
  );
}

const SOURCE_PICS = [
  ["drawing", "In the drawing"],
  ["upright", "Turned upright"],
  ["strokes", "Strokes, circle"],
  ["marks", "Marks found"],
];
const BATTERY_PICS = [
  ["drawing", "In the drawing"],
  ["upright", "Turned upright"],
  ["strokes", "Strokes"],
  ["marks", "End plates"],
];
const CROSS_PICS = [
  ["drawing", "In the drawing"],
  ["wires", "Wires entering"],
  ["nodes", "Nodes after"],
];

function Pics(props) {
  const r = () => props.result;
  return (
    <div class="probe-pics" style={{ "--n": props.pics.length }}>
      <For each={props.pics}>
        {([k, label]) => (
          <Show when={props.images?.[k] && r().image_urls?.[props.images[k]]}>
            <figure class="figure">
              <LoadingImage src={r().image_urls[props.images[k]]} size={r().image_sizes?.[props.images[k]]} alt={`${props.name}: ${label}`} />
              <figcaption>{label}</figcaption>
            </figure>
          </Show>
        )}
      </For>
    </div>
  );
}

// One row of votes: how many of the clean-ups put the mark at the top, at the bottom, or saw none.
function Votes(props) {
  const pct = (n) => `${(n / Math.max(props.of, 1)) * 100}%`;
  return (
    <li class="vote">
      <span class="vote-label">{props.label}</span>
      <span class="vote-track" title={`${props.needed} of ${props.of} needed`}>
        <span class="vote-top" style={{ width: pct(props.top) }} />
        <Show when={props.bottom != null}><span class="vote-bottom" style={{ width: pct(props.bottom) }} /></Show>
        <i class="vote-need" style={{ left: pct(props.needed) }} />
      </span>
      <span class="vote-val">
        {props.bottom == null ? `${props.top} of ${props.of}` : `${props.top} · ${props.bottom}`}
      </span>
    </li>
  );
}

const BY = {
  pixels: ["ok", "Set from the pixels"],
  model: ["warn", "Set by the vision model"],
  sine: ["info", "Sine wave: no + side"],
  none: ["bad", "Not read: check it against the drawing"],
};

function SourceCard(props) {
  const d = () => props.d;
  const fin = () => (props.final?.sources || []).find((s) => s.uid && s.uid === d().uid);
  const kind = () => {
    const c = fin()?.class || d().class || "";
    return c.startsWith("current") ? "current" : c.startsWith("voltage") || c.startsWith("ac") ? "voltage" : null;
  };
  const v = () => d().votes || {};
  return (
    <article class="probe">
      <header class="probe-head">
        <b>{d().name}</b>
        <Show when={fin() && fin().name !== d().name}><span class="muted small">→ {fin().name}</span></Show>
        <span class="muted small">{pretty(fin()?.class || d().class)}</span>
        <Show when={fin()}>
          <span class={`verdict ${BY[fin().by]?.[0]}`}>{BY[fin().by]?.[1]}</span>
        </Show>
      </header>
      <Pics pics={d().battery ? BATTERY_PICS : SOURCE_PICS} images={d().images} result={props.result} name={d().name} />
      <div class="probe-data">
        <p class="wires small">
          <span><i class="sw cyan" />top wire: node {d().nodes?.top}</span>
          <span><i class="sw orange" />bottom wire: node {d().nodes?.bottom}</span>
        </p>
        <Show when={d().battery}>
          <ul class="votes">
            <Votes label="plate" top={v().plate?.top || 0} bottom={v().plate?.bottom || 0} of={d().cleanings} needed={d().needed} />
          </ul>
          <p class="muted small vote-key">
            <i class="sw cyan" />top <i class="sw orange" />bottom · line: {d().needed} of {d().cleanings} needed
          </p>
          <ul class="readings small">
            <li>
              <span>The long plate is +</span>
              <b class={d().plus_node != null ? "ok" : "warn"}>
                {d().plus_node != null ? `+ on node ${d().plus_node}` : "plates look the same length"}
              </b>
            </li>
          </ul>
        </Show>
        <Show when={d().circle || d().battery} fallback={<p class="note warning small">No circle found in the symbol, so nothing could be read.</p>}>
        <Show when={!d().battery}>
          <ul class="votes">
            <Votes label="+ sign" top={v().plus?.top || 0} bottom={v().plus?.bottom || 0} of={d().cleanings} needed={d().needed} />
            <Votes label="arrow" top={v().arrow?.top || 0} bottom={v().arrow?.bottom || 0} of={d().cleanings} needed={d().needed} />
            <Votes label="sine" top={v().sine || 0} of={d().cleanings} needed={d().needed} />
          </ul>
          <p class="muted small vote-key">
            <i class="sw cyan" />top <i class="sw orange" />bottom · line: {d().needed} of {d().cleanings} needed
          </p>
        </Show>
        </Show>
        <Show when={!d().battery}>
        <ul class="readings small">
          <li class={{ dim: kind() === "current" }}>
            <span>As a voltage source</span>
            <b class={d().sine ? "info" : d().plus_node != null ? "ok" : "warn"}>
              {d().sine ? "sine wave, no + side" : d().plus_node != null ? `+ on node ${d().plus_node}` : "not sure"}
            </b>
          </li>
          <li class={{ dim: kind() === "voltage" }}>
            <span>As a current source</span>
            <b class={d().arrow_node != null ? "ok" : "warn"}>
              {d().arrow_node != null ? `arrow points to node ${d().arrow_node}` : "not sure"}
            </b>
          </li>
        </ul>
        </Show>
      </div>
    </article>
  );
}

const CROSS = {
  apart: ["ok", "Kept apart", "Four wires enter. Opposite wires are joined, so the two wires stay two nodes."],
  joined: ["warn", "Joined again", "Keeping them apart left a wire that reaches fewer than two parts, so the wires must meet here."],
  dot: ["info", "Joined: dot", "A junction dot is drawn on the crossing, so the wires are connected."],
  arms: ["warn", "Left as drawn", "Not exactly four wires enter the box, so it isn't split."],
};

function CrossingCard(props) {
  const c = () => props.c;
  const s = () => CROSS[c().status] || CROSS.arms;
  return (
    <article class="probe">
      <header class="probe-head">
        <b>Crossing {props.i + 1}</b>
        <Show when={c().confidence != null}><span class="muted small">YOLO {Math.round(c().confidence * 100)}%</span></Show>
        <span class={`verdict ${s()[0]}`}>{s()[1]}</span>
      </header>
      <Pics pics={CROSS_PICS} images={c().images} result={props.result} name={`Crossing ${props.i + 1}`} />
      <div class="probe-data">
        <p class="small">{s()[2]}</p>
        <Show when={c().status !== "dot"}>
          <p class="muted small">{c().arms} wire{c().arms === 1 ? "" : "s"} enter the box.</p>
        </Show>
      </div>
    </article>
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

function OpenRouterBar(props) {
  const [showKey, setShowKey] = createSignal(false);
  const [defaultModel, setDefaultModel] = createSignal("google/gemini-3.8-flash");
  onSettled(() => {
    byok.loadPromptConfig().then((cfg) => {
      if (cfg?.default_model) setDefaultModel(cfg.default_model);
    }).catch(() => {});
  });

  return (
    <section class="card byok" aria-label="OpenRouter API key">
      <div class="byok-head">
        <div class="byok-title">
          <h3>OpenRouter key</h3>
          <span class={["chip", { "byok-on": byok.hasOpenrouterKey() }]}>
            {byok.hasOpenrouterKey() ? "Using your key" : "Demo quota"}
          </span>
        </div>
        <Show when={byok.hasOpenrouterKey() || byok.openrouterModel()}>
          <button type="button" class="link small" onClick={byok.clearOpenrouterConfig}>Clear</button>
        </Show>
      </div>
      <div class="byok-fields">
        <label class="byok-field">
          <span>API key</span>
          <div class="byok-secret">
            <input
              type={showKey() ? "text" : "password"}
              placeholder="sk-or-v1-..."
              autocomplete="off"
              spellcheck={false}
              value={byok.openrouterKey()}
              onInput={(e) => byok.setOpenrouterKey(e.currentTarget.value)}
            />
            <button
              type="button"
              class="btn secondary small"
              onClick={() => setShowKey((v) => !v)}
              aria-label={showKey() ? "Hide API key" : "Show API key"}
            >
              {showKey() ? "Hide" : "Show"}
            </button>
          </div>
        </label>
        <label class="byok-field">
          <span>Model (optional)</span>
          <input
            type="text"
            placeholder={defaultModel()}
            autocomplete="off"
            spellcheck={false}
            value={byok.openrouterModel()}
            onInput={(e) => byok.setOpenrouterModel(e.currentTarget.value)}
          />
        </label>
        <Show when={props.showRerun}>
          <button
            type="button"
            class="btn secondary small byok-rerun"
            disabled={!byok.hasOpenrouterKey() || props.loading}
            onClick={props.onRerun}
          >
            {props.loading ? "Reading…" : "Re-read with my key"}
          </button>
        </Show>
      </div>
      <p class="muted small byok-note">
        Stored only in this browser and sent straight to OpenRouter — never to this server. Handy for running multiple experiments or bypassing demo limits.
      </p>
    </section>
  );
}

function NetlistTab(props) {
  const [loading, setLoading] = createSignal(false);
  const [err, setErr] = createSignal(null);
  const [fresh, setFresh] = createSignal(null); // just arrived, being filled in by the reader
  const [usedModel, setUsedModel] = createSignal(null);

  const spice = createMemo(() =>
    buildSpiceFile(props.text, {
      title: props.result.label || "circuitvision",
      freqHz: Number(props.freq) || 60,
    })
  );

  const getFinal = async ({ forceByok = false } = {}) => {
    const useByok = forceByok || byok.hasOpenrouterKey();
    setLoading(true);
    setErr(null);
    setUsedModel(null);
    try {
      let final;
      if (useByok) {
        const res = await byok.readLabelsWithOpenRouter({
          imageUrl: props.result.image_urls?.enum_img,
          apiKey: byok.openrouterKey(),
          model: byok.openrouterModel(),
        });
        final = await api.applyLabels(props.result.hash, res.labels);
        setUsedModel(res.model);
      } else {
        final = await api.getFinalNetlist(props.result.hash);
      }
      if (open && final.vlm_output?.length && props.result.parts?.length) setFresh(final);
      else showFinal(final);
    } catch (e) {
      setErr(e.message);
      setLoading(false);
    }
  };
  const showFinal = (final) => {
    setLoading(false);
    setFresh(null);
    props.setFinal(final);
  };
  // Leaving the tab while the model reads, or while the values fill in, must not lose them.
  let open = true;
  onSettled(() => () => {
    open = false;
    if (fresh()) props.setFinal(fresh());
  });

  return (
    <>
      <div class="grid2">
        <CodeBlock title="Initial netlist (no values yet)" text={props.result.netlist_valueless} />
        <Show
          when={props.final && !loading()}
          fallback={
            <div class="code empty-final">
              <div class="code-head"><span>Final netlist</span></div>
              <div class="final-cta">
                <Show when={!loading()} fallback={<ValueReader result={props.result} values={fresh()?.vlm_output} onDone={() => showFinal(fresh())} />}>
                  <p class="muted">A vision model reads each value (like 10 Ω or 5 V) from the image.</p>
                  <button class="btn primary" onClick={() => getFinal()}>
                    {byok.hasOpenrouterKey() ? "Get component values (your key)" : "Get component values"}
                  </button>
                </Show>
                <Show when={err()}><p class="note error">{err()}</p></Show>
              </div>
            </div>
          }
        >
          <CodeBlock title="Final netlist" text={props.final.netlist_text} />
        </Show>
      </div>
      <Show when={props.final && !loading()}>
        <Show when={usedModel()}>
          <p class="note info">Read with your OpenRouter key ({usedModel()}). Shared cache wasn't modified.</p>
        </Show>
        <Show when={err()}><p class="note error">{err()}</p></Show>
        <For each={props.final.messages || []}>{(m) => <p class={`note ${m.level}`}>{m.text}</p>}</For>
        <div class="netlist-actions">
          <button class="btn secondary" onClick={props.goSim}>Simulate it</button>
          <button class="btn primary" onClick={props.goCircuitJs}>Open in CircuitJS1</button>
          <Show when={spice().errors.length === 0}>
            <button class="btn secondary" onClick={() => downloadText(spice().filename, spice().text)}>
              Download .cir
            </button>
          </Show>
        </div>
      </Show>
      <OpenRouterBar
        showRerun={!!props.final}
        loading={loading()}
        onRerun={() => getFinal({ forceByok: true })}
      />
      <details class="card">
        <summary>Debug: vision model</summary>
        <props.Figure k="enum_img" />
        <Show when={props.final?.vlm_output}>
          <CodeBlock title="Vision model output" text={JSON.stringify(props.final.vlm_output, null, 2)} />
        </Show>
      </details>
    </>
  );
}

function SimTab(props) {
  const [out, setOut] = createSignal(null);
  const [err, setErr] = createSignal(null);
  const [running, setRunning] = createSignal(false);
  let outRef;
  const mode = () => detectMode(props.text);
  const hasNone = () => /\bNone\b/.test(props.text);
  const cjs = createMemo(() => buildCircuitJsXml(props.text, { freqHz: Number(props.freq) || 60 }));
  const spice = createMemo(() =>
    buildSpiceFile(props.text, {
      title: props.result.label || "circuitvision",
      freqHz: Number(props.freq) || 60,
    })
  );

  const run = async () => {
    setRunning(true);
    setErr(null);
    try {
      setOut(await api.simulate(props.result.hash, props.text, Number(props.freq) || 60, props.edited));
      // On narrow screens the results are below the editor, out of sight.
      if (window.matchMedia("(max-width: 820px)").matches) outRef?.scrollIntoView({ behavior: "smooth", block: "start" });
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
            value={props.text}
            onInput={(e) => props.onTextChange(e.currentTarget.value)}
            rows={Math.min(14, Math.max(5, props.text.split("\n").length + 1))}
          />
          <Show when={mode() === "ac"}>
            <label class="field">
              <span>Frequency (Hz)</span>
              <input type="number" min="0.01" step="10" value={props.freq} onInput={(e) => props.onFreqChange(e.currentTarget.value)} />
            </label>
            <p class="muted small">AC runs on the detected netlist, so edits here apply to DC runs only.</p>
          </Show>
          <p class="muted small">Source directions are read from the + signs, arrows and battery plates. Check them against your drawing; to flip one, swap its two node numbers{mode() === "ac" ? " in CircuitJS1 or your own SPICE tool" : ""}.</p>
          <div class="sim-actions">
            <button class="btn primary" disabled={running() || hasNone()} onClick={run}>
              {running() ? "Simulating…" : "Run SPICE analysis"}
            </button>
            <Show when={cjs().errors.length === 0}>
              <a class="btn secondary" href={cjs().url} target="_blank" rel="noopener">Open in CircuitJS1 ↗</a>
            </Show>
            <Show when={spice().errors.length === 0}>
              <button class="btn secondary" onClick={() => downloadText(spice().filename, spice().text)}>Download .cir</button>
            </Show>
            <Show when={props.edited}>
              <button class="link" onClick={props.resetText}>Reset</button>
            </Show>
          </div>
          <Show when={hasNone()}><p class="note error">Replace each "None" with a value to simulate.</p></Show>
          <Show when={err()}><p class="note error">{err()}</p></Show>
        </div>

        <div class="sim-out" ref={outRef}>
          <Show when={out()} fallback={<div class="card muted sim-empty">Results show up here.</div>}>
            <For each={out().messages || []}>{(m) => <p class={`note ${m.level}`}>{m.text}</p>}</For>
            <Table title="Node voltages" data={out().voltages} />
            <Table title="Branch currents" data={out().currents} />
            <Show when={out().plot}>
              <figure class="figure phasors"><img src={out().plot} alt="Phasor diagram" /><figcaption>Voltage and current phasors</figcaption></figure>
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

function CircuitJsTab(props) {
  const [reloadCount, setReloadCount] = createSignal(1);
  const [frameReady, setFrameReady] = createSignal(false);
  const reload = () => {
    setFrameReady(false);
    setReloadCount((n) => n + 1);
  };
  const cjs = createMemo(() => buildCircuitJsXml(props.text, { freqHz: Number(props.freq) || 60 }));
  const spice = createMemo(() =>
    buildSpiceFile(props.text, {
      title: props.result.label || "circuitvision",
      freqHz: Number(props.freq) || 60,
    })
  );

  return (
    <Switch>
      <Match when={!props.final && cjs().errors.length > 0}>
        <div class="note info cjs-gate">
          <span>This netlist has no numeric values yet.</span>
          <div class="cjs-actions">
            <button class="btn primary small" onClick={props.goNetlist}>Get component values</button>
            <button class="btn secondary small" onClick={props.goSim}>Edit netlist values</button>
          </div>
        </div>
      </Match>

      <Match when={cjs().errors.length > 0}>
        <div class="note error cjs-gate">
          <span>{cjs().errors.join(" ")}</span>
          <button class="btn secondary small" onClick={props.goSim}>Edit in Simulation</button>
        </div>
      </Match>

      <Match when={cjs().errors.length === 0}>
        <div class="card cjs-bar">
          <div class="cjs-meta">
            <strong>Interactive CircuitJS1</strong>
            <span class="chip">{cjs().mode === "ac" ? "AC" : "DC"} · {cjs().elementCount} parts</span>
            <Show when={cjs().mode === "ac"}>
              <label class="field inline-field">
                <span>Freq (Hz)</span>
                <input
                  type="number"
                  min="0.01"
                  step="10"
                  value={props.freq}
                  onInput={(e) => props.onFreqChange(e.currentTarget.value)}
                />
              </label>
            </Show>
          </div>
          <div class="cjs-actions">
            <button class="btn secondary small" onClick={reload}>Reload viewer</button>
            <a class="btn secondary small" href={cjs().url} target="_blank" rel="noopener">Open full screen ↗</a>
            <Show when={spice().errors.length === 0}>
              <button class="btn secondary small" onClick={() => downloadText(spice().filename, spice().text)}>
                Download .cir
              </button>
            </Show>
          </div>
        </div>

        <For each={cjs().warnings}>{(w) => <p class="note warning">{w}</p>}</For>

        <Show when={reloadCount()} keyed>
          {(_k) => (
            <div class={["cjs-wrap", { shimmer: !frameReady() }]} aria-busy={!frameReady()}>
            <iframe
              class={["cjs-frame", { ready: frameReady() }]}
              onLoad={() => setFrameReady(true)}
              src={cjs().embedUrl}
              title="Interactive CircuitJS1 Simulator"
              allow="clipboard-read; clipboard-write"
            />
            <Show when={!frameReady()}><span class="cjs-wait muted small">Loading the simulator…</span></Show>
            </div>
          )}
        </Show>

        <p class="muted small cjs-hint">
          Tip: Use the sliders on the right to vary values in real time, toggle Options → Toolbar for the quick-draw icon bar, right-click any part for more scopes, or use File → Export As KiCad Schematic / SPICE Netlist.
        </p>

        <details class="card">
          <summary>Debug: CircuitJS1 XML</summary>
          <CodeBlock title="CircuitJS1 XML" text={cjs().xml} />
        </details>
      </Match>
    </Switch>
  );
}
