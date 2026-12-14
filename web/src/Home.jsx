import { createResource, createSignal, For, Show, onMount, onCleanup } from "solid-js";
import { getExamples } from "./api";

export default function Home(props) {
  const [examples] = createResource(getExamples);
  const [drag, setDrag] = createSignal(false);
  let input;

  const onPaste = (e) => {
    const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
    if (item) props.onFile(item.getAsFile());
  };
  onMount(() => window.addEventListener("paste", onPaste));
  onCleanup(() => window.removeEventListener("paste", onPaste));

  return (
    <div class="home">
      <div class="home-top">
        <section class="hero">
          <img src="/banner.png" alt="CircuitVision: simulate your electrical circuit diagram" width="1536" height="622" />
        </section>

        <section
          class="dropzone"
          classList={{ drag: drag(), busy: props.busy }}
          onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
          onDragLeave={() => setDrag(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDrag(false);
            props.onFile(e.dataTransfer.files?.[0]);
          }}
          onClick={() => input.click()}
          role="button"
          tabindex="0"
          onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && input.click()}
        >
          <input
            ref={input}
            type="file"
            accept="image/png,image/jpeg,image/webp"
            hidden
            onChange={(e) => { props.onFile(e.currentTarget.files?.[0]); e.currentTarget.value = ""; }}
          />
          <div class="drop-icon" aria-hidden="true">
            <svg viewBox="0 0 48 48" width="40" height="40" fill="none" stroke="currentColor" stroke-width="2">
              <path d="M6 30v10h36V30" />
              <path d="M24 32V8M15 17l9-9 9 9" />
            </svg>
          </div>
          <p class="drop-title">Drop a circuit image here</p>
          <p class="drop-sub">or click to choose one, or paste it. JPG, PNG or WebP, up to 8 MB.</p>
          <span class="drop-cta">Choose an image</span>
        </section>
      </div>

      <section class="examples">
        <div class="section-head">
          <h2>Or try an example</h2>
          <span class="muted">Pre-loaded circuits (~5s).</span>
        </div>
        <Show when={!examples.loading} fallback={<div class="gallery"><div class="ex-card skeleton" /><div class="ex-card skeleton" /><div class="ex-card skeleton" /></div>}>
          <div class="gallery">
            <For each={examples() || []}>
              {(ex) => (
                <button class="ex-card" disabled={props.busy} onClick={() => props.onExample(ex)}>
                  <div class="ex-thumb">
                    <img src={ex.image} alt={ex.title} loading="lazy" />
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
        </Show>
      </section>

      <section class="how">
        <div class="step"><b>1</b><span>YOLOv11 finds each component.</span></div>
        <div class="step"><b>2</b><span>SAM 2 traces the wires.</span></div>
        <div class="step"><b>3</b><span>Nodes become a SPICE netlist.</span></div>
        <div class="step"><b>4</b><span>A vision model reads the values, then ngspice &amp; CircuitJS1 simulate it.</span></div>
      </section>
    </div>
  );
}
