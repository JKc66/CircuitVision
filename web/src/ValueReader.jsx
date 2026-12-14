import { createMemo, createSignal, For, onSettled, Show } from "solid-js";
import LoadingImage from "./LoadingImage";

const STEP = 1500; // how long the lens stays on a part
const HOLD = 6000; // how long it stays on a part the visitor picked
const REVEAL = 220; // time between two values at the end
const UNITS = { resistor: "Ω", capacitor: "F", inductor: "H", voltage: "V", current: "A" };

const NAMES = {
  "voltage.ac": "AC source",
  "voltage.dc": "DC source",
  "voltage.battery": "battery",
  "voltage.dependent": "dependent source",
  "current.dc": "current source",
  "current.ac": "AC current source",
  "current.dependent": "dependent source",
  "diode.light_emitting": "LED",
  "transistor.bjt": "transistor",
  "transistor.fet": "FET",
  "integrated_circuit.voltage_regulator": "voltage regulator",
  operational_amplifier: "op-amp",
  gnd: "ground",
  unknown: "not sure yet",
};
// "capacitor.unpolarized" is just a capacitor here, but "diode.zener" keeps its kind.
const name = (cls) =>
  NAMES[cls] || (cls || "").replace(/^(resistor|capacitor|inductor)\..*/, "$1").replace(/^diode\.(.*)/, "$1 diode").replace(/[._]/g, " ");
const sentence = (p) =>
  p.class === "unknown" ? `Part ${p.n}: not sure yet` : `Part ${p.n} is ${/^([aeio]|LED|FET)/i.test(name(p.class)) ? "an" : "a"} ${name(p.class)}`;

/** "4" on a resistor reads as "4 Ω", "10:30" as "10∠30°". Anything with its own unit stays as it is. */
function pretty(value, cls) {
  if (value === null || value === undefined || value === "" || value === "None") return "–";
  const v = String(value).replace(/^(.+?):(-?[\d.]+)$/, "$1∠$2°");
  const unit = UNITS[(cls || "").split(".")[0]];
  if (/^-?j|j$/i.test(v)) return `${v} Ω`;
  return unit && /^-?[\d.]+(∠.*)?$/.test(v) ? `${v} ${unit}` : v;
}

/**
 * Shown while the vision model reads the values. The model sees the whole drawing at once and sends
 * everything back together, so the lens is a tour of the parts, not a progress bar.
 * When `values` arrives, they are filled in one by one and `onDone` is called.
 */
export default function ValueReader(props) {
  const parts = () => props.result.parts || [];
  const size = () => props.result.image_sizes?.enum_img || [4, 3];
  const src = () => props.result.image_urls?.enum_img;
  const [at, setAt] = createSignal(0);
  const [shown, setShown] = createSignal(0);
  const [seconds, setSeconds] = createSignal(0);
  const part = () => parts()[at()];
  const started = performance.now();
  let nextMove = started + STEP;
  let nextReveal = 0;
  let finished = false;

  const values = createMemo(() => {
    const out = {};
    for (const v of props.values || []) out[v.id] = v;
    return props.values ? out : null;
  });

  onSettled(() => {
    const timer = setInterval(() => {
      const t = performance.now();
      if (!values()) {
        setSeconds(Math.floor((t - started) / 1000));
        if (t > nextMove && parts().length) {
          setAt((at() + 1) % parts().length);
          nextMove = t + STEP;
        }
      } else if (shown() < parts().length) {
        if (t > nextReveal) {
          const next = shown() + 1;
          setAt(shown());
          setShown(next);
          nextReveal = t + (next === parts().length ? 900 : REVEAL);
        }
      } else if (!finished && t > nextReveal) {
        finished = true;
        props.onDone();
      }
    }, 60);
    return () => clearInterval(timer);
  });

  const pick = (i) => {
    if (values()) return;
    setAt(i);
    nextMove = performance.now() + HOLD;
  };

  const pct = (v, total) => `${(v / total) * 100}%`;
  const place = (box, pad = 0) => {
    const [w, h] = size();
    const x0 = Math.max(0, box[0] - pad);
    const y0 = Math.max(0, box[1] - pad);
    return {
      left: pct(x0, w),
      top: pct(y0, h),
      width: pct(Math.min(w, box[2] + pad) - x0, w),
      height: pct(Math.min(h, box[3] + pad) - y0, h),
    };
  };

  // A square close-up around the part, with room for the value written next to it.
  const closeUp = () => {
    const [w, h] = size();
    const [x0, y0, x1, y1] = part().box;
    const side = Math.min(w, h, Math.max(x1 - x0, y1 - y0) * 2.2);
    const left = Math.min(Math.max(0, (x0 + x1 - side) / 2), w - side);
    const top = Math.min(Math.max(0, (y0 + y1 - side) / 2), h - side);
    return {
      "background-image": `url("${src()}")`,
      "background-size": `${(w / side) * 100}% ${(h / side) * 100}%`,
      "background-position": `${w > side ? (left / (w - side)) * 100 : 0}% ${h > side ? (top / (h - side)) * 100 : 0}%`,
    };
  };

  return (
    <div class={["reader", { filling: !!values() }]}>
      <p class="sr-only" role="status">{values() ? "Values read." : "Reading the component values."}</p>
      <Show when={part()} fallback={<p class="muted small">Reading the component values…</p>}>
        <div class="reader-stage" style={{ "max-width": `${Math.round((300 * size()[0]) / size()[1])}px` }}>
          <LoadingImage src={src()} size={size()} alt="Your circuit with each part numbered" eager />
          <div class="reader-lens" style={place(part().box, 10)} aria-hidden="true" />
          <For each={parts()}>
            {(p, i) => (
              <button
                type="button"
                class="reader-spot"
                style={place(p.box, 4)}
                tabindex={-1}
                aria-label={`Look at part ${p.n}, ${name(p.class)}`}
                onClick={() => pick(i())}
              />
            )}
          </For>
        </div>

        <div class="reader-now">
          <div class="reader-zoom" style={closeUp()} aria-hidden="true" />
          <div>
            <p class="reader-title">
              {values() ? "Got the values" : sentence(part())}
            </p>
            <p class="muted small">
              {values()
                ? "Writing them into the netlist."
                : seconds() < 16
                  ? "The vision model is reading the whole drawing. Tap a part for a closer look."
                  : "Still reading. A busy drawing can take up to a minute."}
            </p>
          </div>
          <span class="reader-time muted">{seconds()}s</span>
        </div>

        <ul class="reader-parts">
          <For each={parts()}>
            {(p, i) => {
              const v = () => (values() && i() < shown() ? values()[p.n] : null);
              return (
                <li>
                  <button type="button" class={{ on: at() === i(), read: !!v() }} onClick={() => pick(i())}>
                    <b>{p.n}</b>
                    <span>{name(v()?.class || p.class)}</span>
                    <Show when={values() && i() < shown()} fallback={<i class="reader-blank" aria-hidden="true" />}>
                      <em>{pretty(v()?.value, v()?.class || p.class)}</em>
                    </Show>
                  </button>
                </li>
              );
            }}
          </For>
        </ul>
      </Show>
    </div>
  );
}
