import { createSignal, For, onSettled } from "solid-js";

// Keep in step with docs/LIMITATIONS.md. Short on purpose: the details are there.
const GROUPS = [
  {
    kind: "ok",
    title: "Works",
    items: [
      ["Resistors, capacitors, inductors"],
      ["DC and AC sources", "voltage, current, batteries"],
      ["IEEE/ANSI and IEC symbols", "zigzag or box resistors"],
      ["DC operating point"],
      ["AC phasors at one frequency", "j50, -j40, 10:30"],
    ],
  },
  {
    kind: "check",
    title: "Double-check",
    items: [
      ["Source directions", "faint + signs, IEC sources"],
      ["Wires that cross without a dot"],
      ["Parts drawn very close together"],
      ["AC and DC sources together", "DC counts as 0 V in AC"],
      ["Every value it read"],
    ],
  },
  {
    kind: "no",
    title: "Not yet",
    items: [
      ["Dependent sources, op-amps, transistors"],
      ["Diodes, switches, transients", "open them in CircuitJS1"],
      ["Open terminals a, b"],
      ["Symbols without numbers", "R₁, Vₛ"],
    ],
  },
];

export default function Limits() {
  // Three open lists side by side on a wide screen; on a phone they fold to their titles.
  const query = window.matchMedia("(min-width: 821px)");
  const [wide, setWide] = createSignal(query.matches);
  const onChange = (e) => setWide(e.matches);
  onSettled(() => {
    query.addEventListener("change", onChange);
    return () => query.removeEventListener("change", onChange);
  });

  return (
    <section class="limits" id="limits">
      <div class="section-head">
        <h2>What it can read</h2>
        <span class="muted">Built for Circuits 1. Circuits 2 comes later.</span>
      </div>
      <div class="limits-grid">
        <For each={GROUPS}>
          {(g) => (
            <details class={`limit ${g.kind}`} open={wide()}>
              <summary tabindex={wide() ? -1 : 0} onClick={(e) => wide() && e.preventDefault()}><h3>{g.title}</h3></summary>
              <ul>
                <For each={g.items}>{([t, note]) => <li>{t}{note && <small>{note}</small>}</li>}</For>
              </ul>
            </details>
          )}
        </For>
      </div>
      <p class="muted small limits-tip">
        Best with one circuit per photo, flat paper, even light, a dark pen and each value beside its part.{" "}
        <a href="https://github.com/JKc66/CircuitVision/blob/main/docs/LIMITATIONS.md" target="_blank" rel="noopener">All limits</a>
      </p>
    </section>
  );
}
