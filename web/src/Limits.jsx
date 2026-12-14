import { createSignal, For, onSettled } from "solid-js";

// Keep in step with docs/LIMITATIONS.md.
const GROUPS = [
  {
    kind: "ok",
    title: "Works today",
    items: [
      "Resistors, capacitors and inductors",
      "Independent DC and AC voltage sources, batteries and current sources",
      "DC operating point, and AC phasors at one frequency",
      "Simple impedances such as j50 Ω or -j40 Ω",
    ],
  },
  {
    kind: "check",
    title: "Check the result",
    items: [
      "Source direction (read from the + sign or arrow — double-check faint signs)",
      "Wires that cross without joining: about 4 in 10 crossings are missed, and those wires are treated as connected",
      "Connections between parts drawn close together",
      "Mixed AC and DC sources in one circuit (DC sources act as 0 V in AC mode)",
      "Every value, before you trust an answer",
    ],
  },
  {
    kind: "no",
    title: "Not supported yet",
    items: [
      "Dependent sources, op-amps, transistors and transformers",
      "Switches, diodes and open terminals (a, b) in SPICE (diodes open in CircuitJS1)",
      "Transients over time in the SPICE run; CircuitJS1 can show them",
      "Editing netlists in AC SPICE runs (edits apply to DC; edit AC in CircuitJS1)",
      "Circuits with only symbols, like R₁ and Vₛ, until you type in numbers",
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
                <For each={g.items}>{(t) => <li>{t}</li>}</For>
              </ul>
            </details>
          )}
        </For>
      </div>
      <p class="muted small limits-tip">
        For the best result: one circuit per photo, flat paper, even light, a dark pen, and each value written next to its part.
      </p>
    </section>
  );
}
