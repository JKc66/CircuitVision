import { For } from "solid-js";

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
      "Source direction, read from the + sign or arrow",
      "Wires that cross without joining: about 4 in 10 crossings are missed, and those wires are treated as connected",
      "Connections between parts drawn close together",
      "Every value, before you trust an answer",
    ],
  },
  {
    kind: "no",
    title: "Not supported yet",
    items: [
      "Dependent sources, op-amps, transistors and transformers",
      "Switches, diodes and open terminals (a, b) in the SPICE run",
      "Transients over time in the SPICE run; CircuitJS1 can show them",
      "Circuits with only symbols, like R₁ and Vₛ, until you type in numbers",
    ],
  },
];

export default function Limits() {
  return (
    <section class="limits" id="limits">
      <div class="section-head">
        <h2>What it can read</h2>
        <span class="muted">Built for Circuits 1. Circuits 2 comes later.</span>
      </div>
      <div class="limits-grid">
        <For each={GROUPS}>
          {(g) => (
            <div class={`limit ${g.kind}`}>
              <h3>{g.title}</h3>
              <ul>
                <For each={g.items}>{(t) => <li>{t}</li>}</For>
              </ul>
            </div>
          )}
        </For>
      </div>
      <p class="muted small limits-tip">
        For the best result: one circuit per photo, flat paper, even light, a dark pen, and each value written next to its part.
      </p>
    </section>
  );
}
