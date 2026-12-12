// Short electrical engineering questions to pass the wait. Answers are checked facts.
export const QUESTIONS = [
  { q: "Two 10 Ω resistors in parallel give…", a: ["20 Ω", "5 Ω", "10 Ω", "2.5 Ω"], c: 1, why: "R = (10 × 10) / (10 + 10) = 5 Ω." },
  { q: "12 V across a 4 Ω resistor drives a current of…", a: ["48 A", "0.33 A", "3 A", "8 A"], c: 2, why: "Ohm's law: I = V / R = 12 / 4 = 3 A." },
  { q: "As frequency goes up, a capacitor's reactance…", a: ["goes down", "goes up", "stays the same", "becomes negative resistance"], c: 0, why: "Xc = 1 / (2πfC), so it falls as f rises." },
  { q: "Kirchhoff's current law says that at a node…", a: ["voltages add to zero", "current in equals current out", "power is conserved", "resistance is constant"], c: 1, why: "Charge doesn't pile up at a node." },
  { q: "The unit of inductance is the…", a: ["farad", "weber", "henry", "siemens"], c: 2, why: "Named after Joseph Henry." },
  { q: "3 A through a 2 Ω resistor dissipates…", a: ["6 W", "18 W", "1.5 W", "12 W"], c: 1, why: "P = I²R = 9 × 2 = 18 W." },
  { q: "In a balanced Wheatstone bridge, the current through the middle branch is…", a: ["maximum", "half the supply current", "zero", "equal to the battery current"], c: 2, why: "Both sides sit at the same potential, so no current flows across." },
  { q: "At DC steady state, a capacitor acts like…", a: ["a short circuit", "an open circuit", "a resistor", "a voltage source"], c: 1, why: "Once charged, no DC current flows through it." },
  { q: "At DC steady state, an inductor acts like…", a: ["an open circuit", "a short circuit", "a current source", "a capacitor"], c: 1, why: "With no change in current, there's no voltage across it." },
  { q: "SPICE stands for Simulation Program with…", a: ["Integrated Circuit Emphasis", "Instant Circuit Evaluation", "Integrated Component Engine", "Inductive Circuit Estimation"], c: 0, why: "It came out of UC Berkeley in the early 1970s." },
  { q: "10 V across 1 kΩ and 4 kΩ in series. The 4 kΩ resistor drops…", a: ["2 V", "4 V", "8 V", "10 V"], c: 2, why: "Voltage divider: 10 × 4 / (1 + 4) = 8 V." },
  { q: "Three 3 Ω resistors in series add up to…", a: ["1 Ω", "3 Ω", "6 Ω", "9 Ω"], c: 3, why: "Series resistances simply add." },
];

export function shuffled(list) {
  const a = [...list];
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}
