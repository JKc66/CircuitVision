import { For } from "solid-js";

// Boxes the "detector" draws over the sketch, in the sketch's own coordinates.
const PARTS = [
  { x: 8, y: 76, w: 44, h: 44 },
  { x: 62, y: 8, w: 60, h: 46 },
  { x: 124, y: 70, w: 50, h: 56 },
];

export default function Hero() {
  return (
    <section class="hero">
      <div class="hero-text">
        <h1>Simulate your electrical circuit diagram</h1>
        <p>
          Take a photo of a hand-drawn circuit. CircuitVision finds the parts, traces the wires,
          reads the values and gives you a circuit you can simulate.
        </p>
      </div>
      <HeroArt />
    </section>
  );
}

export function HeroArt() {
  return (
    <svg
      class="hero-art"
      viewBox="0 18 420 206"
      role="img"
      aria-label="A hand-drawn circuit on paper turning into a waveform on a screen"
    >
      {/* the sketch on paper */}
      <g transform="translate(10 30) rotate(-3 92 90)">
        <rect class="paper-shadow" x="6" y="7" width="184" height="176" />
        <rect class="paper" width="184" height="176" />
        <For each={[28, 52, 76, 100, 124, 148]}>
          {(y) => <line class="paper-rule" x1="0" x2="184" y1={y} y2={y} />}
        </For>
        <g class="ink">
          <path d="M30 80 C29 66 31 54 30 41 C42 39 55 42 66 40 L71 31 L79 50 L87 31 L95 50 L103 31 L111 49 L116 40 C128 41 139 38 149 40 C150 51 148 62 149 74 L140 79 L158 87 L140 95 L158 103 L140 111 L149 118 C148 130 150 141 149 152 C110 154 70 150 31 153 C29 141 31 129 30 116" />
          <path d="M30 80 C42 79 49 88 48 99 C47 110 39 117 29 116 C18 115 12 107 13 97 C14 87 20 80 31 80" />
          <path d="M20 99 C23 88 28 88 31 98 S39 108 42 97" />
        </g>
        <g class="ink-label">
          <text x="76" y="24">1 kΩ</text>
          <text x="56" y="96">9 V</text>
          <text x="84" y="126">2 kΩ</text>
        </g>
        <For each={PARTS}>
          {(p, i) => (
            <rect
              class="detect"
              style={{ "animation-delay": `${i() * 0.35}s` }}
              x={p.x} y={p.y} width={p.w} height={p.h}
            />
          )}
        </For>
      </g>

      {/* signal travelling to the screen */}
      <path class="link-line" d="M206 120 H240" />
      <path class="link-head" d="M234 112 L243 120 L234 128" />

      {/* the simulation screen */}
      <g transform="translate(252 46)">
        <rect class="screen-case" width="158" height="118" />
        <rect class="screen" x="8" y="8" width="142" height="102" />
        <path class="screen-grid" d="M8 34 H150 M8 59 H150 M8 84 H150 M43 8 V110 M79 8 V110 M115 8 V110" />
        <path class="wave" pathLength="100" d="M12 59 C21 14 38 14 46 59 S71 104 80 59 S105 14 114 59 S139 104 147 59" />
        <path class="screen-case" d="M66 118 H92 L97 140 H61 Z" />
        <path class="screen-foot" d="M42 142 H116" />
      </g>
    </svg>
  );
}
