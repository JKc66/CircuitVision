import { render } from "@solidjs/web";
import "@fontsource/jetbrains-mono/400.css";
import "@fontsource/jetbrains-mono/600.css";
import "./styles.css";
import { HeroArt } from "./Hero";

render(
  () => (
    <div class="og">
      <span class="corner tl" /><span class="corner tr" /><span class="corner bl" /><span class="corner br" />
      <div>
        <div class="name">
          <svg viewBox="0 0 32 32" width="38" height="38" aria-hidden="true">
            <rect x="1.5" y="1.5" width="29" height="29" fill="none" stroke="currentColor" stroke-width="2" />
            <polyline points="5,16 10,16 12,11 15,21 18,11 21,21 23,16 27,16" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round" />
          </svg>
          CircuitVision
        </div>
        <h1>Simulate your electrical circuit diagram</h1>
        <p>Take a photo of a hand-drawn circuit and get a netlist you can simulate and edit.</p>
        <div class="url">circuitvision.jawadk.me</div>
      </div>
      <HeroArt />
    </div>
  ),
  document.getElementById("root")
);
