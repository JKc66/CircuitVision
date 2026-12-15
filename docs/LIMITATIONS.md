# Current limitations

Checked on 14 December 2026. The short version for visitors is on the homepage (`web/src/Limits.jsx`); keep the two in step. What was fixed, and how it was tested, is in [FIXES.md](FIXES.md).

**Scope:** Circuits 1 with numeric values: resistors, capacitors, inductors and independent sources, solved at DC or at one AC frequency. Circuits 2 is a later goal.

## 1. Wrong answers to watch for

These matter most, because the result can look normal.

| Problem | What happens | Cause |
|---|---|---|
| Missed wire crossings | Two wires that cross without a dot become one node. | Wires are only kept apart where YOLO finds the crossing, and it finds 58% of them. |
| Source direction misread | The netlist has the sign wrong. If no + sign or arrow can be read, the result says so and takes the first node as +. A lone AC source drawn as a sine wave has no + side and gets no message. | Image processing reads it: the + sign or arrow inside a source's circle, and a battery's longer plate. The vision model's answer is used only when the drawing is unclear. Signs written outside the circle are the hardest case, which includes many IEC-style sources. |
| AC and DC sources together | In AC mode a DC source counts as 0 V. | Needs superposition, or a separate DC run. |
| Phasor with a prefix | `10k:30` runs as DC and drops the phase. | `detect_mode` only accepts plain numbers around the colon. |

## 2. What each Circuits 1 topic gets today

| Topic | Status |
|---|---|
| Ohm's law, KVL, KCL, series and parallel, dividers | Works |
| Nodal and mesh analysis, superposition, source transformation | Works with independent sources. Check their directions against the drawing. |
| Dependent sources | No. The detector has no class for them, and the simulator refuses E and G lines. |
| Thevenin and Norton with open terminals a, b | No. The terminal becomes an `N` line, which the simulator refuses. Delete the line to get the open-circuit voltage. |
| Op-amps | No. The symbol is detected, but every part is limited to two nodes. |
| First- and second-order transients, switches | Not in SPICE. CircuitJS1 shows signals over time, but a switch has to be added there by hand. |
| AC steady state (phasors) | Works with `j50`, `50j`, `-j40` and `10:30`. Fails with `-j1k`, `j50Ω` and combined impedances such as `5+j3`. |
| Symbolic circuits (R₁, Vₛ) | Simulates only after numbers are typed in. |
| Diodes | Not in SPICE. Can be opened in CircuitJS1. |

Three-terminal parts (transistors, op-amps, transformers, regulators) are Circuits 2 or Electronics. They need more than two nodes per part, which the netlist code doesn't support.

Other simulation limits: in AC mode, edits to the netlist are ignored; a run takes at most 80 lines.

## 3. Symbol standards

Both common styles of drawing are read: IEEE/ANSI (zigzag resistor) and IEC/DIN (box resistor). The YOLO model and SAM 2 were trained on [CGHD](https://github.com/DFKI/cghd), whose authors write that it "contains both IEE/ANSI as well as IEC/DIN symbols" ([dataset card](https://huggingface.co/datasets/lowercaseonly/cghd), [paper](https://arxiv.org/abs/2107.10373)), and one class covers both drawings of a part. The pixel reader for source direction only knows signs and arrows inside the circle. An IEC source with its + written beside the symbol gets its direction from the vision model, so check it.

## 4. What the YOLO model detects

Tested on 757 images from [CGHD v16](https://zenodo.org/records/17469897) at the confidence the site uses (0.25). "Found" means the right class with at least 50% box overlap.

**These scores are optimistic.** The model was probably trained on many of the same images (SAM 2 was), and no CGHD photos are newer than the model. Testing on new photos from classmates would give a fair number.

| Part | Found | Part | Found |
|---|---|---|---|
| Resistor | 98% | Ground | 92% |
| Capacitor (plain) | 97% | Switch | 83% |
| Inductor | 94% | Adjustable resistor | 90% |
| Battery | 99% | Diode | 97% |
| DC source | 95% (only 62 samples) | Op-amp | 99% |
| AC source | 92% (only 59 samples) | BJT / FET | 99% / 98% |
| Text labels | 92% | Transformer | 100% |
| Wire junction | 67% | **Wire crossover** | **58%** |
| Terminal | 59% | | |

**No class in the model:**
- **Current sources and dependent sources.** They come out as `unknown`, or as an AC or DC voltage source. Gemini corrects the class later, when it reads the values. This is the biggest gap for Circuits 1, and CGHD can't fill it because it has no such class either.
- Logic gates, lamp, motor, speaker, microphone, fuse, crystal, relay, probes, photo parts, triac, diac and the 555 timer. Most come out as `unknown`.

A fuse is sometimes read as a resistor (9 of 52), and a lamp as a diode (5 of 74).

## 5. Reading values

Values come from Gemini through OpenRouter. Each call costs about $0.015, takes about 15 s and needs the internet, and the site allows 150 a day. In a test on 17 writers' photos, 94% of the values were right, so check them before trusting an answer.

## 6. Photos and speed

- Best with one circuit per photo, flat paper, even light and a dark pen. The image is cropped around everything detected, so a second sketch on the page can get in the way.
- One analysis runs at a time and takes about 16 s, nearly all of it SAM 2 on the CPU.
