# Fixes

What was fixed, how it works now and how it was checked. What still doesn't work is in [LIMITATIONS.md](LIMITATIONS.md).

## 19 December 2026

| Problem | Fix | Check |
|---|---|---|
| The CircuitJS1 schematic was a generic ladder that looked nothing like the drawing | Parts go where they sit in the photo, are straightened and lined up, and are joined by straight rails | 89 of 90 saved analyses get a drawing-like layout that connects exactly what the netlist connects; the other one falls back to the ladder |

### The CircuitJS1 layout

![Three hand-drawn circuits: the photo, the old generic ladder and the new layout](images/circuitjs-layout-before-after.webp)

**How it works.** The pipeline already knows each part's box and where each wire touches it, and now sends both to the page (`layout`). `web/src/geometryLayout.js` then works in three steps:

1. **Straighten.** A part within about 27° of level or upright becomes exactly so. Leads of one node that nearly line up are lined up. Steeper parts are real diagonals, as in a bridge, and meet at a shared corner.
2. **Route.** Each node gets one straight rail, level or upright, and wires reach it by leaving the part in the direction it points. Where no single rail fits, a path search finds a way round.
3. **Verify.** The finished drawing is read back: every part must sit on its own two nodes, and no wire may touch another node's. If not, the generic layout is used.

**How fair the test is.** The 90 are the examples, earlier uploads and CGHD photos, and several are the same photo uploaded again. Unsupported parts with two wires stood in as resistors to give the router bigger circuits. The check proves the connections are right; how much it looks like the drawing was judged by eye on 36 of them.

**What it can't do.** A part YOLO missed is missing here too. The distance from a part to the top or bottom rail is estimated, because the layout data holds where wires touch parts and not the whole wire.

## 14 December 2026

| Problem | Fix | Check |
|---|---|---|
| A wire could attach to a part it doesn't touch, because any point in line with a box edge counted, however far away | A wire now has to end near the part's box | Re-ran the 25 circuits cached on the server: 24 didn't change, and the other one was wrong before and is right now |
| SPICE reads `M` as milli, so 5 V across `1M` gave 5000 A | Resistor values in mega are written as `1Meg`. `1M` typed by hand works too. | 5 V across `1M` gives 5 µA |
| Wires that cross without a dot became one node | Where YOLO finds a crossing, the two wires are kept apart | 7 photos with crossings: all 7 were wrong before, and all 7 are right now |
| Source direction was never read: + was assumed to be on the side away from ground | Image processing finds the + sign or the arrow inside the source, and that sets the node order | 226 of 254 readings right, 28 not sure, none wrong |
| An AC source drawn as a sine wave got a warning that its + sign couldn't be read, but a sine wave has none | The sine wave is recognised, and a circuit with one such source gets no message | 41 of 50 sine waves found, and none of 172 other sources mistaken for one |
| Three examples had lost their saved values, so opening them offered a paid model call | The checked values are in `examples/values.json` and are filled in without the model | All 8 examples come out complete from an empty cache with no API key |

### Crossing wires

Each colour is one node. Before, crossing wires shared a colour and parts went missing from the netlist.

![Seven photos with crossing wires, before and after the fix](images/crossings-before-after.jpg)

*Photos: [CGHD v16](https://zenodo.org/records/17469897), CC BY 4.0, with node colours added.*

**How it works.** YOLO marks the crossing. If exactly four wires enter that box, opposite wires are joined and the two pairs stay apart. If that would leave a wire that reaches fewer than two parts, the crossing is treated as a connection again. The code is `_get_wire_groups` in `src/circuit_analyzer.py`.

**In the app (15 December 2026).** The *Pipeline* tab shows every crossing YOLO found in your image: the drawing around it, the wires entering its box (opposite wires in the same colour) and the nodes after the split, with what was decided: kept apart, joined by a dot, joined again because a wire would reach fewer than two parts, or left alone because not four wires enter. The *Crossing wires* example shows it.

![Crossing wires in the Pipeline tab](images/pipeline-crossing-dark.webp)

**How fair the test is.** SAM 2 was trained on the same dataset, so its wire tracing may do better on these photos than on new ones. Both columns use the same traced wires, so the before and after comparison is fair.

### Source direction

Plain image processing reads it, with no model and no API call. It takes about 40 ms per source.

1. The symbol is cropped and turned so its two wires leave at the top and the bottom.
2. The pen strokes are separated from the paper, and the lines of ruled paper are removed.
3. **+** is where two strokes cross. **−** is one separate straight stroke on the other side. An **arrow** is wider at its head.
4. 24 variations of the clean-up each vote. Without a clear winner the answer is "not sure".

| Hand-drawn sources | Right | Not sure | Wrong |
|---|---|---|---|
| 127 sources, each as drawn and flipped upside down (254 readings) | 226 | 28 | 0 |

The sources are 117 from CGHD and 10 from our own circuits. The rules were adjusted on the same drawings, so new ones may do a little worse. Sources with their signs written outside the circle aren't covered.

**Batteries (15 December 2026).** A battery has no circle; its + is the longer end plate. Batteries used to take their direction from the vision model only. Now `read_battery` turns the symbol upright the same way, finds the flat strokes across the wire in 12 clean-ups (3 thresholds, 2 ink levels, 2 stroke lengths), and the end with the clearly longer plate wins: at least 7 votes and 2.5 times the other end.

| Hand-drawn batteries | Right | Not sure | Wrong |
|---|---|---|---|
| 49 from CGHD, each read both ways up (98 readings) | 70 | 28 | 0 |

The truth is CGHD's rotation label, checked by eye against the drafter's + mark. All 49 happen to face the same way in the drawings, which is why each was also read upside down. A plate drawn well off the wire, a strongly tilted one and paper folds give "not sure". YOLO sometimes calls a one-cell battery a plain capacitor, and then it is never read as a battery.

![A battery in the Pipeline tab: the long plate boxed in green, the short one in orange, and the plate vote](images/pipeline-battery-dark.webp)

When it isn't sure, and for diodes, the direction comes from Gemini's answer in the value request: 25 of 27 right in our test. If neither can read it, the result names the source and takes its first node as +.

**Sine waves.** A sine wave is one long, bent stroke, while + and − are two separate marks. A sine wave has no direction, so a lone AC source needs none and gets no message. With more than one source the direction changes the answer, so the result says which source to check. The 50 sine waves and the 172 other sources are from CGHD, and the limits were set on part of them. The 9 that were missed still get the warning.

The code is `src/source_direction.py`, and `read_source_directions` and `set_direction` in `src/circuit_analyzer.py`.

**In the app (15 December 2026).** Every analysis shows how each source was read in the *Pipeline* tab: the symbol in the drawing, turned upright, its strokes and circle, the marks found, and the votes of the 24 clean-ups as bars, with the 9 needed marked. Both readings are kept, as a voltage and as a current source, because only the value step says which the part is. Once the values are read, each card says whether the pixels or the vision model set the direction.

![Source directions in the Pipeline tab](images/pipeline-sources-dark.webp)

## Also changed

- Four new examples on the homepage: a three-mesh AC circuit, a flipped source, a sideways source and a Wheatstone bridge.
- Images hold their place and shimmer until they load, and photos are sent as WebP, about a tenth of the size.
- While the vision model reads the values, the page shows a tour of the numbered parts on your drawing, then fills the values in one by one.
- A value request that failed isn't saved any more, so it can be tried again.
- `ecosystem.config.js` starts the server with PM2, so the setup is in the repo. Secrets stay in `.env`.
- The value reader can use a model on OpenRouter or Groq, set with `CV_VALUE_MODEL`.

## Value reading, measured the same day

Gemini 3.8 Flash, the model the site uses, read 130 of 139 resistor, capacitor and inductor values correctly (94%) in 17 CGHD photos, each by a different writer. It also read all 83 values in our own test images, counting the edited copies. A call took about 15 s and cost about $0.015.

Groq's free Qwen 3.8 27B takes about 1 s, but read 67 of 86 values right (78%) before it hit the free limit, and dropped the `j` from reactances in one AC photo, so it isn't the default.
