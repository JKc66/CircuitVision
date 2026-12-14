# Fixes

What was fixed, how it works now and how it was checked. What still doesn't work is in [LIMITATIONS.md](LIMITATIONS.md).

## 14 December 2026

| Problem | Fix | Check |
|---|---|---|
| A wire could attach to a part it doesn't touch, because any point in line with a box edge counted, however far away | A wire now has to end near the part's box | Re-ran the 25 circuits cached on the server: 24 didn't change, and the other one was wrong before and is right now |
| SPICE reads `M` as milli, so 5 V across `1M` gave 5000 A | Resistor values in mega are written as `1Meg`. `1M` typed by hand works too. | 5 V across `1M` gives 5 µA |
| Wires that cross without a dot became one node | Where YOLO finds a crossing, the two wires are kept apart | 7 photos with crossings: all 7 were wrong before, and all 7 are right now |
| Source direction was never read: + was assumed to be on the side away from ground | The request that reads the values also asks where the + sign is or where the arrow points, and that sets the node order | See below |

### Crossing wires

Each colour is one node. Before, crossing wires shared a colour and parts went missing from the netlist.

![Seven photos with crossing wires, before and after the fix](images/crossings-before-after.jpg)

*Photos: [CGHD v16](https://zenodo.org/records/17469897), CC BY 4.0, with node colours added.*

**How it works.** YOLO marks the crossing. If exactly four wires enter that box, opposite wires are joined and the two pairs stay apart. If that would leave a wire that reaches fewer than two parts, the crossing is treated as a connection again. The code is `_get_wire_groups` in `src/circuit_analyzer.py`.

**How fair the test is.** SAM 2 was trained on the same dataset, so its wire tracing may do better on these photos than on new ones. Both columns use the same traced wires, so the before and after comparison is fair.

### Source direction

Tested with Gemini 3.8 Flash on 7 circuits, then on edited copies, so a model that just assumes + is at the top would fail:

| Images | Directions right |
|---|---|
| Original images | 11 of 11 |
| Copies with each source symbol flipped | 10 of 11 |
| Copies with the whole image turned sideways | 4 of 5 |

The code is `apply_direction` in `src/circuit_analyzer.py`, and the question itself is in `PROMPT` in `src/utils.py`. When no sign or arrow can be read, the result names the source and takes its first node as +.

## Also changed

- `ecosystem.config.js` starts the server with PM2, so the setup is in the repo. Secrets stay in `.env`.
- The value reader can use a model on OpenRouter or Groq, set with `CV_VALUE_MODEL`.

## Value reading, measured the same day

Gemini 3.8 Flash, the model the site uses, read 130 of 139 resistor, capacitor and inductor values correctly (94%) in 17 CGHD photos, each by a different writer. It also read all 83 values in our own test images, counting the edited copies. A call took about 15 s and cost about $0.015.

Groq's free Qwen 3.8 27B takes about 1 s, but dropped the `j` from reactances in one AC photo and read fewer flipped sources correctly, so it isn't the default.
