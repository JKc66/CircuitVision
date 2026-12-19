import LZString from "lz-string";
import { layoutCircuitFromGeometry } from "./geometryLayout.js";

const SUPPORTED_TYPES = new Set(["R", "C", "L", "V", "I", "D"]);

const SI_MULTIPLIERS = {
  f: 1e-15,
  p: 1e-12,
  n: 1e-9,
  u: 1e-6,
  "µ": 1e-6,
  "μ": 1e-6,
  m: 1e-3,
  k: 1e3,
  meg: 1e6,
  g: 1e9,
  t: 1e12,
};

function fmtNum(n) {
  if (!Number.isFinite(n) || n === 0) return "0";
  return String(Number(n.toPrecision(7)));
}

function spiceNum(n) {
  if (!Number.isFinite(n) || n === 0) return "0";
  const suffixes = ["f", "p", "n", "u", "m", "", "k", "meg", "g", "t"];
  let e = Math.floor(Math.log10(Math.abs(n)) / 3);
  e = Math.max(-5, Math.min(4, e));
  let m = Number((n / 1000 ** e).toPrecision(6));
  if (Math.abs(m) >= 1000 && e < 4) {
    e += 1;
    m = Number((m / 1000).toPrecision(6));
  }
  return `${m}${suffixes[e + 5]}`;
}

function stripBaseUnit(raw) {
  let s = raw.trim();
  s = s.replace(/(ohms?|Ω|deg|°|[VvAaFfHh])$/i, "");
  return s.trim();
}

export function parseScalarValue(raw, type) {
  if (raw == null) return null;
  let s = stripBaseUnit(String(raw));
  if (!s || /^none$/i.test(s)) return null;

  const m = s.match(/^([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*([mM][eE][gG]|[fpnuµμmkKMgtGT])?$/);
  if (!m) return null;

  const num = Number(m[1]);
  if (!Number.isFinite(num)) return null;
  const suffix = m[2];
  if (!suffix) return num;

  if (suffix === "M") {
    return Number((num * (type === "R" ? 1e6 : 1e-3)).toPrecision(12));
  }
  const mult = SI_MULTIPLIERS[suffix.toLowerCase()];
  return mult ? Number((num * mult).toPrecision(12)) : null;
}

function parseImaginaryReactance(raw) {
  let s = stripBaseUnit(String(raw)).replace(/\s+/g, "");
  let m = s.match(/^([+-]?)j(.+)$/i);
  if (m) {
    const sign = m[1] === "-" ? -1 : 1;
    const mag = parseScalarValue(m[2], "R");
    return mag == null ? null : sign * mag;
  }
  m = s.match(/^([+-]?.+)j$/i);
  if (m) {
    const mag = parseScalarValue(m[1], "R");
    return mag == null ? null : mag;
  }
  return null;
}

function parseSourceValue(raw, type, freqHz) {
  const joined = raw.trim();
  if (!joined || /^none$/i.test(joined)) return null;

  // CircuitVision phasor format: mag:phase (e.g. 50:-45 or 10:0)
  const phasorMatch = joined.match(/^([^\s:]+)\s*:\s*([^\s:]+)$/);
  if (phasorMatch) {
    const mag = parseScalarValue(phasorMatch[1], type);
    const phaseDeg = parseScalarValue(phasorMatch[2], type);
    if (mag == null || phaseDeg == null) return null;
    return { isAc: true, mag, phaseDeg, bias: 0, freq: freqHz };
  }

  // SPICE SIN(vo va freq [td [theta [phi]]])
  const sinMatch = joined.match(/^SIN\s*\(([^)]+)\)/i);
  if (sinMatch) {
    const nums = sinMatch[1].trim().split(/[\s,]+/);
    const bias = parseScalarValue(nums[0], type);
    const mag = parseScalarValue(nums[1], type);
    const freq = nums[2] ? parseScalarValue(nums[2], type) : freqHz;
    const phaseDeg = nums[5] ? parseScalarValue(nums[5], type) : 0;
    if (bias == null || mag == null || freq == null || phaseDeg == null) return null;
    return { isAc: true, mag, phaseDeg, bias, freq };
  }

  // SPICE AC format: [dc] AC mag [phase]
  const tokens = joined.split(/\s+/);
  const acIdx = tokens.findIndex((t) => /^ac$/i.test(t));
  if (acIdx !== -1) {
    const bias = acIdx > 0 ? parseScalarValue(tokens[acIdx - 1], type) : 0;
    const mag = tokens[acIdx + 1] != null ? parseScalarValue(tokens[acIdx + 1], type) : 1;
    const phaseDeg = tokens[acIdx + 2] != null ? parseScalarValue(tokens[acIdx + 2], type) : 0;
    if (bias == null || mag == null || phaseDeg == null) return null;
    return { isAc: true, mag, phaseDeg, bias, freq: freqHz };
  }

  // SPICE DC format: [DC] val
  if (/^dc$/i.test(tokens[0]) && tokens.length >= 2) {
    const val = parseScalarValue(tokens[1], type);
    return val == null ? null : { isAc: false, val };
  }
  const val = parseScalarValue(tokens[0], type);
  return val == null ? null : { isAc: false, val };
}

export function parseNetlist(text, freqHz = 60) {
  const freq = Number.isFinite(Number(freqHz)) && Number(freqHz) > 0 ? Number(freqHz) : 60;
  const elements = [];
  const warnings = [];
  const errors = [];
  let mode = "dc";

  const lines = String(text || "").replace(/\r/g, "").split("\n");
  for (const rawLine of lines) {
    const s = rawLine.trim();
    if (!s || s.startsWith("*") || s.startsWith(".")) continue;

    const parts = s.split(/\s+/);
    const name = parts[0];
    const type = name[0].toUpperCase();

    if (!SUPPORTED_TYPES.has(type)) {
      warnings.push(`Unsupported component "${name}" skipped for CircuitJS1 export.`);
      continue;
    }
    if (parts.length < 3) {
      errors.push(`Component ${name} is missing terminal nodes.`);
      continue;
    }

    const n1 = parts[1];
    const n2 = parts[2];
    const valStr = parts.slice(3).join(" ").trim();

    if (type === "D") {
      elements.push({ name, type, n1, n2, model: valStr && !/^none$/i.test(valStr) ? valStr : "default" });
      continue;
    }

    if (!valStr || /^none$/i.test(valStr)) {
      errors.push(`Component ${name} has no numeric value yet.`);
      continue;
    }

    if (type === "R") {
      const val = parseScalarValue(valStr, "R");
      if (val == null || val <= 0) {
        errors.push(`Component ${name} has non-numeric or invalid resistance "${valStr}".`);
        continue;
      }
      elements.push({ name, type, n1, n2, val });
      continue;
    }

    if (type === "C") {
      const react = parseImaginaryReactance(valStr);
      if (react != null) {
        const xc = Math.abs(react);
        if (xc <= 0) {
          errors.push(`Component ${name} has invalid reactance "${valStr}".`);
          continue;
        }
        mode = "ac";
        const val = 1 / (2 * Math.PI * freq * xc);
        elements.push({ name, type, n1, n2, val, isReactance: true, rawValue: valStr });
        continue;
      }
      const val = parseScalarValue(valStr, "C");
      if (val == null || val <= 0) {
        errors.push(`Component ${name} has non-numeric or invalid capacitance "${valStr}".`);
        continue;
      }
      elements.push({ name, type, n1, n2, val });
      continue;
    }

    if (type === "L") {
      const react = parseImaginaryReactance(valStr);
      if (react != null) {
        const xl = Math.abs(react);
        if (xl <= 0) {
          errors.push(`Component ${name} has invalid reactance "${valStr}".`);
          continue;
        }
        mode = "ac";
        const val = xl / (2 * Math.PI * freq);
        elements.push({ name, type, n1, n2, val, isReactance: true, rawValue: valStr });
        continue;
      }
      const val = parseScalarValue(valStr, "L");
      if (val == null || val <= 0) {
        errors.push(`Component ${name} has non-numeric or invalid inductance "${valStr}".`);
        continue;
      }
      elements.push({ name, type, n1, n2, val });
      continue;
    }

    if (type === "V" || type === "I") {
      const src = parseSourceValue(valStr, type, freq);
      if (!src) {
        errors.push(`Source ${name} has non-numeric or invalid value "${valStr}".`);
        continue;
      }
      if (src.isAc) mode = "ac";
      if (type === "I" && src.isAc) {
        warnings.push(`CircuitJS1 CurrentElm is DC-only; AC current source ${name} was omitted.`);
        continue;
      }
      elements.push({ name, type, n1, n2, ...src });
    }
  }

  if (elements.length === 0 && errors.length === 0) {
    errors.push("No exportable components found in the netlist.");
  }

  return { elements, mode, warnings, errors };
}

function snap16(v) {
  return Math.round(v / 16) * 16;
}

function orderNonGroundNodes(elements, gnd) {
  const adj = new Map();
  const nodes = new Set();
  for (const el of elements) {
    if (el.n1 !== gnd) nodes.add(el.n1);
    if (el.n2 !== gnd) nodes.add(el.n2);
    if (el.n1 !== gnd && el.n2 !== gnd && el.n1 !== el.n2) {
      if (!adj.has(el.n1)) adj.set(el.n1, new Set());
      if (!adj.has(el.n2)) adj.set(el.n2, new Set());
      adj.get(el.n1).add(el.n2);
      adj.get(el.n2).add(el.n1);
    }
  }

  const deg = (u) => adj.get(u)?.size ?? 0;

  // Prefer starting at a node with a voltage source connected to ground
  const vStartNodes = [];
  for (const el of elements) {
    if (el.type === "V" && (el.n1 === gnd || el.n2 === gnd)) {
      vStartNodes.push(el.n1 === gnd ? el.n2 : el.n1);
    }
  }
  const allNodes = [...nodes].sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
  const seeds = [...new Set([...vStartNodes, ...allNodes])];

  const ordered = [];
  const visited = new Set();
  for (const seed of seeds) {
    if (visited.has(seed)) continue;
    const queue = [seed];
    visited.add(seed);
    while (queue.length > 0) {
      const u = queue.shift();
      ordered.push(u);
      const neighbors = [...(adj.get(u) || [])]
        .filter((v) => !visited.has(v))
        .sort((a, b) => deg(a) - deg(b) || a.localeCompare(b, undefined, { numeric: true }));
      for (const v of neighbors) {
        visited.add(v);
        queue.push(v);
      }
    }
  }
  return ordered;
}

function elementToXml(el, p1, p2) {
  const [xa, ya] = p1;
  const [xb, yb] = p2;
  switch (el.type) {
    case "R":
      return `  <r x="${xa} ${ya} ${xb} ${yb}" f="0" r="${fmtNum(el.val)}"/>`;
    case "C":
      return `  <c x="${xa} ${ya} ${xb} ${yb}" f="0" c="${fmtNum(el.val)}" iv="0" sr="0"/>`;
    case "L":
      return `  <l x="${xa} ${ya} ${xb} ${yb}" f="0" l="${fmtNum(el.val)}" ic="0"/>`;
    case "D":
      return `  <d x="${xa} ${ya} ${xb} ${yb}" f="0" mo="default"/>`;
    case "I":
      return `  <i x="${xa} ${ya} ${xb} ${yb}" f="0" cu="${fmtNum(el.val)}"/>`;
    case "V": {
      // CircuitJS1 VoltageElm keeps V(post1) - V(post0) = v, opposite of SPICE (n1+ n2-)
      if (el.isAc) {
        const attrs = [
          `x="${xb} ${yb} ${xa} ${ya}"`,
          `f="16"`,
          `wf="1"`,
          `fr="${fmtNum(el.freq)}"`,
          `maxv="${fmtNum(el.mag)}"`,
        ];
        if (el.bias) attrs.push(`bias="${fmtNum(el.bias)}"`);
        if (el.phaseDeg) {
          const rad = (el.phaseDeg * Math.PI) / 180;
          attrs.push(`phaseShift="${fmtNum(rad)}"`);
        }
        return `  <v ${attrs.join(" ")}/>`;
      }
      return `  <v x="${xb} ${yb} ${xa} ${ya}" f="24" wf="0" maxv="${fmtNum(el.val)}"/>`;
    }
    default:
      return null;
  }
}

function layoutCircuit(elements) {
  const X_START = 160;
  const STEP_X = 144;
  const BRANCH_DX = 96;
  const Y_TOP = 160;
  const Y_BOT = 320;
  const TRACK_DY = 64;

  const allNodeCounts = new Map();
  for (const el of elements) {
    allNodeCounts.set(el.n1, (allNodeCounts.get(el.n1) || 0) + 1);
    allNodeCounts.set(el.n2, (allNodeCounts.get(el.n2) || 0) + 1);
  }
  let gnd = "0";
  if (!allNodeCounts.has("0")) {
    let best = null;
    let bestCount = -1;
    for (const [n, c] of allNodeCounts.entries()) {
      if (c > bestCount) {
        best = n;
        bestCount = c;
      }
    }
    gnd = best ?? "0";
  }

  const orderedNodes = orderNonGroundNodes(elements, gnd);
  const nodeIndex = new Map(orderedNodes.map((n, i) => [n, i]));

  const branchRank = (t) => (t === "V" ? 0 : t === "I" ? 2 : 1);
  const groundedByNode = new Map(orderedNodes.map((n) => [n, []]));
  const ungrounded = [];

  for (const el of elements) {
    if (el.n1 === el.n2) continue;
    if (el.n1 === gnd || el.n2 === gnd) {
      const u = el.n1 === gnd ? el.n2 : el.n1;
      groundedByNode.get(u).push(el);
    } else {
      ungrounded.push(el);
    }
  }

  const cols = new Map();
  const xmlLines = [];
  const placedElements = [];
  const gndXs = [];
  let cursorX = X_START;

  const pushComponent = (el, p1, p2) => {
    const line = elementToXml(el, p1, p2);
    if (line) {
      placedElements.push({ idx: xmlLines.length, el });
      xmlLines.push(line);
    }
  };

  for (const u of orderedNodes) {
    const gList = groundedByNode.get(u).sort((a, b) => branchRank(a.type) - branchRank(b.type));
    const count = Math.max(1, gList.length);
    const uCols = [];
    for (let i = 0; i < count; i++) {
      uCols.push(cursorX + i * BRANCH_DX);
    }
    cols.set(u, uCols);

    for (let i = 0; i < gList.length; i++) {
      const el = gList[i];
      const cx = uCols[i];
      const p1 = el.n1 === u ? [cx, Y_TOP] : [cx, Y_BOT];
      const p2 = el.n2 === u ? [cx, Y_TOP] : [cx, Y_BOT];
      pushComponent(el, p1, p2);
      gndXs.push(cx);
    }

    // Segment horizontal wires across columns belonging to the same node u
    for (let i = 0; i < uCols.length - 1; i++) {
      xmlLines.push(`  <w x="${uCols[i]} ${Y_TOP} ${uCols[i + 1]} ${Y_TOP}" f="0"/>`);
    }

    cursorX = uCols[uCols.length - 1] + STEP_X;
  }

  // Ground rail & ground symbol
  const sortedGndXs = [...new Set(gndXs)].sort((a, b) => a - b);
  if (sortedGndXs.length > 0) {
    for (let i = 0; i < sortedGndXs.length - 1; i++) {
      xmlLines.push(`  <w x="${sortedGndXs[i]} ${Y_BOT} ${sortedGndXs[i + 1]} ${Y_BOT}" f="0"/>`);
    }
    const gx = sortedGndXs[0];
    xmlLines.push(`  <g x="${gx} ${Y_BOT} ${gx} ${Y_BOT + 32}" f="0"/>`);
  }

  // Track allocation for ungrounded branches: track 0 is Y_TOP (only for adjacent first branch)
  const tracks = []; // Array of arrays of [x1, x2] intervals; track 0 is Y_TOP
  const risersByX = new Map(); // x -> Set of y coords

  const recordRiser = (x, y) => {
    if (!risersByX.has(x)) risersByX.set(x, new Set([Y_TOP]));
    risersByX.get(x).add(y);
  };

  const overlaps = (intervals, a, b) => intervals.some(([s, e]) => Math.max(s, a) < Math.min(e, b));

  // Sort ungrounded branches: adjacent first, shorter spans before longer spans
  const sortedUngrounded = [...ungrounded].sort((a, b) => {
    const spanA = Math.abs(nodeIndex.get(a.n1) - nodeIndex.get(a.n2));
    const spanB = Math.abs(nodeIndex.get(b.n1) - nodeIndex.get(b.n2));
    return spanA - spanB;
  });

  for (const el of sortedUngrounded) {
    const i1 = nodeIndex.get(el.n1);
    const i2 = nodeIndex.get(el.n2);
    const leftFirst = i1 < i2;
    const u = leftFirst ? el.n1 : el.n2;
    const v = leftFirst ? el.n2 : el.n1;
    const xL = cols.get(u)[cols.get(u).length - 1];
    const xR = cols.get(v)[0];
    const isAdj = Math.abs(i1 - i2) === 1;

    let trackIdx = -1;
    if (isAdj) {
      if (!tracks[0]) tracks[0] = [];
      if (!overlaps(tracks[0], xL, xR)) {
        trackIdx = 0;
      }
    }
    if (trackIdx === -1) {
      for (let t = 1; ; t++) {
        if (!tracks[t]) tracks[t] = [];
        if (!overlaps(tracks[t], xL, xR)) {
          trackIdx = t;
          break;
        }
      }
    }
    tracks[trackIdx].push([xL, xR]);
    const y = Y_TOP - trackIdx * TRACK_DY;

    if (trackIdx > 0) {
      recordRiser(xL, y);
      recordRiser(xR, y);
    }

    let cxL = xL;
    let cxR = xR;
    if (xR - xL > STEP_X) {
      const mid = snap16((xL + xR) / 2);
      cxL = mid - 48;
      cxR = mid + 48;
      xmlLines.push(`  <w x="${xL} ${y} ${cxL} ${y}" f="0"/>`);
      xmlLines.push(`  <w x="${cxR} ${y} ${xR} ${y}" f="0"/>`);
    }

    const p1 = leftFirst ? [cxL, y] : [cxR, y];
    const p2 = leftFirst ? [cxR, y] : [cxL, y];
    pushComponent(el, p1, p2);
  }

  // Emit segmented vertical riser wires so every junction endpoint meets cleanly
  for (const [x, ySet] of risersByX.entries()) {
    const ys = [...ySet].sort((a, b) => a - b);
    for (let i = 0; i < ys.length - 1; i++) {
      xmlLines.push(`  <w x="${x} ${ys[i]} ${x} ${ys[i + 1]}" f="0"/>`);
    }
  }

  return { xmlLines, placedElements, layoutMode: "auto" };
}

function buildScopeLines(placedElements, maxSourceV) {
  const rank = (t) => (t === "L" || t === "C" ? 0 : t === "R" ? 1 : 2);
  const targets = placedElements
    .filter(({ el }) => el.type !== "D")
    .sort((a, b) => rank(a.el.type) - rank(b.el.type))
    .slice(0, 3);

  const vScale = fmtNum(Math.max(5, maxSourceV * 1.5));
  const iScale = "0.5";
  const lines = [];
  targets.forEach(({ idx }, pos) => {
    lines.push(
      `  <o en="${idx}" sp="64" f="x3" p="${pos}">`,
      `    <p v="0" sc="${vScale}"/>`,
      `    <p v="3" sc="${iScale}"/>`,
      `  </o>`
    );
  });
  return lines;
}

function buildAdjustableLines(placedElements) {
  const lines = [];
  const adjustable = placedElements.filter(({ el }) => el.type !== "D").slice(0, 5);
  for (const { idx, el } of adjustable) {
    let en;
    let mn;
    let mx;
    let st;
    if (el.type === "V") {
      if (el.isAc) {
        en = "Max Voltage";
        mn = "0";
        mx = fmtNum(Math.max(20, Math.abs(el.mag) * 2));
        st = `${el.name} (V)`;
      } else {
        en = "Voltage";
        mn = el.val >= 0 ? "0" : fmtNum(el.val * 2);
        mx = el.val >= 0 ? fmtNum(Math.max(20, el.val * 2)) : fmtNum(Math.abs(el.val) * 2);
        st = `${el.name} (V)`;
      }
    } else if (el.type === "I") {
      en = "Current (A)";
      mn = el.val >= 0 ? "0" : fmtNum(el.val * 2);
      mx = el.val >= 0 ? fmtNum(Math.max(5, el.val * 2)) : fmtNum(Math.abs(el.val) * 2);
      st = `${el.name} (A)`;
    } else if (el.type === "R") {
      en = "Resistance (ohms)";
      mn = fmtNum(Math.max(0.1, el.val * 0.1));
      mx = fmtNum(Math.max(10, el.val * 3));
      st = el.name;
    } else if (el.type === "C") {
      en = "Capacitance (F)";
      mn = fmtNum(el.val * 0.1);
      mx = fmtNum(el.val * 3);
      st = el.name;
    } else if (el.type === "L") {
      en = "Inductance (H)";
      mn = fmtNum(el.val * 0.1);
      mx = fmtNum(el.val * 3);
      st = el.name;
    } else {
      continue;
    }
    lines.push(`  <adj e="${idx}" ei="0" en="${en}" mn="${mn}" mx="${mx}" st="${st}"/>`);
  }
  return lines;
}

export function buildCircuitJsXml(text, { freqHz = 60, layout = null } = {}) {
  const freq = Number.isFinite(Number(freqHz)) && Number(freqHz) > 0 ? Number(freqHz) : 60;
  const parsed = parseNetlist(text, freq);
  if (parsed.errors.length > 0) {
    return {
      xml: "",
      ctz: "",
      url: "",
      embedUrl: "",
      elementCount: 0,
      mode: parsed.mode,
      layoutMode: "auto",
      warnings: parsed.warnings,
      errors: parsed.errors,
    };
  }

  const maxSourceV = parsed.elements.reduce((acc, el) => {
    if (el.type !== "V") return acc;
    const peak = el.isAc ? Math.abs(el.bias || 0) + Math.abs(el.mag || 0) : Math.abs(el.val || 0);
    return Math.max(acc, peak);
  }, 5);

  const timeStep =
    parsed.mode === "ac" ? Math.min(5e-6, Number((1 / (freq * 200)).toPrecision(2))) : 5e-6;

  const { xmlLines, placedElements, layoutMode } =
    layoutCircuitFromGeometry(parsed.elements, layout, elementToXml) || layoutCircuit(parsed.elements);
  const scopeLines = buildScopeLines(placedElements, maxSourceV);
  const adjLines = buildAdjustableLines(placedElements);

  const xml = [
    `<cir f="1" ts="${timeStep}" ic="10" cb="50" pb="50" vr="${fmtNum(Math.max(5, maxSourceV))}" mts="5e-11">`,
    ...xmlLines,
    ...scopeLines,
    ...adjLines,
    `</cir>`,
  ].join("\n");

  const ctz = LZString.compressToEncodedURIComponent(xml);
  const url = `https://pfalstad.github.io/circuitjs1/circuitjs.html?ctz=${ctz}&theme=dark&showOhm=true&usResistors=true`;
  return {
    xml,
    ctz,
    url,
    embedUrl: url,
    elementCount: parsed.elements.length,
    mode: parsed.mode,
    layoutMode,
    warnings: parsed.warnings,
    errors: parsed.errors,
  };
}

export function buildSpiceFile(text, { title = "circuitvision", freqHz = 60 } = {}) {
  const freq = Number.isFinite(Number(freqHz)) && Number(freqHz) > 0 ? Number(freqHz) : 60;
  const parsed = parseNetlist(text, freq);
  const safeTitle = String(title || "circuitvision").replace(/[\r\n]+/g, " ").trim() || "circuitvision";
  const filename = `${safeTitle.toLowerCase().replace(/[^a-z0-9_-]+/g, "-").replace(/^-+|-+$/g, "") || "circuit"}.cir`;

  if (parsed.errors.length > 0) {
    return { text: "", filename, mode: parsed.mode, warnings: parsed.warnings, errors: parsed.errors };
  }

  const lines = [`* ${safeTitle}`, ""];
  let needsDiodeModel = false;

  for (const el of parsed.elements) {
    if (el.type === "R") lines.push(`${el.name} ${el.n1} ${el.n2} ${spiceNum(el.val)}`);
    else if (el.type === "C") lines.push(`${el.name} ${el.n1} ${el.n2} ${spiceNum(el.val)}`);
    else if (el.type === "L") lines.push(`${el.name} ${el.n1} ${el.n2} ${spiceNum(el.val)}`);
    else if (el.type === "D") {
      needsDiodeModel = true;
      lines.push(`${el.name} ${el.n1} ${el.n2} DDEFAULT`);
    } else if (el.type === "V") {
      if (el.isAc) {
        lines.push(`${el.name} ${el.n1} ${el.n2} ${fmtNum(el.bias || 0)} AC ${fmtNum(el.mag)} ${fmtNum(el.phaseDeg || 0)}`);
      } else {
        lines.push(`${el.name} ${el.n1} ${el.n2} DC ${fmtNum(el.val)}`);
      }
    } else if (el.type === "I") {
      lines.push(`${el.name} ${el.n1} ${el.n2} DC ${fmtNum(el.val)}`);
    }
  }

  if (needsDiodeModel) {
    lines.push("", ".model DDEFAULT D (IS=1e-14 N=1)");
  }

  lines.push("", parsed.mode === "ac" ? `.ac lin 1 ${fmtNum(freq)} ${fmtNum(freq)}` : ".op", ".end", "");
  return { text: lines.join("\n"), filename, mode: parsed.mode, warnings: parsed.warnings, errors: [] };
}
