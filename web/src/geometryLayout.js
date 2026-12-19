/*
 * Draws the CircuitJS1 schematic where the parts sit in the photo.
 *
 * 1. Straighten: a part drawn roughly level or upright becomes exactly so, and parts
 *    that share a wire line up with each other. Real diagonals (bridges) stay diagonal.
 * 2. Route: each node gets one straight rail that wires reach by leaving the part in the
 *    direction it points, as people draw them. A path search covers what no rail fits.
 * 3. Verify: the drawing must connect exactly what the netlist connects, or it is
 *    rejected and the caller falls back to the automatic layout.
 */

const GRID = 16;
const PAD = 8; // free cells around the drawing
const MIN_CELLS = 4; // shortest part CircuitJS1 draws cleanly
const DIAGONAL_SLOPE = 0.5; // steeper than this off an axis is a real diagonal

const ptKey = (x, y) => `${x},${y}`;
const samePoint = (a, b) => a[0] === b[0] && a[1] === b[1];
const median = (xs) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)];
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

function chooseGroundNode(elements) {
  const counts = new Map();
  for (const el of elements) {
    for (const n of [el.n1, el.n2]) counts.set(n, (counts.get(n) || 0) + 1);
  }
  if (counts.has("0")) return "0";
  let best = "0";
  let bestCount = -1;
  for (const [n, c] of counts) {
    if (c > bestCount) {
      best = n;
      bestCount = c;
    }
  }
  return best;
}

function orient2d(ax, ay, bx, by, cx, cy) {
  return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}

function segmentsProperCross(a, b, c, d) {
  const o1 = orient2d(a[0], a[1], b[0], b[1], c[0], c[1]);
  const o2 = orient2d(a[0], a[1], b[0], b[1], d[0], d[1]);
  const o3 = orient2d(c[0], c[1], d[0], d[1], a[0], a[1]);
  const o4 = orient2d(c[0], c[1], d[0], d[1], b[0], b[1]);
  return o1 * o2 < 0 && o3 * o4 < 0;
}

function pointStrictlyOnSegment(p, a, b) {
  const [px, py] = p;
  const [ax, ay] = a;
  const [bx, by] = b;
  if ((px === ax && py === ay) || (px === bx && py === by)) return false;
  if (Math.abs(orient2d(ax, ay, bx, by, px, py)) > 1e-6) return false;
  return (
    px >= Math.min(ax, bx) - 1e-6 &&
    px <= Math.max(ax, bx) + 1e-6 &&
    py >= Math.min(ay, by) - 1e-6 &&
    py <= Math.max(ay, by) + 1e-6
  );
}

function collinearOverlap(a, b, c, d) {
  const [ax, ay] = a;
  const [bx, by] = b;
  const [cx, cy] = c;
  const [dx, dy] = d;
  if (Math.abs(orient2d(ax, ay, bx, by, cx, cy)) > 1e-6) return false;
  if (Math.abs(orient2d(ax, ay, bx, by, dx, dy)) > 1e-6) return false;
  if (ay === by && cy === dy && ay === cy) {
    return Math.max(Math.min(ax, bx), Math.min(cx, dx)) < Math.min(Math.max(ax, bx), Math.max(cx, dx));
  }
  if (ax === bx && cx === dx && ax === cx) {
    return Math.max(Math.min(ay, by), Math.min(cy, dy)) < Math.min(Math.max(ay, by), Math.max(cy, dy));
  }
  // Diagonal collinear overlap
  const t0 = (bx !== ax ? (cx - ax) / (bx - ax) : (cy - ay) / (by - ay));
  const t1 = (bx !== ax ? (dx - ax) / (bx - ax) : (dy - ay) / (by - ay));
  return Math.max(0, Math.min(t0, t1)) < Math.min(1, Math.max(t0, t1)) - 1e-6;
}

function matchElementsToLayout(elements, layout) {
  if (!Array.isArray(layout) || layout.length === 0 || elements.length === 0) return null;
  const byName = new Map();
  for (const item of layout) {
    if (!item || !item.name || !item.contacts) continue;
    byName.set(String(item.name).toUpperCase(), item);
  }
  const matched = [];
  for (const el of elements) {
    if (el.n1 === el.n2) return null;
    const item = byName.get(String(el.name).toUpperCase());
    if (!item || !Array.isArray(item.nodes) || item.nodes.length !== 2) return null;
    const itemNodes = new Set(item.nodes.map(String));
    if (!itemNodes.has(String(el.n1)) || !itemNodes.has(String(el.n2))) return null;
    const c1 = item.contacts[String(el.n1)];
    const c2 = item.contacts[String(el.n2)];
    if (
      !Array.isArray(c1) || c1.length !== 2 || !Number.isFinite(c1[0]) || !Number.isFinite(c1[1]) ||
      !Array.isArray(c2) || c2.length !== 2 || !Number.isFinite(c2[0]) || !Number.isFinite(c2[1])
    ) {
      return null;
    }
    matched.push({ el, item, c1: [Number(c1[0]), Number(c1[1])], c2: [Number(c2[0]), Number(c2[1])] });
  }
  return matched;
}

function verifyGeometryLayout(xmlLines, elements, gnd) {
  const parent = new Map();
  const find = (k) => {
    if (!parent.has(k)) parent.set(k, k);
    while (parent.get(k) !== k) {
      parent.set(k, parent.get(parent.get(k)));
      k = parent.get(k);
    }
    return k;
  };
  const union = (a, b) => {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) parent.set(ra, rb);
  };
  const pStr = (p) => `${p[0]},${p[1]}`;

  const wires = [];
  const comps = [];
  let gndPt = null;

  for (const line of xmlLines) {
    const m = line.match(/<([a-z]+)\s+x="(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)"/);
    if (!m) continue;
    const tag = m[1];
    const p0 = [Number(m[2]), Number(m[3])];
    const p1 = [Number(m[4]), Number(m[5])];
    if (tag === "w") {
      if (samePoint(p0, p1)) return false;
      wires.push([p0, p1]);
      union(pStr(p0), pStr(p1));
    } else if (tag === "g") {
      gndPt = p0;
      find(pStr(p0));
    } else if (tag === "r" || tag === "c" || tag === "l" || tag === "d" || tag === "i" || tag === "v") {
      if (samePoint(p0, p1)) return false;
      comps.push({ tag, p0, p1 });
      find(pStr(p0));
      find(pStr(p1));
    }
  }

  if (comps.length !== elements.length) return false;

  // Map each netlist node to its CircuitJS root (must be bijective)
  const nodeToRoot = new Map();
  const rootToNode = new Map();
  const assignNode = (node, p) => {
    const root = find(pStr(p));
    if (nodeToRoot.has(node) && nodeToRoot.get(node) !== root) return false;
    if (rootToNode.has(root) && rootToNode.get(root) !== node) return false;
    nodeToRoot.set(node, root);
    rootToNode.set(root, node);
    return true;
  };

  for (let i = 0; i < elements.length; i++) {
    const el = elements[i];
    const c = comps[i];
    // elementToXml swaps posts for VoltageElm
    const p1 = el.type === "V" ? c.p1 : c.p0;
    const p2 = el.type === "V" ? c.p0 : c.p1;
    if (!assignNode(el.n1, p1) || !assignNode(el.n2, p2)) return false;
  }

  if (gndPt && nodeToRoot.has(gnd) && find(pStr(gndPt)) !== nodeToRoot.get(gnd)) {
    return false;
  }

  // Ensure no endpoint lies strictly on any foreign wire/component segment
  const allPts = [];
  const seenPt = new Set();
  const addPt = (p) => {
    const k = pStr(p);
    if (!seenPt.has(k)) {
      seenPt.add(k);
      allPts.push(p);
    }
  };
  for (const [a, b] of wires) {
    addPt(a);
    addPt(b);
  }
  for (const c of comps) {
    addPt(c.p0);
    addPt(c.p1);
  }
  if (gndPt) addPt(gndPt);

  for (const [a, b] of wires) {
    for (const p of allPts) {
      if (pointStrictlyOnSegment(p, a, b)) return false;
    }
  }
  for (const c of comps) {
    for (const p of allPts) {
      if (pointStrictlyOnSegment(p, c.p0, c.p1)) return false;
    }
  }

  // Ensure no two wires of different nodes overlap collinearly
  for (let i = 0; i < wires.length; i++) {
    const ri = find(pStr(wires[i][0]));
    for (let j = i + 1; j < wires.length; j++) {
      const rj = find(pStr(wires[j][0]));
      if (ri !== rj && collinearOverlap(wires[i][0], wires[i][1], wires[j][0], wires[j][1])) {
        return false;
      }
    }
  }

  return true;
}

/** Coordinates that can be tied together; a tied group takes the mean of its members. */
class Coords {
  constructor() {
    this.parent = [];
    this.sum = [];
    this.count = [];
  }
  add(v) {
    this.parent.push(this.parent.length);
    this.sum.push(v);
    this.count.push(1);
    return this.parent.length - 1;
  }
  root(i) {
    while (this.parent[i] !== i) i = this.parent[i];
    return i;
  }
  get(i) {
    const r = this.root(i);
    return this.sum[r] / this.count[r];
  }
  tie(a, b) {
    const ra = this.root(a);
    const rb = this.root(b);
    if (ra === rb) return;
    this.parent[rb] = ra;
    this.sum[ra] += this.sum[rb];
    this.count[ra] += this.count[rb];
  }
}

/** Where two diagonal parts of one node would meet if their leads ran straight on. */
function forwardMeeting(a, b, reach) {
  const det = a.dir[1] * b.dir[0] - a.dir[0] * b.dir[1];
  if (Math.abs(det) < 0.35) return null;
  const rx = b.x - a.x;
  const ry = b.y - a.y;
  const t = (ry * b.dir[0] - rx * b.dir[1]) / det;
  const s = (a.dir[0] * ry - a.dir[1] * rx) / det;
  if (t < -0.1 * reach || s < -0.1 * reach || t > 2 * reach || s > 2 * reach) return null;
  return { x: a.x + t * a.dir[0], y: a.y + t * a.dir[1], score: t + s };
}

/**
 * Straightens the parts and places them on the grid.
 * `tolerance` is how far apart, in part lengths, two leads may be and still line up.
 */
function placeParts(matched, cellsPerPart, tolerance) {
  const xs = new Coords();
  const ys = new Coords();
  const lengths = matched.map((m) => Math.hypot(m.c2[0] - m.c1[0], m.c2[1] - m.c1[1]));
  const partLength = median(lengths);
  if (!(partLength > 0)) return null;
  const near = tolerance * partLength;

  const parts = matched.map((m, i) => {
    const dx = m.c2[0] - m.c1[0];
    const dy = m.c2[1] - m.c1[1];
    const len = lengths[i] || 1;
    let axis = "d";
    if (Math.abs(dy) <= DIAGONAL_SLOPE * Math.abs(dx)) axis = "h";
    else if (Math.abs(dx) <= DIAGONAL_SLOPE * Math.abs(dy)) axis = "v";
    const part = { el: m.el, axis, length: len };
    part.ends = [
      [m.el.n1, m.c1, -1],
      [m.el.n2, m.c2, 1],
    ].map(([node, c, sign]) => ({
      node,
      part,
      x: c[0],
      y: c[1],
      dir: [(sign * dx) / len, (sign * dy) / len],
      xi: xs.add(c[0]),
      yi: ys.add(c[1]),
      hub: null,
    }));
    const [a, b] = part.ends;
    if (axis === "h") ys.tie(a.yi, b.yi);
    if (axis === "v") xs.tie(a.xi, b.xi);
    return part;
  });

  const endsByNode = new Map();
  for (const p of parts) {
    for (const e of p.ends) {
      if (!endsByNode.has(e.node)) endsByNode.set(e.node, []);
      endsByNode.get(e.node).push(e);
    }
  }

  // Diagonal parts meet at a hub, the corner of a bridge or a delta.
  const hubs = [];
  for (const [node, ends] of endsByNode) {
    const free = ends.filter((e) => e.part.axis === "d");
    while (free.length > 1) {
      let best = null;
      for (let i = 0; i < free.length; i++) {
        for (let j = i + 1; j < free.length; j++) {
          const at = forwardMeeting(free[i], free[j], 2 * partLength);
          if (at && (!best || at.score < best.at.score)) best = { at, pair: [free[i], free[j]] };
        }
      }
      if (!best) break;
      const hub = { node, x: best.at.x, y: best.at.y, xi: xs.add(best.at.x), yi: ys.add(best.at.y) };
      hubs.push(hub);
      for (const e of [...free]) {
        const rx = hub.x - e.x;
        const ry = hub.y - e.y;
        const aimsAtHub =
          rx * e.dir[0] + ry * e.dir[1] > 0 && Math.abs(rx * e.dir[1] - ry * e.dir[0]) < near;
        if (best.pair.includes(e) || aimsAtHub) {
          e.hub = hub;
          free.splice(free.indexOf(e), 1);
        }
      }
    }
  }

  // Line up the leads of one node, closest first, unless the parts would sit on each other.
  const lineUp = (coords, key, cross, axis) => {
    const members = new Map(); // root -> parts in that row or column
    for (const p of parts) if (p.axis === axis) members.set(coords.root(p.ends[0][key]), [p]);
    const range = (p) => [p.ends[0][cross], p.ends[1][cross]].sort((a, b) => a - b);
    const pairs = [];
    for (const [node, ends] of endsByNode) {
      const row = ends.filter((e) => e.part.axis === axis).concat(hubs.filter((h) => h.node === node));
      for (let i = 0; i < row.length; i++) {
        for (let j = i + 1; j < row.length; j++) pairs.push([row[i], row[j], near]);
      }
    }
    for (let i = 0; i < hubs.length; i++) {
      for (let j = i + 1; j < hubs.length; j++) pairs.push([hubs[i], hubs[j], near / 2]);
    }
    const gap = ([a, b]) => Math.abs(coords.get(a[key]) - coords.get(b[key]));
    pairs.sort((p, q) => gap(p) - gap(q));
    for (const pair of pairs) {
      if (gap(pair) >= pair[2]) continue;
      const ra = coords.root(pair[0][key]);
      const rb = coords.root(pair[1][key]);
      if (ra === rb) continue;
      const pa = members.get(ra) || [];
      const pb = members.get(rb) || [];
      const clash = pa.some((p) =>
        pb.some((q) => {
          const [p0, p1] = range(p);
          const [q0, q1] = range(q);
          return Math.max(p0, q0) < Math.min(p1, q1);
        })
      );
      if (clash) continue;
      coords.tie(pair[0][key], pair[1][key]);
      members.set(coords.root(pair[0][key]), pa.concat(pb));
    }
  };
  lineUp(ys, "yi", "x", "h");
  lineUp(xs, "xi", "y", "v");

  const points = parts.flatMap((p) => p.ends).concat(hubs);
  const minX = Math.min(...points.map((p) => xs.get(p.xi)));
  const minY = Math.min(...points.map((p) => ys.get(p.yi)));
  const extent = Math.max(
    ...points.map((p) => Math.max(xs.get(p.xi) - minX, ys.get(p.yi) - minY))
  );
  const scale = Math.min(cellsPerPart / partLength, 96 / Math.max(1, extent));
  const toGrid = (p) => [
    Math.round((xs.get(p.xi) - minX) * scale) + PAD,
    Math.round((ys.get(p.yi) - minY) * scale) + PAD,
  ];
  for (const h of hubs) h.g = toGrid(h);

  for (const p of parts) {
    const [a, b] = p.ends;
    a.g = toGrid(a);
    b.g = toGrid(b);
    if (p.axis !== "d") {
      // Short symbols, such as capacitor plates, grow around their centre.
      const k = p.axis === "h" ? 0 : 1;
      if (Math.abs(b.g[k] - a.g[k]) < MIN_CELLS) {
        const centre = (k === 0 ? xs.get(a.xi) + xs.get(b.xi) : ys.get(a.yi) + ys.get(b.yi)) / 2;
        const mid = Math.round((centre - (k === 0 ? minX : minY)) * scale) + PAD;
        const sign = (k === 0 ? b.x - a.x : b.y - a.y) < 0 ? -1 : 1;
        a.g[k] = mid - (sign * MIN_CELLS) / 2;
        b.g[k] = mid + (sign * MIN_CELLS) / 2;
      }
      a.out = p.axis === "h" ? [Math.sign(a.g[0] - b.g[0]), 0] : [0, Math.sign(a.g[1] - b.g[1])];
      b.out = [-a.out[0], -a.out[1]];
      continue;
    }
    // A diagonal part sits on the straight line between its corners, off the grid if needed.
    if (!a.hub && !b.hub) {
      if (Math.hypot(b.g[0] - a.g[0], b.g[1] - a.g[1]) < MIN_CELLS) return null;
      continue;
    }
    const from = a.hub ? a.hub.g : a.g;
    const to = b.hub ? b.hub.g : b.g;
    const dist = Math.hypot(to[0] - from[0], to[1] - from[1]);
    if (dist < MIN_CELLS) return null;
    const len = Math.min(dist, Math.max(MIN_CELLS, p.length * scale));
    const start = !a.hub ? 0 : !b.hub ? dist - len : (dist - len) / 2;
    const along = (d) =>
      [0, 1].map((k) => Math.round((from[k] + ((to[k] - from[k]) * d) / dist) * GRID) / GRID);
    const snug = (d) => (d < 1 ? 0 : d > dist - 1 ? dist : d);
    a.g = along(snug(start));
    b.g = along(snug(start + len));
  }
  return { parts, hubs };
}

/** Routes every node over the placed parts. Returns the wires, or null if a node has no path. */
function routeNodes(placed, order, gnd) {
  const { parts, hubs } = placed;

  // --- what is in the way ---
  const blockedPoint = new Set(); // grid points under a part
  const blockedEdge = new Set(); // grid edges under a part
  const pinNode = new Map(); // points that belong to one node: pins, hubs, bends
  const slanted = []; // { node, a, b }: diagonal parts (node null) and their leads
  const hk = (x, y) => `h${x},${y}`;
  const vk = (x, y) => `v${x},${y}`;

  for (const p of parts) {
    for (const e of p.ends) {
      const k = ptKey(e.g[0], e.g[1]);
      if (pinNode.has(k) && pinNode.get(k) !== e.node) return null;
      pinNode.set(k, e.node);
    }
  }
  for (const h of hubs) {
    const k = ptKey(h.g[0], h.g[1]);
    if (pinNode.has(k) && pinNode.get(k) !== h.node) return null;
    pinNode.set(k, h.node);
  }
  for (const p of parts) {
    const [a, b] = p.ends.map((e) => e.g);
    if (p.axis === "d") {
      slanted.push({ node: null, a, b });
      for (const e of p.ends) {
        if (e.hub && !samePoint(e.hub.g, e.g)) slanted.push({ node: e.node, a: e.g, b: e.hub.g });
      }
      continue;
    }
    const k = p.axis === "h" ? 0 : 1;
    const lo = Math.min(a[k], b[k]);
    const hi = Math.max(a[k], b[k]);
    for (let v = lo; v < hi; v++) {
      blockedEdge.add(k === 0 ? hk(v, a[1]) : vk(a[0], v));
      if (v > lo) blockedPoint.add(k === 0 ? ptKey(v, a[1]) : ptKey(a[0], v));
    }
  }
  for (const k of pinNode.keys()) if (blockedPoint.has(k)) return null;

  const edgeOwner = new Map();
  const slantBlocks = (node, a, b) =>
    slanted.some(
      (s) =>
        segmentsProperCross(a, b, s.a, s.b) ||
        (s.node !== node &&
          (pointStrictlyOnSegment(a, s.a, s.b) || pointStrictlyOnSegment(b, s.a, s.b))) ||
        pointStrictlyOnSegment(s.a, a, b) ||
        pointStrictlyOnSegment(s.b, a, b)
    );
  const edgeKey = (a, b) =>
    a[1] === b[1] ? hk(Math.min(a[0], b[0]), a[1]) : vk(a[0], Math.min(a[1], b[1]));
  const edgeFree = (node, a, b) => {
    const k = edgeKey(a, b);
    if (blockedEdge.has(k)) return false;
    if (edgeOwner.has(k) && edgeOwner.get(k) !== node) return false;
    return !slantBlocks(node, a, b);
  };
  const pointFree = (node, x, y) => {
    const k = ptKey(x, y);
    return !blockedPoint.has(k) && (!pinNode.has(k) || pinNode.get(k) === node);
  };
  const foreignAt = (node, x, y) => {
    const has = (k) => edgeOwner.has(k) && edgeOwner.get(k) !== node;
    return {
      h: has(hk(x - 1, y)) || has(hk(x, y)),
      v: has(vk(x, y - 1)) || has(vk(x, y)),
    };
  };

  // --- the points each node has to join ---
  const terminals = new Map();
  for (const p of parts) {
    for (const e of p.ends) {
      if (!terminals.has(e.node)) terminals.set(e.node, []);
      if (!e.hub) terminals.get(e.node).push({ g: e.g, out: e.out || null, end: e });
    }
  }
  for (const h of hubs) terminals.get(h.node).push({ g: h.g, out: null });

  // A rail drawn clear of its parts sits as far out as the rail on their other side.
  const stubFor = (terms) => {
    const leads = [];
    for (const t of terms) {
      if (!t.out) continue;
      const k = t.out[0] ? 0 : 1;
      const other = t.end.part.ends.find((e) => e !== t.end);
      const rail = (terminals.get(other.node) || [])
        .filter((o) => o.end !== other && (!o.out || o.out[k] === 0))
        .map((o) => (o.g[k] - other.g[k]) * other.out[k])
        .filter((d) => d >= 0);
      if (rail.length) leads.push(Math.min(...rail));
    }
    return leads.length ? clamp(median(leads), 2, 6) : 3;
  };

  /** One straight rail; `flip` swaps x and y so the same code draws vertical rails. */
  const tryRail = (node, terms, flip, at, jog) => {
    const u = flip ? 1 : 0; // along the rail
    const w = 1 - u; // across it
    const runs = []; // [from, to] straight runs
    const point = (a, b) => (flip ? [b, a] : [a, b]);
    const joins = [];
    let cost = 0;
    for (const t of terms) {
      const tu = t.g[u];
      const tw = t.g[w];
      if (t.out && t.out[u] !== 0 && tw !== at) {
        const turn = tu + t.out[u] * jog;
        runs.push([t.g, point(turn, tw)], [point(turn, tw), point(turn, at)]);
        joins.push(turn);
        cost += 12;
        continue;
      }
      if (t.out && t.out[w] !== 0 && (at - tw) * t.out[w] <= 0) {
        if (at !== tw) return null; // the rail is behind the part
        cost += 8;
      }
      if (tw !== at) runs.push([t.g, point(tu, at)]);
      joins.push(tu);
    }
    const lo = Math.min(...joins);
    const hi = Math.max(...joins);
    if (lo !== hi) runs.push([point(lo, at), point(hi, at)]);

    const edges = new Map();
    const touched = new Map(); // point -> { h, v }
    for (const [a, b] of runs) {
      const step = [Math.sign(b[0] - a[0]), Math.sign(b[1] - a[1])];
      for (let p = a; !samePoint(p, b); ) {
        const q = [p[0] + step[0], p[1] + step[1]];
        if (!edgeFree(node, p, q)) return null;
        edges.set(edgeKey(p, q), [p, q]);
        for (const c of [p, q]) {
          const k = ptKey(c[0], c[1]);
          const seen = touched.get(k) || { p: c, h: 0, v: 0 };
          touched.set(k, seen);
        }
        p = q;
      }
    }
    for (const [p, q] of edges.values()) {
      const dir = p[1] === q[1] ? "h" : "v";
      touched.get(ptKey(p[0], p[1]))[dir] += 1;
      touched.get(ptKey(q[0], q[1]))[dir] += 1;
    }
    let crossings = 0;
    for (const { p, h, v } of touched.values()) {
      if (!pointFree(node, p[0], p[1])) return null;
      const foreign = foreignAt(node, p[0], p[1]);
      if (!foreign.h && !foreign.v) continue;
      const passes = (h === 2 && v === 0 && !foreign.h) || (v === 2 && h === 0 && !foreign.v);
      if (!passes) return null;
      crossings += 1;
    }
    return { edges: [...edges.values()], cost: cost + edges.size + 20 * crossings };
  };

  const bestRail = (node, terms) => {
    const stub = stubFor(terms);
    let best = null;
    for (const flip of [false, true]) {
      const u = flip ? 1 : 0;
      const w = 1 - u;
      const rails = new Map(); // position -> extra cost
      const offer = (at, extra) => rails.set(at, Math.min(extra, rails.get(at) ?? Infinity));
      for (const t of terms) if (!t.out || t.out[w] === 0) offer(t.g[w], 0);
      const low = terms.filter((t) => t.out && t.out[w] > 0).map((t) => t.g[w]);
      const high = terms.filter((t) => t.out && t.out[w] < 0).map((t) => t.g[w]);
      const floor = low.length ? Math.max(...low) : null;
      const ceiling = high.length ? Math.min(...high) : null;
      if (floor !== null && ceiling !== null) {
        const mid = Math.round((floor + ceiling) / 2);
        for (let at = floor; at <= ceiling; at++) offer(at, Math.abs(at - mid));
      } else if (floor !== null || ceiling !== null) {
        const edge = floor ?? ceiling;
        const sign = floor !== null ? 1 : -1;
        for (let s = 0; s <= 8; s++) {
          offer(edge + sign * s, Math.abs(s - stub) * (terms.length + 2));
        }
      }
      for (const [at, extra] of rails) {
        for (const jog of [2, 3, 1, 4]) {
          const rail = tryRail(node, terms, flip, at, jog);
          if (!rail) continue;
          const cost = rail.cost + extra + (jog === 2 ? 0 : 2);
          if (!best || cost < best.cost) best = { edges: rail.edges, cost };
        }
      }
    }
    return best;
  };

  // --- fallback: A* from pin to pin, for nodes one rail cannot serve ---
  const all = parts.flatMap((p) => p.ends.map((e) => e.g)).concat(hubs.map((h) => h.g));
  const bounds = {
    x0: Math.floor(Math.min(...all.map((g) => g[0]))) - 6,
    x1: Math.ceil(Math.max(...all.map((g) => g[0]))) + 6,
    y0: Math.floor(Math.min(...all.map((g) => g[1]))) - 6,
    y1: Math.ceil(Math.max(...all.map((g) => g[1]))) + 6,
  };
  const searchPath = (node, start, goals) => {
    const goalSet = new Set(goals.map((g) => ptKey(g[0], g[1])));
    const estimate = (x, y) => {
      let best = Infinity;
      for (const g of goals) best = Math.min(best, Math.abs(x - g[0]) + Math.abs(y - g[1]));
      return best;
    };
    const heap = new MinHeap();
    const startDir = start.out ? (start.out[0] ? 0 : 1) : 2;
    const key = (x, y, d) => `${x},${y},${d}`;
    const first = key(start.g[0], start.g[1], startDir);
    const score = new Map([[first, 0]]);
    const from = new Map();
    heap.push([estimate(...start.g), 0, start.g[0], start.g[1], startDir]);
    for (let i = 0; i < 25000 && heap.size > 0; i++) {
      const [, g, x, y, d] = heap.pop();
      const here = key(x, y, d);
      if (g !== score.get(here)) continue;
      if (goalSet.has(ptKey(x, y))) {
        const path = [];
        for (let k = here; k; k = from.get(k)) path.push(k.split(",").slice(0, 2).map(Number));
        return { path: path.reverse(), cost: g };
      }
      const crossing = foreignAt(node, x, y);
      for (const [dx, dy, nd] of [[1, 0, 0], [-1, 0, 0], [0, 1, 1], [0, -1, 1]]) {
        if (d !== nd && (crossing.h || crossing.v)) continue; // no bends on another wire
        const nx = x + dx;
        const ny = y + dy;
        if (nx < bounds.x0 || nx > bounds.x1 || ny < bounds.y0 || ny > bounds.y1) continue;
        if (!pointFree(node, nx, ny) || !edgeFree(node, [x, y], [nx, ny])) continue;
        const foreign = foreignAt(node, nx, ny);
        if (nd === 0 ? foreign.h : foreign.v) continue;
        const over = nd === 0 ? foreign.v : foreign.h;
        if (over && goalSet.has(ptKey(nx, ny))) continue;
        const ng = g + 1 + (over ? 20 : 0) + (d !== 2 && d !== nd ? 5 : 0);
        const nkey = key(nx, ny, nd);
        if (ng < (score.get(nkey) ?? Infinity)) {
          score.set(nkey, ng);
          from.set(nkey, here);
          heap.push([ng + estimate(nx, ny), ng, nx, ny, nd]);
        }
      }
    }
    return null;
  };

  const commit = (node, edges) => {
    const dirs = new Map();
    for (const [p, q] of edges) {
      edgeOwner.set(edgeKey(p, q), node);
      const bit = p[1] === q[1] ? 1 : 2;
      for (const c of [p, q]) {
        const k = ptKey(c[0], c[1]);
        dirs.set(k, (dirs.get(k) || 0) | bit);
      }
    }
    for (const [k, bits] of dirs) if (bits === 3) pinNode.set(k, node);
  };

  const spread = (terms) => {
    const span = (k) => Math.max(...terms.map((t) => t.g[k])) - Math.min(...terms.map((t) => t.g[k]));
    return span(0) + span(1);
  };
  const queue = [...terminals]
    .map(([node, terms]) => {
      const seen = new Set();
      const unique = terms.filter((t) => !seen.has(ptKey(...t.g)) && seen.add(ptKey(...t.g)));
      return { node, terms: unique, spread: terms.length ? spread(terms) : 0 };
    })
    .filter((n) => n.terms.length > 1)
    .sort((a, b) => (order === "long" ? b.spread - a.spread : a.spread - b.spread));
  if (order === "ground") queue.sort((a, b) => (b.node === gnd) - (a.node === gnd));

  let cost = 0;
  let searched = 0;
  for (const { node, terms } of queue) {
    const rail = bestRail(node, terms);
    if (rail) {
      commit(node, rail.edges);
      cost += rail.cost;
      continue;
    }
    searched += 1;
    const joined = [terms[0].g];
    const left = terms.slice(1);
    while (left.length > 0) {
      const gap = (t) => Math.min(...joined.map((j) => Math.abs(t.g[0] - j[0]) + Math.abs(t.g[1] - j[1])));
      left.sort((a, b) => gap(a) - gap(b));
      const found = searchPath(node, left.shift(), joined);
      if (!found) return null;
      commit(node, found.path.slice(1).map((q, i) => [found.path[i], q]));
      joined.push(...found.path);
      cost += found.cost;
    }
  }
  return { edgeOwner, terminals, blockedPoint, pinNode, foreignAt, slanted, cost, searched };
}

class MinHeap {
  constructor() {
    this.items = [];
  }
  get size() {
    return this.items.length;
  }
  push(item) {
    const a = this.items;
    let i = a.push(item) - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (a[p][0] <= a[i][0]) break;
      [a[p], a[i]] = [a[i], a[p]];
      i = p;
    }
  }
  pop() {
    const a = this.items;
    const top = a[0];
    const last = a.pop();
    if (a.length === 0) return top;
    a[0] = last;
    for (let i = 0; ; ) {
      let m = i;
      for (const c of [2 * i + 1, 2 * i + 2]) if (c < a.length && a[c][0] < a[m][0]) m = c;
      if (m === i) return top;
      [a[m], a[i]] = [a[i], a[m]];
      i = m;
    }
  }
}

/** The lowest, then leftmost, point of the ground node with room for the symbol under it. */
function groundAnchor(routed, gnd) {
  const points = new Map();
  for (const t of routed.terminals.get(gnd) || []) points.set(ptKey(...t.g), t.g);
  for (const [k, node] of routed.edgeOwner) {
    if (node !== gnd) continue;
    const [x, y] = k.slice(1).split(",").map(Number);
    const q = k[0] === "h" ? [x + 1, y] : [x, y + 1];
    points.set(ptKey(x, y), [x, y]);
    points.set(ptKey(...q), q);
  }
  const sorted = [...points.values()].sort((a, b) => b[1] - a[1] || a[0] - b[0]);
  const busy = (x, y) => {
    const f = routed.foreignAt(null, x, y);
    return f.h || f.v || routed.blockedPoint.has(ptKey(x, y)) || routed.pinNode.has(ptKey(x, y));
  };
  const clear = ([x, y]) => {
    const here = routed.foreignAt(gnd, x, y);
    return !here.h && !here.v && !busy(x, y + 1) && !busy(x, y + 2);
  };
  return sorted.find(clear) || (routed.terminals.get(gnd) || [])[0]?.g || null;
}

/** Joins grid edges into wires, split wherever something of the same node connects. */
function wireSegments(routed, placed, gnd, anchor) {
  const stops = new Set();
  for (const p of placed.parts) for (const e of p.ends) stops.add(`${e.node}|${ptKey(...e.g)}`);
  for (const h of placed.hubs) stops.add(`${h.node}|${ptKey(...h.g)}`);
  if (anchor) stops.add(`${gnd}|${ptKey(...anchor)}`);

  const { edgeOwner } = routed;
  const segments = [];
  for (const [k, node] of edgeOwner) {
    const horizontal = k[0] === "h";
    const [x, y] = k.slice(1).split(",").map(Number);
    const step = horizontal ? [1, 0] : [0, 1];
    const along = (p) => `${k[0]}${p[0]},${p[1]}`;
    const isStop = (p) => {
      if (stops.has(`${node}|${ptKey(...p)}`)) return true;
      const sides = horizontal
        ? [`v${p[0]},${p[1] - 1}`, `v${p[0]},${p[1]}`]
        : [`h${p[0] - 1},${p[1]}`, `h${p[0]},${p[1]}`];
      return sides.some((s) => edgeOwner.get(s) === node);
    };
    const before = [x - step[0], y - step[1]];
    if (edgeOwner.get(along(before)) === node && !isStop([x, y])) continue; // not a first edge
    let end = [x + step[0], y + step[1]];
    while (!isStop(end) && edgeOwner.get(along(end)) === node) {
      end = [end[0] + step[0], end[1] + step[1]];
    }
    segments.push([[x, y], end]);
  }
  for (const s of routed.slanted) if (s.node !== null) segments.push([s.a, s.b]);
  return segments;
}

function partsCollide(parts) {
  for (let i = 0; i < parts.length; i++) {
    for (let j = i + 1; j < parts.length; j++) {
      const [a1, a2] = parts[i].ends.map((e) => e.g);
      const [b1, b2] = parts[j].ends.map((e) => e.g);
      if (
        segmentsProperCross(a1, a2, b1, b2) ||
        pointStrictlyOnSegment(a1, b1, b2) ||
        pointStrictlyOnSegment(a2, b1, b2) ||
        pointStrictlyOnSegment(b1, a1, a2) ||
        pointStrictlyOnSegment(b2, a1, a2) ||
        collinearOverlap(a1, a2, b1, b2)
      ) {
        return true;
      }
    }
  }
  return false;
}

/**
 * Returns { xmlLines, placedElements, layoutMode, cost, searched }, or null when the photo
 * gives no usable drawing. `elementToXml` writes one part between two pixel positions.
 */
export function layoutCircuitFromGeometry(elements, layout, elementToXml) {
  const drawn = elements.filter((el) => el.n1 !== el.n2); // a shorted part carries nothing
  const matched = matchElementsToLayout(drawn, layout);
  if (!matched) return null;
  const gnd = chooseGroundNode(drawn);
  const px = (g) => [Math.round(g[0] * GRID), Math.round(g[1] * GRID)];

  let best = null;
  for (const tolerance of [0.4, 0.15]) {
    for (const cellsPerPart of [6, 8, 11]) {
      const placed = placeParts(matched, cellsPerPart, tolerance);
      if (!placed || partsCollide(placed.parts)) continue;
      for (const order of ["short", "ground", "long"]) {
        const routed = routeNodes(placed, order, gnd);
        if (!routed) continue;
        const cost = (routed.cost * 6) / cellsPerPart + 60 * routed.searched;
        if (best && best.cost <= cost) continue;

        const anchor = groundAnchor(routed, gnd);
        const xmlLines = [];
        const placedElements = [];
        for (const p of placed.parts) {
          placedElements.push({ idx: xmlLines.length, el: p.el });
          xmlLines.push(elementToXml(p.el, px(p.ends[0].g), px(p.ends[1].g)));
        }
        for (const [a, b] of wireSegments(routed, placed, gnd, anchor)) {
          xmlLines.push(`  <w x="${px(a).join(" ")} ${px(b).join(" ")}" f="0"/>`);
        }
        if (anchor) {
          const [x, y] = px(anchor);
          xmlLines.push(`  <g x="${x} ${y} ${x} ${y + 2 * GRID}" f="0"/>`);
        }
        if (!verifyGeometryLayout(xmlLines, drawn, gnd)) continue;
        best = { xmlLines, placedElements, layoutMode: "geometry", cost, searched: routed.searched };
      }
      if (best && best.searched === 0) return best;
    }
  }
  return best;
}
