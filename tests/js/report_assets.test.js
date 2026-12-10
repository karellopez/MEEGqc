/* The subject report's page script without the DOM (meg_qc/report/assets: core.js, kinds.js, layout.js), run in
   Node by tests/test_report_assets_js.py with the values Python computes for the same inputs (the first argument,
   a JSON file). Each check prints "ok <name>"; the first failure throws and exits non-zero. */
"use strict";
const assert = require("assert");
const fs = require("fs");
const path = require("path");

const ASSETS = path.join(__dirname, "..", "..", "meg_qc", "report", "assets");
const M = require(path.join(ASSETS, "core.js"));
require(path.join(ASSETS, "kinds.js"));
require(path.join(ASSETS, "layout.js"));
const K = M.kinds, L = M.layout;
const PY = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));

function check(name, fn) { fn(); console.log("ok " + name); }
const close = (a, b, tol = 1e-12) => Math.abs(a - b) <= tol * Math.max(1, Math.abs(a), Math.abs(b));

check("binary arrays decode as numpy wrote them, once", () => {
  for (const [dtype, holder, values] of PY.arrays) {
    const got = M.dec(holder);
    assert.strictEqual(got.length, values.length, dtype);
    values.forEach((v, i) => assert.ok(v === null ? Number.isNaN(got[i]) : close(got[i], v, dtype === "f4" ? 1e-6 : 0), dtype));
    assert.strictEqual(M.dec(holder), got, "decoded once and kept");
  }
  assert.deepStrictEqual(M.plain(PY.arrays[0][1]).map((v) => v === null), PY.arrays[0][2].map((v) => v === null));
});

check("a value per sphere is given to each of its vertices, a list or a binary array", () => {
  assert.deepStrictEqual(M.each(["a", "b"], 3), ["a", "a", "a", "b", "b", "b"]);
  const per = PY.each;
  const got = M.resolve({ intensity: per.spec, text: { $each: per.text, times: per.times } }, null, () => null);
  assert.strictEqual(got.intensity.length, per.values.length * per.times);
  got.intensity.forEach((v, i) => assert.ok(close(v, per.values[Math.floor(i / per.times)], 1e-6), String(i)));
  assert.deepStrictEqual(got.text.slice(per.times - 1, per.times + 1), [per.text[0], per.text[1]]);
  const shared = { sphere_text: { $each: ["a", "b"], times: 2 } };
  assert.deepStrictEqual(M.resolve({ text: { $ref: "sphere_text" } }, null, (n) => shared[n]).text, ["a", "a", "b", "b"],
    "a shared value held once for two traces, spread for each");
});

check("quantiles and the robust normalization are numpy's and meg_qc.summaries'", () => {
  const s = M.finiteSorted(PY.stats.values);
  for (const [q, want] of PY.stats.quantiles) assert.ok(close(M.quantileSorted(s, q), want), String(q));
  M.robustNormalize(PY.stats.values).forEach((v, i) => {
    const want = PY.stats.robust[i];
    assert.ok(want === null ? Number.isNaN(v) : close(v, want, 1e-12), String(i));
  });
  M.robustNormalize(PY.stats.flat).forEach((v, i) => assert.ok(close(v, PY.stats.flat_robust[i]), "IQR 0"));
  assert.deepStrictEqual(M.valueRange([3, 3, 3]).map((v) => +v.toFixed(6)), [3, 3.003]);
  assert.deepStrictEqual(M.valueRange([]), [0, 1]);
});

check("the envelope keeps every peak and dip and every sample of a short span", () => {
  const y = Float64Array.from({ length: 10000 }, (_, i) => Math.sin(i / 7) + (i === 4321 ? 50 : 0) - (i === 777 ? 40 : 0));
  const idx = M.envelope(y, 0, y.length - 1, 200);
  assert.ok(idx.length <= 400 && idx.includes(4321) && idx.includes(777));
  assert.deepStrictEqual(idx.slice().sort((a, b) => a - b), idx, "in time order");
  assert.deepStrictEqual(M.envelope(y, 10, 50, 200), Array.from({ length: 41 }, (_, i) => 10 + i));
  assert.deepStrictEqual(M.envelope(y, 50, 10, 200), []);
  assert.strictEqual(M.bsearch([0, 1, 2, 3, 4], 2.5), 3);
});

check("tokens resolve to the palette's colors for the mode, with their alpha", () => {
  const ctx = M.colorContext(PY.colors, PY.colors.default, "dash", "light");
  const dark = M.colorContext(PY.colors, PY.colors.default, "dash", "dark");
  assert.strictEqual(M.token(ctx, "@p:metric.STD"), PY.expect.std_light);
  assert.strictEqual(M.token(dark, "@p:metric.STD"), PY.expect.std_dark);
  assert.strictEqual(M.token(ctx, "@u:fg"), PY.expect.fg_light);
  assert.ok(/^rgba\(\d+,\d+,\d+,0\.4\)$/.test(M.token(ctx, "@u:fg/0.4")));
  assert.strictEqual(M.token(ctx, "@p:area.Left Frontal"), PY.expect.left_frontal_light);
  assert.strictEqual(M.token(ctx, "@p:area.Somewhere else"), PY.expect.extra_light, "an area the palette lacks");
  assert.deepStrictEqual(M.token(ctx, "@cs:topo"), PY.colors.colormaps[PY.colors.palettes[PY.colors.default].scales.topo]);
  assert.strictEqual(M.token(ctx, "plain text"), "plain text");
});

check("shared resources are put back, replaced or merged, binary arrays untouched", () => {
  const ctx = M.colorContext(PY.colors, PY.colors.default, "read", "dark");
  const shared = { head: { type: "mesh3d", x: [1, 2] }, grid: { bdata: "AAAAAAAA8D8=", dtype: "f8" } };
  const spec = { data: [{ $ref: "head", opacity: 0.4, color: "@u:fg" }, { x: { $ref: "grid" }, y: shared.grid }] };
  const out = M.resolve(spec, ctx, (n) => shared[n]);
  assert.deepStrictEqual(out.data[0], { type: "mesh3d", x: [1, 2], opacity: 0.4, color: PY.expect.fg_read_dark });
  assert.strictEqual(out.data[1].x, shared.grid, "replaced by the resource itself");
  assert.strictEqual(out.data[1].y, shared.grid, "a binary array kept, never copied");
  assert.deepStrictEqual(spec.data[0], { $ref: "head", opacity: 0.4, color: "@u:fg" }, "the spec left as it was");
});

check("the channel x epoch map sorts by median, draws its profiles and veils every flagged cell", () => {
  const s = PY.cem.spec;
  const fig = K.cem(JSON.parse(JSON.stringify(s)), {});
  const heat = fig.data.find((t) => t.type === "heatmap");
  assert.deepStrictEqual(heat.customdata, PY.cem.sorted_names);
  heat.z.forEach((row, r) => row.forEach((v, c) => assert.ok(close(v, PY.cem.sorted_rows[r][c]))));
  const top = fig.data.find((t) => t.name === "Median across channels");
  top.y.forEach((v, i) => assert.ok(close(v, PY.cem.top_median[i], 1e-12), "the top profile is numpy's median"));
  for (const i of fig.qc.traces) assert.strictEqual(fig.data[i].meta, "qc");
  for (const i of fig.qc.shapes) assert.strictEqual(fig.layout.shapes[i].name, "qc");
  const veil = fig.data.find((t) => t.type === "heatmap" && t.meta === "qc");
  const veiled = [];
  veil.z.forEach((row, r) => row.forEach((v, c) => { if (v === 1) veiled.push([veil.customdata[r], c]); }));
  assert.deepStrictEqual(veiled.sort(), PY.cem.flagged_cells.sort(), "every flagged cell under its veil, and only those");
  assert.strictEqual(fig.qc.shapes.length, 2 * PY.cem.flagged_epochs, "each flagged epoch outlined over a halo");
  const natural = K.cem(JSON.parse(JSON.stringify(s)), { order: "natural" });
  assert.deepStrictEqual(natural.data.find((t) => t.type === "heatmap").customdata, s.names);
});

check("a long trace is drawn at the screen's resolution and in full when zoomed", () => {
  const s = PY.longtrace;
  const whole = K.traceIndexes(s, NaN, NaN, 500);
  assert.ok(whole.length <= 1000 && whole.length > 400);
  const zoom = K.traceIndexes(s, 10.0, 10.5, 500);
  const [x] = K.tracePoints(s, zoom);
  assert.ok(x[0] <= 10.0 && x[x.length - 1] >= 10.5 && zoom.length >= 0.5 * s.fs, "every sample of half a second");
  const fig = K.longtrace(s, {}, 800);
  assert.strictEqual(fig.data[0].type, "scattergl");
  assert.deepStrictEqual(fig.qc.shapes.map((i) => fig.layout.shapes[i].name), ["qc", "qc"], "the threshold and its halo");
  assert.strictEqual(fig.data.filter((t) => t.meta === "qc").length, 1, "the events above the threshold, QC");
});

check("boxes color each cell by its value and group their outlines by area", () => {
  const ctx = M.colorContext(PY.colors, PY.colors.default, "dash", "light");
  const fig = K.boxes(PY.boxes, {}, ctx);
  const cells = fig.layout.shapes.filter((x) => x.type === "rect" && x.line.color === "@u:surface");
  assert.strictEqual(cells.length, PY.boxes.layers[0].names.length);
  assert.strictEqual(cells[PY.expect.lowest_cell].fillcolor, M.scaleColor(PY.colors.colormaps["Red-Blue"], 0));
  for (const area of PY.boxes.areas) assert.ok(fig.regions[area].length >= 1, area);
  assert.ok(fig.data.some((t) => t.meta === "area"), "one legend entry per area");
  assert.deepStrictEqual(K.boxes(Object.assign({}, PY.boxes, { controls: [{ title: "Color map", colormap: "boxes" }] }), {}, ctx).controls,
    [{ title: "Color map", colormap: "boxes" }], "the boxes keep their Color map (the page puts Reverse beside it)");
  const rev = K.boxes(PY.boxes, { reverse: true }, ctx).layout.shapes.filter((x) => x.type === "rect" && x.line.color === "@u:surface");
  assert.strictEqual(rev[PY.expect.lowest_cell].fillcolor, M.scaleColor(PY.colors.colormaps["Red-Blue"], 1), "Reverse: the lowest the top color");
  const marked = K.boxes(Object.assign({}, PY.boxes, { marks: [{ key: "noisy", shape: "circle", color: "@p:qc.noisy", cells: PY.boxes.layers[0].cells, names: ["A", "B", "C"] }] }), {}, ctx);
  const c = M.dec(PY.boxes.layers[0].cells), marks = marked.qc.shapes.map((i) => marked.layout.shapes[i]);
  assert.strictEqual(marks.length, 6, "a mark and its halo per channel");
  marks.forEach((m, i) => { const k = Math.floor(i / 2);
    assert.ok(m.x0 >= c[4 * k] && m.x1 <= c[4 * k + 2] && m.y0 >= c[4 * k + 1] && m.y1 <= c[4 * k + 3], `mark ${k} inside its own cell`); });
});

check("the bands of the middle 90 % and 50 % are two colors, each palette's own, in every theme", () => {
  for (const name of Object.keys(PY.colors.palettes)) for (const read of ["dash", "read"]) for (const mode of ["light", "dark"]) {
    const ctx = M.colorContext(PY.colors, name, read, mode), pal = PY.colors.palettes[name];
    const b90 = M.token(ctx, "@p:band90"), b50 = M.token(ctx, "@p:band50");
    assert.strictEqual(b90, pal.band90, `${name} ${read} ${mode}`);
    assert.strictEqual(b50, pal.band50, `${name} ${read} ${mode}`);
    assert.notStrictEqual(b90, b50, "two states that read as two");
  }
});

check("a channel table stands beside its figure only while the figure keeps its least width", () => {
  assert.ok(L.sideBySide(1100, 480, 370, 14));
  assert.ok(!L.sideBySide(700, 480, 370, 14), "a 1024 px page's card: the table under the figure");
  assert.ok(L.sideBySide(864, 480, 370, 14) && !L.sideBySide(863, 480, 370, 14));
});

check("a reader's turn and zoom are kept through every redraw", () => {
  const cam = { eye: { x: 1, y: 2, z: 0.5 }, center: { x: 0, y: 0, z: 0 }, up: { x: 0, y: 0, z: 1 } };
  const figure = { scene: { camera: cam }, xaxis: { range: [2, 9] } };
  const view = L.viewChange({}, figure, { "scene.camera": cam, "xaxis.range[0]": 2, "xaxis.range[1]": 9 });
  assert.deepStrictEqual(view, { scene: cam, xaxis: [2, 9] });
  const rebuilt = L.keepView({ scene: { camera: { eye: { x: 0, y: -2, z: 0 } }, aspectmode: "data" }, xaxis: { title: "f" } }, view);
  assert.strictEqual(rebuilt.uirevision, "reader", "plotly keeps what the reader changed by hand");
  assert.deepStrictEqual(rebuilt.scene, { camera: cam, aspectmode: "data" }, "the camera the reader left, the rest the figure's");
  assert.deepStrictEqual(rebuilt.xaxis, { title: "f", range: [2, 9], autorange: false });
  assert.deepStrictEqual(L.viewChange(view, figure, { "xaxis.autorange": true }), { scene: cam }, "an axis given back to its own range");
  assert.strictEqual(L.keepView({}, undefined).uirevision, "reader");
});

check("a card takes the columns its figures need, side by side or stacked", () => {
  const W = 1200, gap = 16;
  assert.ok(close(L.spanWidth(12, W, gap), W));
  assert.deepStrictEqual(L.cardSpan(6, [300], W, gap), { span: 6, stack: false });
  const side = L.cardSpan(6, [420, 420], W, gap);
  assert.ok(side.span > 6 && !side.stack && L.spanWidth(side.span, W, gap) >= L.needSide([420, 420]));
  const stacked = L.cardSpan(4, [700, 700], 900, gap);
  assert.ok(stacked.stack && L.spanWidth(stacked.span, 900, gap) >= L.needStacked([700, 700])
            && L.spanWidth(stacked.span - 1, 900, gap) < L.needStacked([700, 700]), "the fewest columns stacked");
  assert.strictEqual(L.cardSpan(4, [2000], 900, gap).span, 12, "a whole row at most");
  assert.ok(L.spanWidth(L.snapSpan(100, [500], W, gap), W, gap) >= L.needStacked([500]), "never narrower than it needs");
  assert.strictEqual(L.height(400, 300, 233), 300);
  assert.strictEqual(L.height(400, 300, 517), 520);
  assert.strictEqual(L.height(400, 300, NaN), 400);
  assert.strictEqual(L.presetSpan("read", 4, true), 12);
  assert.strictEqual(L.presetSpan("compare", 12, true), 6);
  assert.strictEqual(L.presetSpan("compare", 12, false), 12);
  assert.strictEqual(L.presetSpan("dash", 8, true), 8);
});

check("a row of buttons becomes a pick: too many choices, wider than its panel, or past its lines", () => {
  assert.strictEqual(L.MAX_BUTTONS, PY.max_buttons, "the page's rule and the markup's (page.MAX_BUTTONS) agree");
  assert.strictEqual(L.asPick(4, 30, 30, 200, 400, 2), false);
  assert.strictEqual(L.asPick(4, 62, 30, 200, 400, 2), false, "a card's row may wrap into two lines");
  assert.strictEqual(L.asPick(4, 70, 30, 200, 400, 2), true);
  assert.strictEqual(L.asPick(4, 30, 30, 401, 400, 2), true);
  assert.strictEqual(L.asPick(4, 30, 30, 200, 400, 1), false);
  assert.strictEqual(L.asPick(4, 62, 30, 200, 400, 1), true, "a top bar switch keeps to one line");
  assert.strictEqual(L.asPick(L.MAX_BUTTONS, 30, 30, 200, 4000, 1), false);
  assert.strictEqual(L.asPick(L.MAX_BUTTONS + 1, 30, 30, 200, 4000, 2), true, "60 runs are a pick on any screen");
  assert.deepStrictEqual(L.outside([[0, 0, 10, 10], [5, 5, 100.4, 20], [5, 5, 101, 20], [-1, 0, 5, 5]], [0, 0, 100, 100]), [2, 3]);
});

check("a pick's search finds every word, the label itself first, a number by its value", () => {
  const runs = Array.from({ length: 60 }, (_x, i) => String(i + 1).padStart(2, "0"));
  assert.deepStrictEqual(L.pickFilter(runs, "5"), [4, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 14, 24, 34, 44]);
  assert.deepStrictEqual(L.pickFilter(runs, "05"), [4]);
  assert.deepStrictEqual(L.pickFilter(runs, ""), runs.map((_x, i) => i), "an empty search keeps them all, in order");
  assert.deepStrictEqual(L.pickFilter(runs, "  "), runs.map((_x, i) => i));
  const tasks = ["noise", "rest", "restPartlyCloudy", "restThePresent", "All tasks"];
  assert.deepStrictEqual(L.pickFilter(tasks, "REST"), [1, 2, 3], "case aside, the label itself first");
  assert.deepStrictEqual(L.pickFilter(tasks, "tasks all"), [4], "every word, in any order");
  assert.deepStrictEqual(L.pickFilter(tasks, "cloudy"), [2]);
  assert.deepStrictEqual(L.pickFilter(tasks, "xyz"), []);
  const many = Array.from({ length: 300 }, (_x, i) => `ds${String(i).padStart(3, "0")}_meg`);
  assert.deepStrictEqual(L.pickFilter(many, "ds12"), Array.from({ length: 10 }, (_x, i) => 120 + i), "hundreds of datasets");
  assert.deepStrictEqual(L.pickFilter(["Attempt 1", "Attempt 2", "Attempt 12"], "2"), [1, 2], "a word that is the number first");
});

check("a pick steps to the next or previous choice there is, and its keys move the highlight", () => {
  const avail = [true, false, true, true, false];
  assert.strictEqual(L.pickStep(avail, 0, 1), 2, "past a choice this recording lacks");
  assert.strictEqual(L.pickStep(avail, 2, -1), 0);
  assert.strictEqual(L.pickStep(avail, 3, 1), -1, "the end does not wrap");
  assert.strictEqual(L.pickStep(avail, 0, -1), -1);
  assert.strictEqual(L.pickStep(avail, -1, 1), 0, "none chosen: the first");
  assert.strictEqual(L.pickKey("ArrowDown", 0, 60), 1);
  assert.strictEqual(L.pickKey("ArrowUp", 0, 60), 0);
  assert.strictEqual(L.pickKey("ArrowDown", 59, 60), 59);
  assert.strictEqual(L.pickKey("PageDown", 55, 60), 59);
  assert.strictEqual(L.pickKey("PageUp", 10, 60), 2);
  assert.strictEqual(L.pickKey("Home", 30, 60), 0);
  assert.strictEqual(L.pickKey("End", 3, 60), 59);
  assert.strictEqual(L.pickKey("ArrowDown", -1, 60), 0, "no highlight yet: the first");
  assert.strictEqual(L.pickKey("a", 3, 60), null, "a letter is the search's");
  assert.strictEqual(L.pickKey("ArrowDown", 0, 0), null, "nothing matches: nothing to move");
  assert.ok(L.SEARCH_FROM > 1 && L.SEARCH_FROM <= L.MAX_BUTTONS);
});

check("a 3-D map's Color and its surface shown or hidden set its traces as Python's rule sets them", () => {
  const roles = PY.color.roles;
  for (const [color, shown, want] of PY.color.visible) {
    const got = L.surfaceVisible(color, shown);
    for (const role of Object.keys(roles)) assert.strictEqual(got[role], want[String(roles[role])], `${color} ${shown} ${role}`);
  }
  assert.deepStrictEqual(L.surfaceVisible(0, false), L.surfaceVisible(2, false), "hidden: the sensors alone, whatever the Color");
  assert.ok(L.surfaceVisible(1, false).sensors_colored && !L.surfaceVisible(1, false).rims);
});

check("a field over a surface is spread as Python spreads it and fades to the surface's color beyond the sensors", () => {
  const f = PY.field, got = M.field(f.weights, f.values);
  assert.strictEqual(got.length, f.spread.length);
  got.forEach((v, i) => assert.ok(close(v, f.spread[i], 1e-5), String(i)));
  const scale = [[0, "#000000"], [1, "#ffffff"]], reach = M.dec(f.weights.reach);
  const colors = M.fieldColors(Float64Array.from([0, 1, 0.5]), Float32Array.from([1, 0, 0.5]), scale, 0, 1, "#ff0000", false);
  assert.deepStrictEqual(colors, ["rgb(0,0,0)", "rgb(255,0,0)", "rgb(192,64,64)"], "full, the surface's own, half way");
  assert.deepStrictEqual(M.fieldColors(Float64Array.from([0]), Float32Array.from([1]), scale, 0, 1, "#ff0000", true), ["rgb(255,255,255)"],
    "reversed");
  // a see-through surface (a MEG helmet's glass, V2): the field opaque where it shows, fading to the glass's own alpha
  assert.deepStrictEqual(M.fieldColors(Float64Array.from([0, 1, 0.5]), Float32Array.from([1, 0, 0.5]), scale, 0, 1, "rgba(255,0,0,0.24)", false),
    ["rgba(0,0,0,1)", "rgba(255,0,0,0.24)", "rgba(192,64,64,0.62)"], "full and opaque, the glass, half way");
  reach.forEach((v, i) => assert.ok(close(v, f.reach[i], 1e-6)));
});

check("numbers are written in plain digits as Python writes them", () => {
  for (const [v, want] of PY.num) assert.strictEqual(M.num(v), want, String(v));
});

check("points of a 3-D scene land on the screen where plotly's camera shows them, and labels never overlap", () => {
  const mid = [0.01, -0.02, 0.03], unit = 0.2, cam = { eye: { x: 0, y: -2, z: 0 }, center: { x: 0, y: 0, z: 0 }, up: { x: 0, y: 0, z: 1 } };
  const p = L.project([mid[0], mid[1], mid[2], mid[0] + 0.1, mid[1], mid[2], mid[0], mid[1], mid[2] + 0.1, mid[0], mid[1] - 0.8, mid[2]], mid, unit, cam, Math.PI / 4, 1);
  assert.ok(close(p[0].x, 0, 1e-12) && close(p[0].y, 0, 1e-12) && close(p[0].depth, 2, 1e-12), "the middle in the middle");
  assert.ok(p[1].x > 0 && close(p[1].y, 0, 1e-12), "x to the right, seen from the front");
  assert.ok(p[2].y > 0 && close(p[2].x, 0, 1e-12), "z up");
  assert.ok(close(p[1].x, 0.5 / Math.tan(Math.PI / 8) / 2, 1e-12), "perspective: half a unit at two units' depth");
  assert.ok(!p[3].front, "behind the camera");
  assert.deepStrictEqual(L.placeLabels([[0, 0, 10, 5], [5, 2, 15, 7], [20, 0, 30, 5], [95, 0, 105, 5], null], [0, 0, 100, 100]), [0, 2],
    "nearest first; one over another, or out of the figure, left out");
});

check("a name is never covered by a QC mark: it goes beside the mark, else it is left out", () => {
  // a name just under its point when nothing is near
  assert.deepStrictEqual(L.nameChoices(50, 50, 20, 10, 8)[0], [40, 54, 60, 64]);
  const choices = [L.nameChoices(50, 50, 20, 10, 8), L.nameChoices(80, 50, 20, 10, 8)];
  // no mark: both just under their points
  assert.deepStrictEqual(L.placeAround(choices, [0, 0, 200, 200], []).map(([i, b]) => [i, b[1]]), [[0, 54], [1, 54]]);
  // a mark (reach 8) at the first point covers the place under it: the name goes under the mark, clear of it
  const mark = [42, 42, 58, 58];
  const got = L.placeAround(choices, [0, 0, 200, 200], [mark]);
  assert.deepStrictEqual(got.map(([i]) => i), [0, 1]);
  const meets = (b, t) => b[0] < t[2] && b[2] > t[0] && b[1] < t[3] && b[3] > t[1];
  got.forEach(([, b]) => assert.ok(!meets(b, mark), "no name box meets the mark's"));
  assert.deepStrictEqual(got[0][1], [40, 59, 60, 69], "under the mark");
  // marks all around (the place under, right, left and above taken) and the figure's edge: left out
  const ring = [[40, 54, 60, 70], [55, 40, 90, 60], [10, 40, 45, 60], [40, 30, 60, 46]];
  assert.deepStrictEqual(L.placeAround([L.nameChoices(50, 50, 20, 10, 8)], [0, 0, 200, 200], ring), []);
  // the old single-box form keeps its rule: nearest first; one over another, or out of the figure, left out
  assert.deepStrictEqual(L.placeLabels([[0, 0, 10, 5], [5, 2, 15, 7], null], [0, 0, 100, 100]), [0]);
});

check("a threshold's label stays inside its plot at every width and value", () => {
  // room on the side it prefers: there
  assert.deepStrictEqual(L.labelSide(300, 120, 10, 610, "right", 4), ["right", -4]);
  assert.deepStrictEqual(L.labelSide(300, 120, 10, 610, "left", 4), ["left", 4]);
  // "flat below" (prefers the left of its line) near the plot's start: the other side (the defect: cut at the edge)
  assert.deepStrictEqual(L.labelSide(40, 120, 10, 610, "right", 4), ["left", 4]);
  // "drifting above" (prefers the right of its line) near the plot's end: the left
  assert.deepStrictEqual(L.labelSide(590, 120, 10, 610, "left", 4), ["right", -4]);
  // wider than either side: centered on the line and moved inside the plot
  const [anchor, shift] = L.labelSide(30, 150, 10, 170, "right", 4);
  assert.strictEqual(anchor, "center");
  const left = 30 + shift - 75;
  assert.ok(left >= 10 && left + 150 <= 170, "inside");
  // two labels that would meet: rows of their own; apart: one row
  assert.deepStrictEqual(L.labelRows([[100, 220], [150, 260], [300, 380]]), [0, 1, 0]);
});

check("level tick labels: a longer step as plotly would choose it, and how many ticks it leaves", () => {
  assert.deepStrictEqual([1, 2, 2.5, 5, 10, 20000, 50000, 5e8].map(L.nextStep), [2, 5, 5, 10, 20, 50000, 100000, 1e9]);
  assert.strictEqual(L.tickCount(0, 170000, 0, 50000), 4, "0, 50,000, 100,000, 150,000");
  assert.strictEqual(L.tickCount(0, 170000, 0, 100000), 2);
  assert.strictEqual(L.tickCount(-12, 160000, 0, 200000), 1, "a step too long leaves one tick: the axis keeps two");
  assert.strictEqual(L.tickCount(170000, 0, 0, 50000), 4, "a reversed range counts the same");
  assert.strictEqual(L.tickCount(0.1, 0.3, 0, 0.1), 3, "rounding never drops a tick at the edge");
});

check("a hover label is moved back inside its card", () => {
  assert.deepStrictEqual(L.inside([10, 10, 50, 30], [0, 0, 200, 100], 4), [0, 0]);
  assert.deepStrictEqual(L.inside([170, 10, 230, 30], [0, 0, 200, 100], 4), [-34, 0], "past the right edge");
  assert.deepStrictEqual(L.inside([-20, 90, 40, 120], [0, 0, 200, 100], 4), [24, -24], "past the left and bottom");
  assert.deepStrictEqual(L.inside([0, 10, 300, 30], [0, 0, 200, 100], 4), [-50, 0], "wider than the card: centered");
});

check("a distribution by task draws each form, its density the reports' curve, normalized as the summaries do", () => {
  const s = PY.dist.spec, rest = PY.dist.rest;
  const [x, y] = K.kde(rest);
  assert.strictEqual(x.length, 220);
  x.forEach((v, i) => assert.ok(close(v, PY.dist.kde_x[i], 1e-12) && close(y[i], PY.dist.kde_y[i], 1e-9), String(i)));
  assert.strictEqual(K.kde([1, 1, 1]), null, "one distinct value: no density");
  const [ex, ey] = K.ecdf([3, 1, NaN, 2]);
  assert.deepStrictEqual([ex, ey], [[1, 2, 3], [1 / 3, 2 / 3, 1]]);
  const groups = K.distGroups(s.sets[0], s.pooled);
  assert.deepStrictEqual(groups.map((g) => g.label), ["rest", "smt", "All tasks"], "All tasks with two tasks");
  assert.strictEqual(groups[2].values.length, 15 + 10);
  K.normalizeGroup(groups[0]).values.forEach((v, i) => assert.ok(close(v, PY.dist.rest_robust[i], 1e-12), String(i)));
  for (const form of ["box", "violin", "histogram", "density", "cumulative"]) {
    const f = K.dist(s, { form });
    const named = f.data.filter((t) => !String(t.name).endsWith(": recordings"));
    assert.strictEqual(named.length, 3, form);
    assert.strictEqual(named[1].name, `smt (n=${PY.dist.smt_n})`, form);
    const dots = f.data.filter((t) => String(t.name).endsWith(": recordings"));
    assert.strictEqual(dots.length, form === "box" || form === "violin" ? 2 : 0, form + ": dots on the groups only");
    dots.forEach((t, i) => assert.ok(t.marker.color === f.data.find((g) => g.legendgroup === t.legendgroup && g !== t).line.color
      && t.marker.colorscale === undefined, form + ": a group's dots in its own color, no other color the legend does not name"));
  }
  assert.ok(K.dist(s, { form: "box", norm: true }).layout.yaxis.title.text.includes("normalized"));
  assert.strictEqual(K.dist(s, { form: "box", dots: "off" }).data.length, 3);
  assert.strictEqual(K.dist(s, { form: "box" }).layout.showlegend, s.layout.showlegend, "a few groups keep their legend");
  // a dataset's 12 tasks and All tasks: no legend of 13 rows; the axis names each group with its count
  const many = JSON.parse(JSON.stringify(s));
  many.sets[0].groups = Array.from({ length: 12 }, (_x, k) => Object.assign({}, s.sets[0].groups[0], { label: "task" + k }));
  for (const form of ["box", "violin", "histogram", "density", "cumulative"]) {
    const f = K.dist(many, { form });
    assert.strictEqual(f.layout.showlegend, false, form);
    if (form === "box" || form === "violin") {
      assert.strictEqual(f.layout.xaxis.ticktext.length, 13, form);
      assert.ok(f.layout.xaxis.ticktext[12].startsWith("All tasks (n="), form);
    }
  }
  // the multi-dataset report's many groups (``across``): each box or violin in a row, the first at the top, named on
  // the left with its count, the dots beside it along the values' axis; the pooled group named as the spec says
  const rows = Object.assign(JSON.parse(JSON.stringify(many)), { across: true, pooled_label: "All datasets" });
  for (const form of ["box", "violin"]) {
    const f = K.dist(rows, { form });
    assert.strictEqual(f.layout.yaxis.ticktext.length, 13, form);
    assert.ok(f.layout.yaxis.ticktext[12].startsWith("All datasets (n="), form);
    assert.ok(f.layout.yaxis.range[0] > f.layout.yaxis.range[1], "the first group at the top");
    const lying = f.data.filter((t) => t.type === form);
    assert.ok(lying.every((t) => t.orientation === "h" && t.y0 !== undefined && t.x0 === undefined), form);
    const dots = f.data.filter((t) => t.type === "scatter");
    dots.forEach((t, i) => assert.ok(t.y.every((at) => Math.abs(at - i) < 0.2) && t.hovertemplate.includes("%{x"),
      form + ": a group's dots along its row, their values on the values' axis"));
  }
  assert.strictEqual(K.dist(rows, { form: "histogram" }).layout.xaxis.title.text, rows.sets[0].axis, "the other forms unchanged");
});

check("an axis title has room beside its tick labels and is placed there when it meets them", () => {
  // a vertical title [left, top, right, bottom] left of labels whose left is at 100, in a figure from 40
  assert.strictEqual(L.titleRoomLack([60, 80, 90, 260], 100, [40, 0, 500, 400], true, 4), 0, "30 px in 60");
  assert.strictEqual(L.titleRoomLack([30, 80, 90, 260], 100, [40, 0, 500, 400], true, 4), 6, "60 px wide in 60: 6 short");
  assert.strictEqual(L.titleShift([60, 80, 90, 260], 100, [40, 0, 500, 400], true, 4), 0, "clear: left where plotly put it");
  assert.strictEqual(L.titleShift([70, 80, 105, 260], 100, [40, 0, 500, 400], true, 4), -9, "over the labels: moved beside them");
  assert.strictEqual(L.titleShift([35, 80, 70, 260], 100, [40, 0, 500, 400], true, 4), 26, "past the figure's edge: moved in, beside the labels");
  // a horizontal title under labels whose bottom is at 300, in a figure down to 400
  assert.strictEqual(L.titleRoomLack([90, 320, 240, 340], 300, [0, 0, 500, 400], false, 4), 0);
  assert.strictEqual(L.titleShift([90, 296, 240, 316], 300, [0, 0, 500, 400], false, 4), 8, "under the labels");
  assert.strictEqual(L.titleShift([90, 330, 240, 350], 300, [0, 0, 500, 400], false, 4), 0);
});

check("a channel x epoch map holds an equal variant once and draws it as the one it equals", () => {
  const s = JSON.parse(JSON.stringify(PY.cem.spec));
  const first = s.variants[0];
  s.variants = [first, { label: "Mean", z_of: 0, zmin: first.zmin, zmax: first.zmax, title: first.title }];
  const f = K.cem(s, {});
  const again = K.cem(s, { variant: 1 });
  const z = (fig) => fig.data.find((t) => t.type === "heatmap").z;
  assert.deepStrictEqual(z(again), z(f));
});

check("the rows of a page are filled: a card alone or a short row takes the columns left", () => {
  const placed = [{ span: 6 }, { span: 6 }, { span: 4 }, { span: 12 }, { span: 5 }, { span: 4 }];
  L.fillRows(placed);
  assert.deepStrictEqual(placed.map((p) => p.span), [6, 6, 12, 12, 6, 6]);
  const three = [{ span: 4 }, { span: 4 }, { span: 3 }];
  assert.deepStrictEqual(L.fillRows(three).map((p) => p.span), [4, 4, 4]);
});

check("the figures asked to resize before their step runs are resized in one step, each once", () => {
  const steps = [], runs = [];
  let during = null;
  const ask = L.gather((fn) => { steps.push(fn); return "step " + steps.length; }, (xs) => { runs.push(xs); if (during) ask(during); during = null; });
  // a window resize: the page laid out, then the boxes seen changing, the same figure asked again and again
  assert.deepStrictEqual(["a", "b", "a", "c", "b"].map(ask), Array(5).fill("step 1"));
  assert.strictEqual(steps.length, 1, "one step queued for five asks");
  during = "a";
  steps[0]();
  assert.deepStrictEqual(runs, [["a", "b", "c"]], "each figure once, together");
  assert.strictEqual(steps.length, 2, "a figure asked while the step runs goes to a new step");
  assert.strictEqual(ask("d"), "step 2");
  steps[1]();
  assert.deepStrictEqual(runs[1], ["a", "d"]);
  assert.strictEqual(ask("e"), "step 3", "after the steps ran: a new one");
});

check("an EEG head's camera holds it whole turned to any side", () => {
  const c = PY.camera, f = c.frame, outline = M.dec(c.outline);
  for (const [eye, aspect, d] of c.distances) assert.ok(close(L.fitDistance(outline, eye, f.fov, f.fill, aspect, f.turn_step), d, 1e-9), `${eye} ${aspect}`);
  assert.ok(close(Math.hypot(...c.eye), L.fitDistance(outline, c.eye, f.fov, f.fill, 1, f.turn_step), 1e-5), "the figure's own camera: a square figure's");
  // a wider figure lets the camera nearer, never farther; a narrow one keeps it back
  const at = (a) => L.fitDistance(outline, c.eye, f.fov, f.fill, a, f.turn_step);
  assert.ok(at(0.5) > at(1) && at(1) >= at(2.5) && at(2.5) === at(4), "the height decides once the figure is wide");
});
