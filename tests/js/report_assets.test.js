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

check("a row of buttons folds when wider than its panel or longer than two lines", () => {
  assert.strictEqual(L.shouldFold(30, 30, 200, 400), false);
  assert.strictEqual(L.shouldFold(62, 30, 200, 400), false);
  assert.strictEqual(L.shouldFold(70, 30, 200, 400), true);
  assert.strictEqual(L.shouldFold(30, 30, 401, 400), true);
  assert.deepStrictEqual(L.outside([[0, 0, 10, 10], [5, 5, 100.4, 20], [5, 5, 101, 20], [-1, 0, 5, 5]], [0, 0, 100, 100]), [2, 3]);
});
