/* MEEGqc report: the figures the page builds from compact data (no DOM), so a value is stored once and every
   derived view (the sorted channel order, the profiles, the envelope of a long trace, the colored boxes) is computed
   here: "cem" (the channel x epoch map), "longtrace" (a reference or a z score over the recording) and "boxes"
   (sensor boxes by brain area) and "dist" (values by task in five forms, raw or normalized: the dataset report).
   Each returns {data, layout, controls, qc} with tokens the caller resolves.
   Tested in Node (tests/js). */
(function (root) {
  "use strict";
  const M = root.MEEGQC = root.MEEGQC || {};
  const K = M.kinds = {};
  const dec = (a) => M.dec(a);

  // ------------------------------------------------------------------ color scales sampled here (the boxes)
  function parseColor(c) {
    const s = String(c).trim();
    if (s[0] === "#") { const h = s.slice(1); return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)]; }
    const m = s.match(/rgba?\(([^)]+)\)/);
    return m ? m[1].split(",").slice(0, 3).map(Number) : [128, 128, 128];
  }
  /** The color of a scale ([[position, color], ...]) at t (0 to 1). */
  M.scaleColor = function scaleColor(scale, t) {
    if (!Number.isFinite(t)) return "rgb(200,200,200)";
    t = Math.max(0, Math.min(1, t));
    for (let k = 1; k < scale.length; k++) {
      if (t <= scale[k][0] || k === scale.length - 1) {
        const [p0, c0] = scale[k - 1], [p1, c1] = scale[k];
        const f = p1 > p0 ? (t - p0) / (p1 - p0) : 0;
        const a = parseColor(c0), b = parseColor(c1);
        return `rgb(${a.map((v, i) => Math.round(v + f * (b[i] - v))).join(",")})`;
      }
    }
    return String(scale[scale.length - 1][1]);
  };

  // ------------------------------------------------------------------ the channel x epoch map
  /** Rows sorted by the first variant's median over the epochs, highest first (ties by the natural order). */
  K.cemOrder = function cemOrder(z, nch, nep) {
    const key = [];
    for (let i = 0; i < nch; i++) { const row = M.finiteSorted(z.subarray(i * nep, (i + 1) * nep)); key.push(row.length ? M.quantileSorted(row, 0.5) : -Infinity); }
    return Array.from({ length: nch }, (_, i) => i).sort((a, b) => (key[b] - key[a]) || (a - b));
  };
  /** The profiles of a matrix (rows of epochs): along the top over the channels of each epoch, along the right over
      the epochs of each channel: the 5th, 25th, 50th, 75th and 95th percentiles and the mean. */
  K.profiles = function profiles(rows, nep) {
    const qs = [5, 25, 50, 75, 95];
    const top = { mean: [] }, right = { mean: [] };
    for (const q of qs) { top["q" + q] = []; right["q" + q] = []; }
    for (let e = 0; e < nep; e++) {
      const col = rows.map((r) => r[e]); const s = M.finiteSorted(col);
      for (const q of qs) top["q" + q].push(M.quantileSorted(s, q / 100));
      top.mean.push(M.nanmean(col));
    }
    for (const r of rows) {
      const s = M.finiteSorted(r);
      for (const q of qs) right["q" + q].push(M.quantileSorted(s, q / 100));
      right.mean.push(M.nanmean(r));
    }
    return { top, right };
  };

  K.cem = function cem(s, st) {
    const names = s.names, nch = names.length, ep = Array.from(dec(s.epochs)), nep = ep.length;
    // a variant equal to an earlier one ("z_of": its index) is held once
    const variants = [];
    for (const v of s.variants) variants.push({ label: v.label, z: v.z_of !== undefined ? variants[v.z_of].z : dec(v.z), zmin: v.zmin, zmax: v.zmax, title: v.title });
    st.variant = st.variant || 0; st.order = st.order || "sorted";
    const sorted = K.cemOrder(variants[0].z, nch, nep);
    const natural = Array.from({ length: nch }, (_, i) => i);
    const order = st.order === "sorted" ? sorted : natural;
    let v = variants[st.variant];
    if (st.norm) {
      // normalized: the whole map's values less their median, over their interquartile range (computed here)
      const z = Float64Array.from(M.robustNormalize(Array.from(v.z)), (x) => (Number.isFinite(x) ? x : NaN));
      const [lo, hi] = M.valueRange(z);
      v = { label: v.label, z, zmin: lo, zmax: hi, title: "normalized" };
    }
    const rows = order.map((i) => Array.from(v.z.subarray(i * nep, (i + 1) * nep)));
    const pr = K.profiles(rows, nep);
    const labels = order.map((i) => names[i]);
    const idx = Array.from({ length: nch }, (_, i) => i);
    const unit = s.unit || "";
    const band = (x, y, fill, name, group, show, axes, mode) => Object.assign({ type: "scatter", x, y, mode: "lines",
      line: { width: 0, color: "rgba(0,0,0,0)" }, name, showlegend: show, hoverinfo: "skip", xaxis: axes[0], yaxis: axes[1] },
      group ? { legendgroup: group } : {}, fill ? { fill: mode, fillcolor: fill } : {});
    const line = (x, y, color, name, hover, visible, axes, width) => ({ type: "scatter", x, y, mode: "lines", line: { color, width },
      name, hovertemplate: hover, visible, xaxis: axes[0], yaxis: axes[1] });
    const T = ["x", "y"], R = ["x4", "y4"];
    const data = [
      band(ep, pr.top.q95, null, "Middle 90% of channels", "band90", false, T),
      band(ep, pr.top.q5, "@p:band90", "Middle 90% of channels", "band90", true, T, "tonexty"),
      band(ep, pr.top.q75, null, "Middle 50% of channels", "band50", false, T),
      band(ep, pr.top.q25, "@p:band50", "Middle 50% of channels", "band50", true, T, "tonexty"),
      line(ep, pr.top.q50, "@p:line.median", "Median across channels", `Epoch %{x}<br>Median %{y:,.3~r} ${unit}<extra></extra>`, true, T, 2.4),
      line(ep, pr.top.mean, "@p:line.mean", "Mean across channels", `Epoch %{x}<br>Mean %{y:,.3~r} ${unit}<extra></extra>`, false, T, 2.4),
      line(ep, pr.top.q95, "@p:line.q95", "Upper tail (q95) across channels", `Epoch %{x}<br>Upper tail (q95) %{y:,.3~r} ${unit}<extra></extra>`, false, T, 2.4),
      { type: "heatmap", z: rows, x: ep, y: idx, customdata: labels, colorscale: s.colorscale || "@cs:cem", zmin: v.zmin, zmax: v.zmax,
        colorbar: { title: { text: v.title, side: "top" }, x: 1.02, len: 0.7, y: 0, yanchor: "bottom", thickness: 12, outlinewidth: 0 },
        hovertemplate: `%{customdata}<br>Epoch %{x}<br>${s.measure} %{z:,.4~r} ${unit}<extra></extra>`, name: s.heat_name,
        showscale: true, xaxis: "x3", yaxis: "y3" },
      band(pr.right.q95, idx, null, "Middle 90% of epochs", null, false, R),
      band(pr.right.q5, idx, "@p:band90", "Middle 90% of epochs", null, false, R, "tonextx"),
      band(pr.right.q75, idx, null, "Middle 50% of epochs", null, false, R),
      band(pr.right.q25, idx, "@p:band50", "Middle 50% of epochs", null, false, R, "tonextx"),
      Object.assign(line(pr.right.q50, idx, "@p:line.right_median", "Median across epochs", `%{customdata}<br>Median across epochs %{x:,.3~r} ${unit}<extra></extra>`, true, R, 2.1), { customdata: labels, showlegend: false }),
      Object.assign(line(pr.right.mean, idx, "@p:line.mean", "Mean across epochs", `%{customdata}<br>Mean across epochs %{x:,.3~r} ${unit}<extra></extra>`, false, R, 2.1), { customdata: labels, showlegend: false }),
      Object.assign(line(pr.right.q95, idx, "@p:line.q95", "Upper tail (q95) across epochs", `%{customdata}<br>Upper tail (q95) across epochs %{x:,.3~r} ${unit}<extra></extra>`, false, R, 2.1), { customdata: labels, showlegend: false }),
    ];
    const qc = { traces: [], shapes: [], annotations: [] };
    const shapes = [];
    if (s.flags) {
      const pos = new Map(order.map((ch, r) => [ch, r]));
      // each flagged cell under a veil (white for noisy, black for flat) so its value stays readable
      for (const [key, name, veil, edge] of [["noisy", s.flags.noisy_name, "rgba(255,255,255,0.62)", "@p:flag.noisy"],
        ["flat", s.flags.flat_name, "rgba(0,0,0,0.55)", "@p:flag.flat"]]) {
        const cells = s.flags[key] ? dec(s.flags[key]) : null;
        if (!cells || !cells.length) continue;
        const zq = Array.from({ length: nch }, () => new Array(nep).fill(null));
        for (let k = 0; k < cells.length; k += 2) zq[pos.get(cells[k])][cells[k + 1]] = 1;
        data.push({ type: "heatmap", z: zq, x: ep, y: idx, customdata: labels, colorscale: [[0, veil], [1, veil]], showscale: false,
          zmin: 0, zmax: 1, hovertemplate: `%{customdata}<br>Epoch %{x}<br>${name}<extra></extra>`, name, xaxis: "x3", yaxis: "y3",
          meta: "qc", hoverongaps: false, showlegend: false });
        qc.traces.push(data.length - 1);
        data.push({ type: "scatter", x: [null], y: [null], mode: "markers", marker: { symbol: "square", size: 11, color: veil, line: { width: 1.5, color: edge } },
          name: `${name}: ${cells.length / 2} cells`, xaxis: "x3", yaxis: "y3", meta: "qc", showlegend: true, hoverinfo: "skip" });
        qc.traces.push(data.length - 1);
      }
      for (const e of (s.flags.epochs || [])) {
        const k = ep.indexOf(e); if (k < 0) continue;
        for (const [color, width] of [["@u:halo", 4.4], ["@p:flag.epoch", 1.8]]) {
          shapes.push({ type: "rect", xref: "x3", yref: "y3 domain", x0: ep[k] - 0.5, x1: ep[k] + 0.5, y0: 0, y1: 1, line: { color, width }, fillcolor: "rgba(0,0,0,0)", name: "qc" });
          qc.shapes.push(shapes.length - 1);
        }
      }
      if ((s.flags.epochs || []).length) {
        data.push({ type: "scatter", x: [null], y: [null], mode: "markers", marker: { symbol: "square-open", size: 11, color: "@p:flag.epoch", line: { width: 2, color: "@p:flag.epoch" } },
          name: `${s.flags.epoch_name}: ${s.flags.epochs.length}`, xaxis: "x3", yaxis: "y3", meta: "qc", showlegend: true, hoverinfo: "skip" });
        qc.traces.push(data.length - 1);
      }
    }
    const L = JSON.parse(JSON.stringify(s.layout));
    const xr = [Math.min(...ep) - 0.5, Math.max(...ep) + 0.5];
    L.xaxis = Object.assign(L.xaxis || {}, { range: xr });
    L.xaxis3 = Object.assign(L.xaxis3 || {}, { range: xr });
    L.yaxis3 = Object.assign(L.yaxis3 || {}, { range: [nch - 0.5, -0.5], autorange: false,
      title: { text: st.order === "sorted" ? "Channels, sorted by their median (highest first)" : "Channels, natural order" } });
    L.shapes = shapes;
    const controls = [];
    if (variants.length > 1) controls.push({ title: "Heat summary variant", group: "view", active: st.variant,
      buttons: variants.map((vv, i) => ({ label: "Heat: " + vv.label, rebuild: { variant: i } })) });
    controls.push({ title: "Top profile summary", group: "view", active: 0, buttons: ["Median", "Mean", "Upper tail"].map((l, i) => ({
      label: "Top: " + l, method: "restyle", args: [{ visible: [i === 0, i === 1, i === 2] }, [4, 5, 6]] })) });
    controls.push({ title: "Right profile summary", group: "view", active: 0, buttons: ["Median", "Mean", "Upper tail"].map((l, i) => ({
      label: "Right: " + l, method: "restyle", args: [{ visible: [i === 0, i === 1, i === 2] }, [12, 13, 14]] })) });
    if (s.normalize) controls.push({ title: "Values", group: "view", active: st.norm ? 1 : 0, buttons: [
      { label: "Raw", rebuild: { norm: false } }, { label: "Normalized", rebuild: { norm: true } }] });
    controls.push({ title: "Channel order", group: "view", active: st.order === "sorted" ? 0 : 1, buttons: [
      { label: "Channels: sorted (high to low)", rebuild: { order: "sorted" } }, { label: "Channels: natural order", rebuild: { order: "natural" } }] });
    return { data, layout: L, controls, qc, keep: [[4, 5, 6], [12, 13, 14]] };
  };

  // ------------------------------------------------------------------ a long trace
  /** Indexes of the samples to draw for the time range [a, b] at ``px`` pixels (every sample when few). */
  K.traceIndexes = function traceIndexes(s, a, b, px) {
    const y = dec(s.y), n = y.length;
    let lo = 0, hi = n - 1;
    if (Number.isFinite(a) && Number.isFinite(b)) {
      if (s.x) { const xs = dec(s.x); lo = M.bsearch(xs, a); hi = M.bsearch(xs, b); }
      else { lo = Math.floor((a - (s.t0 || 0)) * s.fs); hi = Math.ceil((b - (s.t0 || 0)) * s.fs); }
      lo = Math.max(0, lo - 1); hi = Math.min(n - 1, hi + 1);
    }
    return M.envelope(y, lo, hi, Math.max(100, Math.floor(px)));
  };
  K.tracePoints = function tracePoints(s, idx) {
    const y = dec(s.y), xs = s.x ? dec(s.x) : null, t0 = s.t0 || 0;
    return [idx.map((i) => (xs ? xs[i] : t0 + i / s.fs)), idx.map((i) => (Number.isFinite(y[i]) ? y[i] : null))];
  };
  K.longtrace = function longtrace(s, st, px) {
    const [X, Y] = K.tracePoints(s, K.traceIndexes(s, NaN, NaN, px || 1600));
    const data = [{ type: "scattergl", x: X, y: Y, mode: "lines", name: s.name, line: { width: 1.1, color: s.color }, hovertemplate: s.hover }];
    const qc = { traces: [], shapes: [], annotations: [] };
    for (const ev of (s.events || [])) {
      data.push({ type: "scattergl", x: Array.from(dec(ev.x)), y: Array.from(dec(ev.y)), mode: "markers", name: ev.name,
        marker: { size: ev.size || 6, color: ev.color || "@p:line.events", symbol: ev.symbol || "circle", line: { width: 1, color: "@u:halo" } },
        hovertemplate: s.hover, meta: ev.qc ? "qc" : undefined });
      if (ev.qc) qc.traces.push(data.length - 1);
    }
    const L = JSON.parse(JSON.stringify(s.layout));
    L.shapes = L.shapes || []; L.annotations = L.annotations || [];
    for (const th of (s.thresholds || [])) {
      for (const [color, width] of [["@u:halo", 4], ["@p:flag.threshold", 1.5]]) {
        L.shapes.push({ type: "line", xref: "paper", x0: 0, x1: 1, yref: "y", y0: th.y, y1: th.y, line: { color, width, dash: width > 2 ? "solid" : "dash" }, name: "qc" });
        qc.shapes.push(L.shapes.length - 1);
      }
      L.annotations.push({ xref: "paper", x: 1, xanchor: "right", yref: "y", y: th.y, yanchor: "bottom", text: th.label, showarrow: false,
        font: { size: 11, color: "@p:flag.threshold" }, bgcolor: "@u:surface/0.85", name: "qc" });
      qc.annotations.push(L.annotations.length - 1);
    }
    return { data, layout: L, controls: [], qc };
  };

  // ------------------------------------------------------------------ boxes by brain area
  K.boxes = function boxes(s, st, ctx) {
    const scaleName = st.colormap || (ctx.pal.scales || {}).topo || "Red-Blue";
    const named = ctx.colors.colormaps[scaleName] || ctx.colors.colormaps["Red-Blue"];
    // the Reverse choice: the same colors the other way
    const scale = st.reverse ? named.map(([p, c]) => [1 - p, c]).reverse() : named;
    const shapes = [], data = [], regions = {};
    for (const area of s.areas) {
      for (const poly of s.zones[area]) {
        const p = dec(poly); let path = "M";
        for (let k = 0; k < p.length; k += 2) path += `${k ? " L" : ""} ${p[k].toFixed(5)},${p[k + 1].toFixed(5)}`;
        shapes.push({ type: "path", path: path + " Z", fillcolor: `@p:area.${area}/0.14`, line: { color: `@p:area.${area}/0.75`, width: 1.2 }, layer: "below" });
        (regions[area] = regions[area] || []).push(shapes.length - 1);
      }
    }
    s.layers.forEach((layer, li) => {
      const cells = dec(layer.cells), values = dec(layer.values);
      const [lo, hi] = layer.range;
      for (let k = 0; k < values.length; k++) {
        const t = hi > lo ? (values[k] - lo) / (hi - lo) : 0.5;
        shapes.push({ type: "rect", x0: cells[4 * k], y0: cells[4 * k + 1], x1: cells[4 * k + 2], y1: cells[4 * k + 3],
          fillcolor: M.scaleColor(scale, t), line: { width: 0.6, color: "@u:surface" } });
      }
      data.push({ type: "scatter", x: [null], y: [null], mode: "markers", showlegend: false, hoverinfo: "skip",
        marker: { colorscale: scale, cmin: lo, cmax: hi, color: [lo], showscale: true,
          // two bars (both MEG types): each horizontal above the plot in its half, so their titles never meet
          colorbar: Object.assign({ title: { text: (s.layers.length > 1 ? `${layer.label} ` : "") + `${layer.what}${layer.unit ? " (" + layer.unit + ")" : ""}`, side: "top" },
            outlinewidth: 0 }, s.layers.length > 1
            ? { orientation: "h", x: 0.25 + 0.5 * li, xanchor: "center", y: 1.0, yanchor: "bottom", len: 0.42, thickness: 10, ypad: 6 }
            : { x: 1.02, len: 0.62, thickness: 12 }) } });
    });
    const frames = dec(s.frames);
    for (let k = 0; k < s.frame_area.length; k++) {
      const area = s.frame_area[k];
      shapes.push({ type: "rect", x0: frames[4 * k], y0: frames[4 * k + 1], x1: frames[4 * k + 2], y1: frames[4 * k + 3],
        fillcolor: "rgba(0,0,0,0)", line: { color: `@p:area.${area || "Extra"}`, width: 1.6 } });
      (regions[area] = regions[area] || []).push(shapes.length - 1);
    }
    data.push({ type: "scatter", x: s.hover.x, y: s.hover.y, mode: "markers", marker: { size: 12, color: "rgba(0,0,0,0)" },
      text: s.hover.text, hoverinfo: "text", showlegend: false, name: "sensors" });
    for (const area of s.areas) data.push({ type: "scatter", x: [null], y: [null], mode: "markers", name: area, legendgroup: "area-" + area,
      marker: { symbol: "square", size: 11, color: `@p:area.${area}` }, showlegend: true, meta: "area" });
    const qc = { traces: [], shapes: [], annotations: [] };
    for (const mark of (s.marks || [])) {
      const c = dec(mark.cells);
      for (let k = 0; k < mark.names.length; k++) {
        // inside its own cell (a cell of a MAG and GRAD box too), so no mark ever overlaps another or a neighbor box
        const x0 = c[4 * k], y0 = c[4 * k + 1], x1 = c[4 * k + 2], y1 = c[4 * k + 3], pad = -Math.min(x1 - x0, y1 - y0) * 0.12;
        for (const [color, width] of [["@u:halo", 4.4], [mark.color, 2]]) {
          shapes.push({ type: mark.shape, x0: x0 - pad, y0: y0 - pad, x1: x1 + pad, y1: y1 + pad, line: { color, width }, fillcolor: "rgba(0,0,0,0)", name: "qc" });
          qc.shapes.push(shapes.length - 1);
        }
      }
      data.push({ type: "scatter", x: [null], y: [null], mode: "markers", name: `${mark.label} (${mark.names.length})`, meta: "qc",
        marker: { symbol: mark.shape === "circle" ? "circle-open" : "square-open", size: 12, color: mark.color, line: { width: 2.4, color: mark.color } }, showlegend: true });
      qc.traces.push(data.length - 1);
    }
    const L = JSON.parse(JSON.stringify(s.layout));
    L.shapes = shapes;
    L.margin = Object.assign({}, L.margin, { r: 10 + 74 * s.layers.length });
    // the spec's own controls (its Color map, and Reverse beside it: page.js expand), kept: they were dropped here,
    // so a reader could never choose the boxes' colors
    return { data, layout: L, controls: s.controls || [], qc, regions };
  };

  // ------------------------------------------------------------------ a distribution by task (the dataset report)
  /** numpy-free kernel density as the reports always drew it (meg_qc's _kde_curve): a Gaussian kernel of bandwidth
      1.06 x the spread x n^(-1/5) (the standard deviation, else the interquartile range / 1.34), 220 points from
      the lowest to the highest value; null for fewer than two distinct values. */
  K.kde = function kde(values, n) {
    const v = M.finiteSorted(values); n = n || 220;
    if (v.length < 2 || v[0] === v[v.length - 1]) return null;
    const m = v.reduce((a, b) => a + b, 0) / v.length;
    const sd = Math.sqrt(v.reduce((a, b) => a + (b - m) * (b - m), 0) / v.length);
    const iqr = M.quantileSorted(v, 0.75) - M.quantileSorted(v, 0.25);
    const scale = sd > 0 ? sd : iqr / 1.34;
    if (!(scale > 2.220446049250313e-16)) return null;
    const bw = Math.max(1.06 * scale * Math.pow(v.length, -0.2), 2.220446049250313e-16);
    const x = [], y = [], lo = v[0], hi = v[v.length - 1], k = 1 / (v.length * bw * Math.sqrt(2 * Math.PI));
    for (let i = 0; i < n; i++) {
      const xi = lo + (hi - lo) * i / (n - 1); let s = 0;
      for (const vi of v) { const u = (xi - vi) / bw; s += Math.exp(-0.5 * u * u); }
      x.push(xi); y.push(s * k);
    }
    return [x, y];
  };
  /** The cumulative distribution of the finite values: each value and the share of values at or below it. */
  K.ecdf = function ecdf(values) {
    const v = M.finiteSorted(values);
    return [v, v.map((_, i) => (i + 1) / v.length)];
  };
  /** The groups of a value set, with every group's values and dots together when pooled (``label``: "All tasks", or
      "All datasets" in a multi-dataset report). */
  K.distGroups = function distGroups(set, pooled, label) {
    const groups = set.groups.map((g) => ({ label: g.label, color: g.color, values: Array.from(dec(g.values)),
      dots: g.dots ? { y: Array.from(dec(g.dots.y)), text: g.dots.text } : null }));
    if (pooled && groups.length > 1) {
      const all = { label: label || "All tasks", color: "@u:fg2", values: [], dots: { y: [], text: [] } };
      for (const g of groups) { all.values.push(...g.values); if (g.dots) { all.dots.y.push(...g.dots.y); all.dots.text.push(...g.dots.text); } }
      if (!all.dots.y.length) all.dots = null;
      groups.push(all);
    }
    return groups;
  };
  /** A group normalized as meg_qc.summaries.robust_normalize does it (its own median and interquartile range),
      its dots with the same center and scale. */
  K.normalizeGroup = function normalizeGroup(g) {
    const s = M.finiteSorted(g.values);
    if (!s.length) return g;
    const center = M.quantileSorted(s, 0.5);
    let scale = M.quantileSorted(s, 0.75) - M.quantileSorted(s, 0.25);
    if (!Number.isFinite(scale) || scale <= 2.220446049250313e-16) {
      const m = s.reduce((a, b) => a + b, 0) / s.length;
      const sd = Math.sqrt(s.reduce((a, b) => a + (b - m) * (b - m), 0) / s.length);
      scale = sd > 2.220446049250313e-16 ? sd : 1.0;
    }
    const f = (v) => (Number.isFinite(v) ? (v - center) / scale : NaN);
    return Object.assign({}, g, { values: g.values.map(f), dots: g.dots ? Object.assign({}, g.dots, { y: g.dots.y.map(f) }) : null });
  };
  /** One recording per dot: its place across its group (the same on every draw, from its order), in the group's
      own color (the one its name has in the legend or on the axis; no other color, which nothing would name). */
  function dotTrace(g, i, side, across) {
    const n = g.dots.y.length, at = [], v = g.dots.y.map((x) => (Number.isFinite(x) ? x : null));
    for (let k = 0; k < n; k++) at.push(i + (side ? 0.34 : 0) + (((k * 0.618034) % 1) - 0.5) * 0.22);
    return { type: "scatter", x: across ? v : at, y: across ? at : v, mode: "markers", name: g.label + ": recordings",
      legendgroup: g.label, showlegend: false, text: g.dots.text, hovertemplate: `%{text}<br>%{${across ? "x" : "y"}:,.4~r}<extra></extra>`,
      marker: { size: 7, color: g.color, opacity: 0.85, line: { width: 0.6, color: "@u:surface" } } };
  }
  /** A box or a violin of one group at place ``i``: upright, or lying (``across``) when the groups are many (each then a
      row named on the left, the figure as tall as its rows need: meg_qc.report.figures.groups.distribution). */
  function categoryTrace(form, g, i, vals, name, across) {
    const at = across ? { y0: i, x: vals, orientation: "h" } : { x0: i, y: vals };
    const value = across ? "x" : "y";
    if (form === "box") return Object.assign({ type: "box", name, legendgroup: g.label, boxpoints: false, width: 0.5,
      marker: { color: g.color }, line: { color: g.color, width: 1.6 }, fillcolor: g.color + "/0.18", hovertemplate: `${g.label}: %{${value}:,.4~r}<extra></extra>` }, at);
    return Object.assign({ type: "violin", name, legendgroup: g.label, points: false, spanmode: "soft",
      box: { visible: true, width: 0.12 }, meanline: { visible: true }, line: { color: g.color, width: 1.4 }, fillcolor: g.color + "/0.22", width: 0.75 }, at);
  }
  /** The most groups a distribution names in its legend; with more (a dataset's 12 tasks and All tasks) the axis
      names them with their counts (box, violin) or the hover does (the other forms), and no legend is drawn. */
  K.LEGEND_GROUPS = 6;
  K.dist = function dist(s, st) {
    st.set = st.set || 0; st.form = st.form || s.form || "box"; st.norm = !!st.norm; st.dots = st.dots || "on";
    const set = s.sets[Math.min(st.set, s.sets.length - 1)];
    let groups = K.distGroups(set, s.pooled, s.pooled_label);
    if (st.norm) groups = groups.map(K.normalizeGroup);
    const valueTitle = set.axis + (st.norm ? " (normalized: each group's median and interquartile range)" : "");
    const data = [], L = JSON.parse(JSON.stringify(s.layout));
    const categorical = st.form === "box" || st.form === "violin", many = groups.length > K.LEGEND_GROUPS, names = [];
    // a figure of many groups (meg_qc.report.figures.groups.distribution's ``across``): each box or violin in a row
    const across = categorical && !!s.across;
    if (many) L.showlegend = false;
    groups.forEach((g, i) => {
      const color = g.color, vals = g.values.map((v) => (Number.isFinite(v) ? v : null)), n = vals.filter((v) => v !== null).length;
      const name = `${g.label} (n=${n})`;
      names.push(name);
      if (categorical) data.push(categoryTrace(st.form, g, i, vals, name, across));
      else if (st.form === "histogram") data.push({ type: "histogram", x: vals, name, legendgroup: g.label, opacity: 0.55, marker: { color },
        hovertemplate: `${g.label}: %{x}<br>%{y} values<extra></extra>` });
      else if (st.form === "density") { const d = K.kde(g.values); if (d) data.push({ type: "scatter", mode: "lines", x: d[0], y: d[1], name, legendgroup: g.label,
        line: { color, width: 2.2 }, fill: "tozeroy", fillcolor: color + "/0.10", hovertemplate: `${g.label}: %{x:,.4~r}<br>density %{y:,.3~r}<extra></extra>` }); }
      else { const e = K.ecdf(g.values); data.push({ type: "scatter", mode: "lines", x: e[0], y: e[1], name, legendgroup: g.label, line: { color, width: 2.2, shape: "hv" },
        hovertemplate: `${g.label}: %{x:,.4~r}<br>%{y:.0%} at or below<extra></extra>` }); }
      if (categorical && g.dots && st.dots !== "off") data.push(dotTrace(g, i, st.dots === "beside", across));
    });
    if (categorical) {
      const cats = { title: { text: s.title_x }, tickmode: "array", tickvals: groups.map((_, i) => i), ticktext: many ? names : groups.map((g) => g.label),
        range: [-0.6, groups.length - 0.4 + (st.dots === "beside" ? 0.34 : 0)], automargin: true };
      const values = { title: { text: valueTitle }, automargin: true, zeroline: false };
      // many groups lie in rows, the first at the top
      if (across) { L.yaxis = Object.assign(cats, { range: [cats.range[1], cats.range[0]] }); L.xaxis = values; }
      else { L.xaxis = cats; L.yaxis = values; }
    } else {
      L.xaxis = { title: { text: valueTitle }, automargin: true };
      L.yaxis = { title: { text: st.form === "histogram" ? "Values" : st.form === "density" ? "Density" : "Share at or below" }, automargin: true,
        rangemode: "tozero" };
      if (st.form === "histogram") L.barmode = "overlay";
      if (st.form === "cumulative") L.yaxis.tickformat = ".0%";
    }
    const controls = [];
    if (s.sets.length > 1) controls.push({ title: s.set_title, group: "view", active: st.set, buttons: s.sets.map((x, i) => ({ label: x.label, rebuild: { set: i } })) });
    controls.push({ title: "Form", group: "view", active: ["box", "violin", "histogram", "density", "cumulative"].indexOf(st.form), buttons: [
      ["box", "Box"], ["violin", "Violin"], ["histogram", "Histogram"], ["density", "Density"], ["cumulative", "Cumulative"]].map(([f, l]) => ({ label: l, rebuild: { form: f } })) });
    controls.push({ title: "Values", group: "view", active: st.norm ? 1 : 0, buttons: [{ label: "Raw", rebuild: { norm: false } }, { label: "Normalized", rebuild: { norm: true } }] });
    if (set.groups.some((g) => g.dots)) controls.push({ title: "Recordings", group: "style", active: ["on", "beside", "off"].indexOf(st.dots), buttons: [
      { label: "On the groups", rebuild: { dots: "on" } }, { label: "Beside", rebuild: { dots: "beside" } }, { label: "Hidden", rebuild: { dots: "off" } }] });
    return { data, layout: L, controls, qc: { traces: [], shapes: [], annotations: [] } };
  };

  if (typeof module !== "undefined" && module.exports) module.exports = M;
})(typeof window !== "undefined" ? window : globalThis);
