/* MEEGqc report: the core of the page script (no DOM). Numbers held in plotly's binary form, the statistics the
   page computes (numpy's linear quantiles, the robust normalization of meg_qc.summaries), the colors (the palette
   tokens of meg_qc/report/palette.py resolved for the palette, the reading mode and the theme), and the shared
   resources a figure refers to ({"$ref": name}) and the values it gives each vertex of a sphere ({"$each"}). Tested
   in Node (tests/js). */
(function (root) {
  "use strict";
  const M = root.MEEGQC = root.MEEGQC || {};

  // ------------------------------------------------------------------ binary arrays
  const TYPES = { f8: Float64Array, f4: Float32Array, i4: Int32Array, i2: Int16Array, i1: Int8Array, u1: Uint8Array,
    u2: Uint16Array, u4: Uint32Array };

  function base64Bytes(text) {
    if (typeof atob === "function") {
      const bin = atob(text); const out = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
      return out;
    }
    return new Uint8Array(Buffer.from(text, "base64"));   // Node, for the tests
  }

  /** A binary array ({dtype, bdata[, shape]}) as a typed array (decoded once and kept); anything else as it is. */
  M.dec = function dec(a) {
    if (!a || typeof a !== "object" || !("bdata" in a)) return a;
    if (a._v) return a._v;
    const bytes = base64Bytes(a.bdata);
    const T = TYPES[a.dtype];
    Object.defineProperty(a, "_v", { value: new T(bytes.buffer, bytes.byteOffset, bytes.byteLength / T.BYTES_PER_ELEMENT), enumerable: false });
    return a._v;
  };
  /** A binary array of numbers as a plain array (null for NaN, as plotly draws a gap). */
  M.plain = function plain(a) { return Array.from(M.dec(a), (v) => (Number.isFinite(v) ? v : null)); };

  // ------------------------------------------------------------------ statistics
  M.finiteSorted = function finiteSorted(arr) {
    const out = []; for (const v of arr) if (Number.isFinite(v)) out.push(v);
    return out.sort((x, y) => x - y);
  };
  /** numpy.quantile's linear method over sorted values (NaN when empty). */
  M.quantileSorted = function quantileSorted(s, q) {
    if (!s.length) return NaN;
    const h = (s.length - 1) * q, lo = Math.floor(h), hi = Math.ceil(h);
    return s[lo] + (h - lo) * (s[hi] - s[lo]);
  };
  M.nanmean = function nanmean(a) { let s = 0, n = 0; for (const v of a) if (Number.isFinite(v)) { s += v; n++; } return n ? s / n : NaN; };
  /** meg_qc.summaries.robust_normalize: (value - median) / IQR; the standard deviation, then 1, when the IQR is 0. */
  M.robustNormalize = function robustNormalize(arr) {
    const s = M.finiteSorted(arr);
    const out = new Array(arr.length).fill(NaN);
    if (!s.length) return out;
    const center = M.quantileSorted(s, 0.5);
    let scale = M.quantileSorted(s, 0.75) - M.quantileSorted(s, 0.25);
    const eps = 2.220446049250313e-16;
    if (!Number.isFinite(scale) || scale <= eps) {
      const m = s.reduce((x, y) => x + y, 0) / s.length;
      const sd = Math.sqrt(s.reduce((x, y) => x + (y - m) * (y - m), 0) / s.length);
      scale = sd > eps ? sd : 1.0;
    }
    for (let i = 0; i < arr.length; i++) if (Number.isFinite(arr[i])) out[i] = (arr[i] - center) / scale;
    return out;
  };
  /** The 2nd and 98th percentiles (the lowest and highest when they meet): a color scale's range. */
  M.valueRange = function valueRange(values) {
    const s = M.finiteSorted(values);
    if (!s.length) return [0, 1];
    let lo = M.quantileSorted(s, 0.02), hi = M.quantileSorted(s, 0.98);
    if (!(hi > lo)) { lo = s[0]; hi = s[s.length - 1]; }
    if (!(hi > lo)) hi = lo + (Math.abs(lo) || 1) * 1e-3;
    return [lo, hi];
  };
  /** The lowest and highest sample of each of ``bins`` spans of y[i0..i1], in time order: a line drawn at the
      screen's resolution that keeps every peak and dip (every sample when the span is short). */
  M.envelope = function envelope(y, i0, i1, bins) {
    const n = y.length; i0 = Math.max(0, i0); i1 = Math.min(n - 1, i1);
    const span = i1 - i0 + 1, out = [];
    if (span <= 0) return out;
    if (span <= bins * 2) { for (let i = i0; i <= i1; i++) out.push(i); return out; }
    const per = span / bins;
    for (let b = 0; b < bins; b++) {
      const a = i0 + Math.floor(b * per), z = Math.min(i1 + 1, i0 + Math.floor((b + 1) * per));
      let mn = Infinity, mx = -Infinity, imn = -1, imx = -1;
      for (let i = a; i < z; i++) { const v = y[i]; if (v < mn) { mn = v; imn = i; } if (v > mx) { mx = v; imx = i; } }
      if (imn < 0) continue;
      if (imn === imx) out.push(imn); else if (imn < imx) out.push(imn, imx); else out.push(imx, imn);
    }
    return out;
  };
  M.bsearch = function bsearch(a, v) { let lo = 0, hi = a.length - 1; while (lo < hi) { const m = (lo + hi) >> 1; if (a[m] < v) lo = m + 1; else hi = m; } return lo; };

  // ------------------------------------------------------------------ colors
  /** The color context: the page's colors (report-colors), the palette, the reading mode and the theme. */
  M.colorContext = function colorContext(colors, paletteName, read, mode) {
    const pal = colors.palettes[paletteName] || colors.palettes[colors.default];
    return { colors, pal, named: pal[mode], ui: colors.ui[read][mode], mode, read };
  };
  function rgba(hex, a) {
    const h = String(hex).replace("#", "");
    return `rgba(${parseInt(h.slice(0, 2), 16)},${parseInt(h.slice(2, 4), 16)},${parseInt(h.slice(4, 6), 16)},${a})`;
  }
  M.rgba = rgba;
  /** A color scale by name ("topo", "cem": the palette's choice) or by its label ("Turbo"). */
  M.scale = function scale(ctx, name) {
    const maps = ctx.colors.colormaps;
    const label = (ctx.pal.scales || {})[name] || name;
    return maps[label] || maps["Red-Blue"];
  };
  /** A token ("@p:metric.STD", "@u:fg/0.4", "@cs:topo") as the color or color scale it names; anything else as it is. */
  M.token = function token(ctx, s) {
    if (typeof s !== "string" || s.charCodeAt(0) !== 64) return s;
    if (s.startsWith("@cs:")) return M.scale(ctx, s.slice(4));
    const body = s.slice(3), slash = body.lastIndexOf("/");
    const name = slash > 0 && /^[0-9.]+$/.test(body.slice(slash + 1)) ? body.slice(0, slash) : body;
    const alpha = name === body ? null : +body.slice(slash + 1);
    let hex = null;
    // a palette's own color that is not a named one (the bands of the middle 90 % and 50 %: rgba, kept as they are)
    if (s.startsWith("@p:") && !ctx.named[name] && typeof ctx.pal[body] === "string") return ctx.pal[body];
    if (s.startsWith("@p:")) hex = ctx.named[name] || ctx.named["area." + name.slice(5)] || ctx.named["area.Extra"] || "#888888";
    else if (s.startsWith("@u:")) hex = ctx.ui[name] || "#888888";
    else return s;
    return alpha === null ? hex : rgba(hex, alpha);
  };

  // ------------------------------------------------------------------ numbers in words, a measure over a surface
  /** A number as meg_qc.report.figures.common.num writes it: ``digits`` significant digits in plain notation with
      thousands separators (1,440; 0.0123), scientific only beyond (below 0.001, from a million); "n/a" for none. */
  M.num = function num(v, digits = 3) {
    if (v === null || v === undefined || !Number.isFinite(+v)) return "n/a";
    v = +v; if (v === 0) return "0";
    const a = Math.abs(v);
    if (a >= 1e-3 && a < 1e6) {
      const decimals = Math.max(0, digits - 1 - Math.floor(Math.log10(a)));
      let t = v.toLocaleString("en-US", { minimumFractionDigits: decimals, maximumFractionDigits: decimals, useGrouping: true });
      if (t.includes(".")) t = t.replace(/0+$/, "").replace(/\.$/, "");
      return t;
    }
    return v.toExponential(digits - 1).replace("e+", "e");
  };
  /** The values at the sensors spread over a surface's vertices with the weights the report worked out once
      (meg_qc.report.head3d.field_weights): each vertex the weighted mean of its nearest sensors that have a value,
      the mean of every value where none of them has one (meg_qc.report.head3d.spread, BIDS Manager's FieldSpread). */
  M.field = function field(w, values) {
    const idx = M.dec(w.index), wt = M.dec(w.weight), k = w.k, v = M.dec(values), n = idx.length / k;
    let all = 0, m = 0; for (const x of v) if (Number.isFinite(x)) { all += x; m++; }
    const mean = m ? all / m : NaN, out = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let s = 0, t = 0;
      for (let j = i * k; j < (i + 1) * k; j++) { const x = v[idx[j]]; if (Number.isFinite(x)) { s += wt[j] * x; t += wt[j]; } }
      out[i] = t > 0 ? s / t : mean;
    }
    return out;
  };
  /** Each vertex's color: the scale's color of its field value (between cmin and cmax, reversed when asked), mixed
      toward ``base`` (the surface's own color) as the field's reach fades (0: the surface alone). A see-through
      ``base`` (rgba: a MEG helmet's glass) fades the alpha too, from the field's opaque color to the glass's. */
  M.fieldColors = function fieldColors(values, reach, scale, cmin, cmax, base, reverse) {
    const r = M.dec(reach), b = parseRgb(base), out = new Array(values.length);
    for (let i = 0; i < values.length; i++) {
      let t = cmax > cmin ? (values[i] - cmin) / (cmax - cmin) : 0.5;
      if (reverse) t = 1 - t;
      const c = parseRgb(M.scaleColor(scale, t)), a = r[i], rgb = [0, 1, 2].map((k) => Math.round(b[k] + a * (c[k] - b[k]))).join(",");
      out[i] = b[3] < 1 ? `rgba(${rgb},${+(b[3] + a * (1 - b[3])).toFixed(3)})` : `rgb(${rgb})`;
    }
    return out;
  };
  /** A color as [r, g, b, alpha] (hex, rgb or rgba). */
  function parseRgb(c) {
    const s = String(c).trim();
    if (s[0] === "#") { const h = s.slice(1); return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16), 1]; }
    const m = s.match(/rgba?\(([^)]+)\)/);
    if (!m) return [128, 128, 128, 1];
    const v = m[1].split(",").map(Number);
    return [v[0], v[1], v[2], v.length > 3 && Number.isFinite(v[3]) ? v[3] : 1];
  }

  // ------------------------------------------------------------------ shared resources and the walk that resolves a spec
  /** Each of ``values`` (a list or a binary array) ``times`` times in a row: a value per sphere given to each of
      its vertices ({"$each": values, "times": n} in a spec). */
  M.each = function each(values, times) {
    const src = M.dec(values), out = new Array(src.length * times);
    let k = 0;
    for (let i = 0; i < src.length; i++) for (let j = 0; j < times; j++) out[k++] = src[i];
    return out;
  };
  /** ``value`` with every token resolved, every {"$ref"} replaced by (or merged with) its shared resource and every
      {"$each"} spread (M.each); binary arrays are kept as they are (never copied). ``ref(name)`` gives a resource. */
  M.resolve = function resolve(value, ctx, ref) {
    if (typeof value === "string") return value.charCodeAt(0) === 64 ? M.token(ctx, value) : value;
    if (Array.isArray(value)) return value.map((v) => resolve(v, ctx, ref));
    if (value && typeof value === "object") {
      if ("bdata" in value) return value;
      if (value.$each !== undefined) return M.each(resolve(value.$each, ctx, ref), value.times);
      if (typeof value.$ref === "string") {
        const shared = ref(value.$ref);
        const keys = Object.keys(value);
        if (keys.length === 1) return shared && shared.$each !== undefined ? resolve(shared, ctx, ref) : shared;
        const out = Object.assign({}, shared);
        for (const k of keys) if (k !== "$ref") out[k] = resolve(value[k], ctx, ref);
        return out;
      }
      const out = {};
      for (const k in value) out[k] = resolve(value[k], ctx, ref);
      return out;
    }
    return value;
  };

  if (typeof module !== "undefined" && module.exports) module.exports = M;
})(typeof window !== "undefined" ? window : globalThis);
