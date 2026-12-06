/* MEEGqc report: the page. Routing between the menu's entries, the top bar's switches (the recording by its task,
   run and the other entities that name it; the channel type, "MAG and GRAD" only when both exist; the GQI attempt),
   the QC switch, Dashboard and Read, light and dark, the palettes, Hide grids, the Plot settings drawer, the Style menu
   of each card, the layout (resizable, movable, hidden and opened-large cards, presets, saved and shared as a file),
   lazy drawing (a figure is parsed and drawn only when it is shown; 2-D figures before 3-D scenes), and the memory of
   every choice (localStorage, per report kind). Every figure's height is its card's, never measured from the figure. */
(function () {
  "use strict";
  const M = window.MEEGQC, K = M.kinds, LAY = M.layout;
  const $ = (sel, root) => (root || document).querySelector(sel);
  const $$ = (sel, root) => Array.from((root || document).querySelectorAll(sel));
  const META = JSON.parse($("#report-meta").textContent);
  const COLORS = JSON.parse($("#report-colors").textContent);
  const root = document.documentElement, body = document.body;
  window.__draws = []; window.__ff = null; window.__errors = []; window.__switches = [];
  window.addEventListener("error", (e) => window.__errors.push(String(e.message || e)));
  window.addEventListener("unhandledrejection", (e) => window.__errors.push(String(e.reason && e.reason.message || e.reason)));

  // ------------------------------------------------------------------ memory
  const PREFS = "meegqc-report-prefs", MEM = "meegqc-report-" + META.kind;
  const load = (k, d) => { try { const v = localStorage.getItem(k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } };
  const save = (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) { /* storage blocked: nothing kept */ } };
  const prefs = Object.assign({ mode: null, read: false, qc: true, grids: true, palette: COLORS.default }, load(PREFS, {}));
  if (!prefs.mode) prefs.mode = matchMedia && matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  if (!COLORS.palettes[prefs.palette]) prefs.palette = COLORS.default;
  const mem = Object.assign({ t: 0, fig: {}, kind: {}, card: {}, sw: {}, layout: {}, preset: "dashboard" }, load(MEM, {}));
  const saveMem = () => save(MEM, mem), savePrefs = () => save(PREFS, prefs), tick = () => ++mem.t;
  const ctx = () => M.colorContext(COLORS, prefs.palette, prefs.read ? "read" : "dash", prefs.mode);

  // ------------------------------------------------------------------ specs and shared resources (parsed when first used)
  const specs = {}, shared = {};
  const specOf = (id) => specs[id] || (specs[id] = JSON.parse($("#s-" + id).textContent));
  const ref = (name) => shared[name] || (shared[name] = JSON.parse($("#r-" + CSS.escape(name)).textContent));

  function template(c) {
    const u = c.ui;
    const axis = { gridcolor: u.grid, linecolor: u.axis, zerolinecolor: u.grid, tickcolor: u.axis, title: { font: { color: u.fg2 } }, tickfont: { color: u.fg2 } };
    const scene = { backgroundcolor: "rgba(0,0,0,0)", gridcolor: u.grid, linecolor: u.axis, zerolinecolor: u.grid };
    return { layout: {
      font: { family: "Inter, system-ui, sans-serif", color: u.fg, size: 12 }, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
      colorway: Array.from({ length: 8 }, (_, i) => c.named["series." + i]),
      xaxis: axis, yaxis: axis, hoverlabel: { bgcolor: u.surface, bordercolor: u.border, font: { color: u.fg, family: "Inter, system-ui, sans-serif" } },
      legend: { font: { color: u.fg2 }, bgcolor: "rgba(0,0,0,0)", title: { font: { color: u.fg2 } } },
      coloraxis: { colorbar: { outlinewidth: 0, tickfont: { color: u.fg2 }, title: { font: { color: u.fg2 } } } },
      scene: { xaxis: scene, yaxis: scene, zaxis: scene }, polar: { bgcolor: "rgba(0,0,0,0)" },
      annotationdefaults: { font: { color: u.fg2 } },
    }, data: { heatmap: [{ colorbar: { outlinewidth: 0, tickfont: { color: u.fg2 }, title: { font: { color: u.fg2 } } } }],
      mesh3d: [{ colorbar: { outlinewidth: 0, tickfont: { color: u.fg2 }, title: { font: { color: u.fg2 } } } }],
      pie: [{ textfont: { color: u.fg } }] } };
  }

  // ------------------------------------------------------------------ building a figure
  const live = new Map();           // plot element -> {spec, st, controls, qc, kind, ...}
  const isShown = (el) => el.offsetParent !== null && el.getClientRects().length > 0;
  function figureFor(el) {
    const s = specOf(el.dataset.spec);
    const L0 = live.get(el) || {};
    const st = L0.st || {};
    const c = ctx();
    let f;
    if (s.t === "cem") f = K.cem(s, st);
    else if (s.t === "longtrace") f = K.longtrace(s, st, Math.max(400, el.clientWidth) * 2);
    else if (s.t === "boxes") f = K.boxes(s, st, c);
    else f = { data: s.data, layout: s.layout, controls: s.controls || [], qc: s.qc || {} };
    const data = M.resolve(f.data, c, ref);
    const layout = M.resolve(JSON.parse(JSON.stringify(f.layout || {})), c, ref);
    if (s.channel_fits) data.push({ type: "scatter", x: [], y: [], mode: "lines", name: "Fit of the channel under the pointer",
      line: { width: 2.4, dash: "dot", color: c.named["line.fit"] }, hoverinfo: "skip", showlegend: false });
    if (s.t === "cem") for (const tr of data) if (tr.type === "heatmap" && Array.isArray(tr.customdata) && typeof tr.customdata[0] === "string")
      tr.customdata = tr.customdata.map((n) => new Array(tr.x.length).fill(n));
    layout.template = template(c);
    delete layout.height; delete layout.width; layout.autosize = true;
    if (!prefs.grids) gridsOff(layout);
    const config = Object.assign({ displaylogo: false, responsive: false, modeBarButtonsToRemove: ["lasso2d", "select2d", "toImage"],
      scrollZoom: !!(s.config && s.config.scrollZoom) }, s.three_d ? {} : {});
    return { s, st, data, layout, config, controls: f.controls || [], qc: f.qc || s.qc || {}, keep: f.keep, regions: f.regions };
  }
  function gridsOff(L) {
    for (const k of Object.keys(L)) {
      if (/^[xy]axis\d*$/.test(k)) L[k] = Object.assign({}, L[k], { showgrid: false });
      if (/^scene\d*$/.test(k)) for (const a of ["xaxis", "yaxis", "zaxis"]) L[k][a] = Object.assign({}, L[k][a] || {}, { showgrid: false });
    }
    if (!L.xaxis) L.xaxis = { showgrid: false };
    if (!L.yaxis) L.yaxis = { showgrid: false };
  }
  /** The figure's height: the card's (the user's when resized), never below the figure's smallest. */
  function heightOf(el) {
    const s = specOf(el.dataset.spec), size = s.size || { min: [300, 260], pref: [600, 400] };
    if (el.closest(".is-large")) return Math.max(size.min[1], Math.round(window.innerHeight * 0.72));
    const card = el.closest(".card"), page = el.closest(".page");
    const user = page && card ? ((mem.layout[page.id] || {}).h || {})[card.dataset.card] : undefined;
    return LAY.height(size.pref[1], size.min[1], user);
  }

  // ------------------------------------------------------------------ drawing
  let queue = Promise.resolve();
  function drawShown() {
    const page = $(".page.active");
    if (!page || !window.Plotly) return queue;
    for (const el of $$(".plot", page)) {
      const L = live.get(el);
      if (L && L.stale && el._fullLayout && isShown(el)) { L.stale = false; queue = queue.then(() => retheme(el)).catch(fail); }
    }
    const todo = $$(".plot", page).filter((el) => !live.has(el) && isShown(el));
    todo.sort((a, b) => (specOf(a.dataset.spec).three_d ? 1 : 0) - (specOf(b.dataset.spec).three_d ? 1 : 0));
    for (const el of todo) {
      live.set(el, { pending: true });
      queue = queue.then(() => new Promise((ok) => requestAnimationFrame(ok))).then(() => draw(el)).catch(fail);
    }
    queue = queue.then(() => { window.__idle = performance.now(); foldAll(page); });
    return queue;
  }
  function fail(e) { console.error(e); window.__errors.push(String(e && e.message || e)); }
  async function draw(el) {
    if (!isShown(el)) { live.delete(el); return; }
    const t0 = performance.now();
    el.classList.add("busy");
    const f = figureFor(el);
    el.style.height = heightOf(el) + "px";
    await Plotly.newPlot(el, f.data, f.layout, f.config);
    el.classList.remove("busy");
    const L = { s: f.s, st: f.st, controls: f.controls, qc: f.qc, keep: f.keep, regions: f.regions, kind: f.s.kind || "Other" };
    live.set(el, L);
    hook(el, L);
    renderControls(el);
    await replay(el);
    applyQC(el);
    const t1 = performance.now();
    if (window.__ff === null) window.__ff = t1;
    if (window.__switch && window.__switch.first === null) window.__switch.first = t1;
    window.__draws.push({ id: el.dataset.spec, kind: L.kind, ms: Math.round(t1 - t0), at: Math.round(t1) });
    if (ro) ro.observe(el);
    await fitTitles(el);
  }
  /** Resize a drawn figure to its element (its height the card's), in the draw queue, so a page that waits for the
      queue waits for the resize too; then its axis titles are fitted again. */
  function resize(el) {
    queue = queue.then(async () => {
      if (!el._fullLayout || !isShown(el)) return;
      const h = heightOf(el) + "px"; if (el.style.height !== h) el.style.height = h;
      await Plotly.Plots.resize(el);
      await fitTitles(el);
    }).catch(fail);
    return queue;
  }
  /** An axis title longer than its axis is wrapped onto lines that fit it (a narrow card, a long title), fitted
      again on every resize and back on one line when it fits. */
  async function fitTitles(el) {
    const fl = el._fullLayout; if (!fl || !fl._size) return;
    const upd = {};
    for (const name of Object.keys(fl).filter((k) => /^[xy]axis\d*$/.test(k))) {
      const ax = fl[name], t = ax && ax.title && ax.title.text; if (!t || !ax.visible) continue;
      const node = el.querySelector(`.g-${ax._id}title text`); if (!node) continue;
      const span = (name[0] === "x" ? fl._size.w : fl._size.h) * Math.abs((ax.domain || [0, 1])[1] - (ax.domain || [0, 1])[0]);
      const lines = String(t).split("<br>"), longest = Math.max(...lines.map((x) => x.length));
      let width; try { width = node.getBBox().width; } catch (e) { continue; }
      if (!(width > 0) || !(longest > 0)) continue;
      const perChar = width / longest, fits = Math.max(8, Math.floor((span * 0.96) / perChar));
      const words = String(t).replace(/<br>/g, " ").split(" "), out = [];
      let line = "";
      for (const w of words) { if (line && (line + " " + w).length > fits) { out.push(line); line = w; } else line = line ? line + " " + w : w; }
      if (line) out.push(line);
      const text = out.join("<br>");
      if (text !== t) upd[`${name}.title.text`] = text;
    }
    if (Object.keys(upd).length) await Plotly.relayout(el, upd);
    await declutter(el);
  }
  /** The labels above a figure (annotations at the top of its plot, such as the noise peaks') set apart: each on
      the first row where it overlaps no other, as many rows as they need, the top margin made room for them. */
  async function declutter(el) {
    const fl = el._fullLayout, anns = (el.layout && el.layout.annotations) || [];
    if (!fl || !anns.length) return;
    const top = anns.map((a, i) => [a, i]).filter(([a]) => a.yref === "paper" && a.y >= 0.999 && a.xref && a.xref !== "paper"
      && a.visible !== false && a.declutter !== false);
    if (top.length < 2) return;
    const boxes = new Map();
    for (const g of el.querySelectorAll(".infolayer .annotation")) {
      const i = +g.getAttribute("data-index"); const r = g.getBoundingClientRect(); if (r.width) boxes.set(i, r);
    }
    const items = top.filter(([, i]) => boxes.has(i)).map(([a, i]) => ({ i, a, r: boxes.get(i), shift: a.yshift || 0 }));
    items.sort((p, q) => (p.r.left + p.r.right) - (q.r.left + q.r.right));
    const rows = [], upd = {};
    for (const it of items) {
      const w = it.r.width, center = (it.r.left + it.r.right) / 2, left = center - w / 2 - 4;
      let row = rows.findIndex((end) => end <= left);
      if (row < 0) { rows.push(0); row = rows.length - 1; }
      rows[row] = center + w / 2;
      const shift = 15 * row;
      if (it.a.yshift !== shift || it.a.xanchor !== "center") { upd[`annotations[${it.i}].yshift`] = shift; upd[`annotations[${it.i}].xanchor`] = "center"; }
    }
    const need = 30 + 15 * rows.length;
    if ((fl.margin.t || 0) < need) upd["margin.t"] = need;
    if (Object.keys(upd).length) await Plotly.relayout(el, upd);
  }
  function hook(el, L) {
    if (L.s.t === "longtrace") el.on("plotly_relayout", (ev) => {
      if (!("xaxis.range[0]" in ev || "xaxis.range" in ev || "xaxis.autorange" in ev)) return;
      const r = el._fullLayout.xaxis.range, auto = ev["xaxis.autorange"];
      const idx = K.traceIndexes(L.s, auto ? NaN : +r[0], auto ? NaN : +r[1], (el._fullLayout._size.w || 1000) * 2);
      const [x, y] = K.tracePoints(L.s, idx);
      Plotly.restyle(el, { x: [x], y: [y] }, [0]);
    });
    if (L.regions) el.on("plotly_legendclick", (ev) => {
      const tr = ev.data[ev.curveNumber];
      if (tr.meta !== "area" || !L.regions[tr.name]) return true;
      L.hidden = L.hidden || new Set();
      const off = !L.hidden.has(tr.name);
      if (off) L.hidden.add(tr.name); else L.hidden.delete(tr.name);
      const lay = {}; for (const i of L.regions[tr.name]) lay[`shapes[${i}].visible`] = !off;
      Plotly.relayout(el, lay); Plotly.restyle(el, { opacity: off ? 0.35 : 1 }, [ev.curveNumber]);
      return false;
    });
    if (L.s.channel_fits) {
      const fits = L.s.channel_fits, xs = Array.from(M.dec(fits.x)), last = el.data.length - 1;
      el.on("plotly_hover", (ev) => {
        const p = ev.points && ev.points[0]; if (!p) return;
        const f = fits.fits[p.data.name]; if (!f) return;
        Plotly.restyle(el, { x: [xs], y: [xs.map((x) => Math.pow(10, f[1] - f[0] * Math.log10(x)))] }, [last]);
      });
      el.on("plotly_unhover", () => Plotly.restyle(el, { x: [[]], y: [[]] }, [last]));
    }
  }
  const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver((entries) => {
    for (const e of entries) if (live.has(e.target) && e.target._fullLayout && isShown(e.target)) resize(e.target);
  }) : null;
  async function retheme(el) {
    const L = live.get(el); if (!L || !el._fullLayout) return;
    L.stale = false;
    const f = figureFor(el);
    el.style.height = heightOf(el) + "px";
    await Plotly.react(el, f.data, f.layout, f.config);
    L.controls = f.controls; L.qc = f.qc; L.all = null;
    renderControls(el);
    await replay(el);
    applyQC(el);
    await fitTitles(el);
  }
  async function rethemeAll() {
    for (const [el, L] of live) {
      if (!el._fullLayout) continue;
      if (!el.closest(".page.active") || !isShown(el)) { L.stale = true; continue; }
      await retheme(el);
    }
  }

  // ------------------------------------------------------------------ controls (under the figure: view; in the Style menu: style)
  const MARKER = [3, 4, 5.5, 7, 8.5, 10, 12, 14], TICK = [9, 10, 12, 14, 16, 18, 20, 22];
  function drawsLine(tr) {
    const t = (tr.type || "scatter").toLowerCase(), mode = (tr.mode || "").toLowerCase();
    if (!((["scatter", "scattergl"].includes(t) && mode.includes("lines")) || ["violin", "box"].includes(t))) return false;
    const w = tr.line && tr.line.width; return w === undefined || w === null || +w > 0;
  }
  function genericStyle(el) {
    const out = [], data = el.data;
    const lines = data.map((tr, i) => [tr, i]).filter(([tr]) => drawsLine(tr) && tr.meta !== "qc").map(([, i]) => i);
    if (lines.length) {
      const w0 = (data[lines[0]].line || {}).width || 2;
      out.push({ title: "Line thickness", group: "style", active: Math.max(0, Math.min(7, Math.round(w0) - 1)),
        buttons: [1, 2, 3, 4, 5, 6, 7, 8].map((lv) => ({ label: String(lv), method: "restyle", args: [{ "line.width": lv }, lines] })) });
    }
    const dots = data.map((tr, i) => [tr, i]).filter(([tr]) => ["scatter", "scattergl"].includes((tr.type || "scatter")) && (tr.mode || "").includes("markers")
      && tr.meta !== "qc" && tr.x && (tr.x.length > 1 || (tr.x._v && tr.x._v.length > 1) || tr.x.bdata)).map(([, i]) => i);
    if (dots.length) {
      const s0 = ((data[dots[0]].marker || {}).size) || 8;
      let act = 0, best = 1e9; MARKER.forEach((m, k) => { if (Math.abs(m - s0) < best) { best = Math.abs(m - s0); act = k; } });
      out.push({ title: "Dot size", group: "style", active: act, buttons: MARKER.map((m, k) => ({ label: String(k + 1), method: "restyle", args: [{ "marker.size": m }, dots] })) });
    }
    const L = el.layout;
    const axes = Object.keys(L).filter((k) => /^[xy]axis\d*$/.test(k) && L[k].visible !== false), scenes = Object.keys(L).filter((k) => /^scene\d*$/.test(k));
    if (axes.length) out.push({ title: "Axis text size", group: "style", active: 2, buttons: TICK.map((t, k) => {
      const p = {}; for (const a of axes) { p[a + ".tickfont.size"] = t; p[a + ".title.font.size"] = t + 2; }
      return { label: String(k + 1), method: "relayout", args: [p] };
    }) });
    if (scenes.length) out.push({ title: "Rotation", group: "style", active: 0, buttons: [
      { label: "Turntable", method: "relayout", args: [Object.fromEntries(scenes.map((s) => [s + ".dragmode", "turntable"]))] },
      { label: "Orbit", method: "relayout", args: [Object.fromEntries(scenes.map((s) => [s + ".dragmode", "orbit"]))] }] });
    return out;
  }
  function expand(c, el, L) {
    if (!("colormap" in c)) return c;
    const names = Object.keys(COLORS.colormaps), first = (ctx().pal.scales || {}).topo || "Red-Blue";
    const target = c.colormap;
    return { title: "Color map", group: "style", active: Math.max(0, names.indexOf(L.st.colormap || first)), buttons: names.map((n) => (target === "boxes"
      ? { label: n, rebuild: { colormap: n } }
      : { label: n, method: "restyle", args: [{ colorscale: [COLORS.colormaps[n]] }, target], also: { colormap: n } })) };
  }
  function allControls(el) {
    const L = live.get(el);
    if (!L.all) {
      const own = (L.controls || []).map((c) => expand(c, el, L)).map((c) => Object.assign({ group: "view" }, c));
      const titles = new Set(own.map((c) => c.title));
      L.all = own.concat(genericStyle(el).filter((c) => !titles.has(c.title)));
      L.all.forEach((c) => { if (c.cur === undefined) c.cur = c.active || 0; });
    }
    return L.all;
  }
  const figKey = (el) => el.dataset.spec;
  async function runButton(el, c, i, remember = true) {
    const b = c.buttons[i], L = live.get(el);
    if (b.rebuild) {
      const keep = (L.keep || []).map((g) => g.map((k) => el.data[k] && el.data[k].visible));
      Object.assign(L.st, b.rebuild);
      const f = figureFor(el);
      (L.keep || []).forEach((g, gi) => g.forEach((k, j) => { if (f.data[k]) f.data[k].visible = keep[gi][j]; }));
      await Plotly.react(el, f.data, f.layout, f.config);
      L.qc = f.qc; L.regions = f.regions || L.regions;
      applyQC(el);
      await fitTitles(el);
    } else if (b.method && b.method !== "skip") {
      const args = (b.args || []).map((a) => (a && typeof a === "object" && !Array.isArray(a)) ? M.resolve(a, ctx(), ref) : a);
      await Plotly[b.method](el, ...args);
      if (b.also) Object.assign(L.st, b.also);
    }
    c.cur = i;
    if (remember) { (mem.fig[figKey(el)] = mem.fig[figKey(el)] || {})[c.title] = { label: b.label, t: tick() }; saveMem(); }
    markButtons(el);
    await fitTitles(el);   // a larger axis text, another scale: the titles fitted again
    const note = el.closest(".vcell") && $(":scope > .ctl-note", el.closest(".vcell"));
    if (note) note.textContent = b.note || "";
  }
  async function replay(el) {
    const L = live.get(el); L.all = null;
    const own = mem.fig[figKey(el)] || {}, kind = mem.kind[L.kind] || {};
    const todo = [];
    for (const c of allControls(el)) {
      const a = own[c.title], b = kind[c.title];
      const pick = a && b ? (a.t >= b.t ? a : b) : (a || b);
      if (!pick) continue;
      const i = c.buttons.findIndex((x) => String(x.label) === String(pick.label));
      if (i >= 0 && i !== c.cur) todo.push([pick.t, c, i]);
    }
    todo.sort((x, y) => x[0] - y[0]);
    for (const [, c, i] of todo) { try { await runButton(el, c, i, false); } catch (e) { fail(e); } }
    markButtons(el);
  }
  function renderControls(el) {
    const cell = el.closest(".vcell"); if (!cell) return;
    const host = $(":scope > .ctl-rows", cell); if (!host) return;
    host.innerHTML = "";
    allControls(el).forEach((c, ci) => {
      if (c.group !== "view" || c.buttons.length < 2) return;
      const row = document.createElement("div"); row.className = "ctl-row";
      const lab = document.createElement("span"); lab.className = "ctl-label"; lab.textContent = c.title; row.appendChild(lab);
      const seg = document.createElement("div"); seg.className = "seg"; seg.setAttribute("role", "radiogroup"); seg.setAttribute("aria-label", c.title);
      c.buttons.forEach((b, bi) => { const x = document.createElement("button"); x.type = "button"; x.textContent = String(b.label);
        x.dataset.ci = ci; x.dataset.bi = bi; x.setAttribute("role", "radio"); seg.appendChild(x); });
      row.appendChild(seg); host.appendChild(row);
    });
    let note = $(":scope > .ctl-note", cell);
    const noted = allControls(el).find((c) => c.group === "view" && c.buttons.some((b) => b.note));
    if (noted) { if (!note) { note = document.createElement("p"); note.className = "note ctl-note"; cell.appendChild(note); } note.textContent = noted.buttons[noted.cur].note || ""; }
    markButtons(el);
  }
  function markButtons(el) {
    const cell = el.closest(".vcell"); if (!cell) return;
    const ctl = allControls(el);
    $$(".ctl-rows button[data-ci]", cell).forEach((b) => { const on = ctl[+b.dataset.ci].cur === +b.dataset.bi; b.classList.toggle("on", on); b.setAttribute("aria-checked", on); });
    $$(".fold-btn[data-fold-ci]", cell).forEach((b) => { const c = ctl[+b.dataset.foldCi]; b.textContent = String(c.buttons[c.cur].label); });
  }

  // ------------------------------------------------------------------ the QC switch: what the thresholds flag, hidden without a redraw
  function applyQC(el) {
    const L = live.get(el); if (!L || !el._fullLayout) return;
    const q = L.qc || {}, on = prefs.qc;
    if (q.traces && q.traces.length) Plotly.restyle(el, { visible: on }, q.traces);
    const lay = {};
    (q.shapes || []).forEach((i) => { lay[`shapes[${i}].visible`] = on; });
    (q.annotations || []).forEach((i) => { lay[`annotations[${i}].visible`] = on; });
    if (Object.keys(lay).length) Plotly.relayout(el, lay);
  }
  function setQC(on) {
    prefs.qc = on; savePrefs();
    body.classList.toggle("qc-off", !on);
    $$("[data-qc-toggle]").forEach((b) => { b.setAttribute("aria-pressed", on); b.classList.toggle("on", on); });
    for (const el of live.keys()) applyQC(el);
    const page = $(".page.active");
    if (!on && page && page.dataset.qcPage) location.hash = "#overview";
    layoutPage($(".page.active")); drawShown();
  }

  // ------------------------------------------------------------------ the switches: recording (by its entities), channel type, GQI attempt
  const recs = META.recordings || [];
  const state = { rec: (mem.sw.rec && recs.some((r) => r.key === mem.sw.rec)) ? mem.sw.rec : (recs[0] || {}).key,
    type: mem.sw.type || META.default_type, attempt: mem.sw.attempt || META.default_attempt };
  if (!(META.attempts || []).includes(state.attempt)) state.attempt = META.default_attempt;
  const recOf = (key) => recs.find((r) => r.key === key) || recs[0] || { types: [], ent: {} };
  function effectiveType() {
    const r = recOf(state.rec), types = r.types || [];
    if (state.type === "both") return types.includes("mag") && types.includes("grad") ? "both" : types[0];
    return types.includes(state.type) ? state.type : types[0];
  }
  function pickRecording(dim, value) {
    const cur = recOf(state.rec).ent;
    let best = null, score = -1;
    for (const r of recs) {
      if (r.ent[dim] !== value) continue;
      const s = Object.keys(cur).reduce((n, d) => n + (r.ent[d] === cur[d] ? 1 : 0), 0);
      if (s > score) { score = s; best = r; }
    }
    return best ? best.key : state.rec;
  }
  function markSwitches() {
    const r = recOf(state.rec), et = effectiveType();
    $$("[data-switch]").forEach((g) => {
      const id = g.dataset.switch;
      $$("[data-value]", g).forEach((b) => {
        const v = b.dataset.value;
        let on, avail = true;
        if (id === "type") { on = v === et; avail = v === "both" ? (r.types.includes("mag") && r.types.includes("grad")) : r.types.includes(v); }
        else if (id === "attempt") { on = v === state.attempt; avail = (r.attempts || []).includes(v); }
        else { on = r.ent[id] === v; avail = recs.some((x) => x.ent[id] === v); }
        b.classList.toggle("on", on); b.setAttribute("aria-checked", on); b.classList.toggle("off", !avail);
        b.title = avail ? "" : "Not in this recording";
      });
    });
    $$(".fold-btn[data-fold-switch]").forEach((b) => { const on = $(`[data-switch="${b.dataset.foldSwitch}"] .on`); b.textContent = on ? on.textContent : b.textContent; });
  }
  function applySwitches() {
    const et = effectiveType();
    for (const box of $$(".keys")) {
      const keys = $$(":scope > .key", box);
      const hasBoth = keys.some((k) => k.dataset.type === "both" && (!k.dataset.rec || k.dataset.rec === state.rec));
      let shown = 0;
      for (const k of keys) {
        const t = k.dataset.type;
        const typeOk = !t || (et === "both" ? (hasBoth ? t === "both" : (t === "mag" || t === "grad")) : t === et);
        const ok = (!k.dataset.rec || k.dataset.rec === state.rec) && typeOk && (!k.dataset.attempt || k.dataset.attempt === state.attempt);
        k.hidden = !ok; if (ok) shown++;
      }
      box.classList.toggle("both", et === "both" && shown > 1 && !hasBoth);
      let empty = $(":scope > .empty-key", box);
      if (!shown && keys.length) {
        if (!empty) { empty = document.createElement("p"); empty.className = "empty-key"; box.appendChild(empty); }
        empty.textContent = box.dataset.empty || "This recording holds no values for this choice.";
        empty.hidden = false;
      } else if (empty) empty.hidden = true;
    }
    markSwitches();
    numberFigures();
    layoutPage($(".page.active"));
    return drawShown();
  }

  // ------------------------------------------------------------------ the view buttons above a card's figure
  function applyView(card) {
    const view = card.dataset.view;
    $$(".vbar button", card).forEach((b) => { const on = b.dataset.view === view; b.classList.toggle("on", on); b.setAttribute("aria-checked", on); });
    for (const key of $$(".key", card)) {
      const plots = $$(":scope > .vplot", key);
      const has = plots.some((p) => p.dataset.v === view);
      plots.forEach((p, i) => { p.hidden = has ? p.dataset.v !== view : i !== 0; });
    }
  }

  // ------------------------------------------------------------------ the layout: spans from what the figures need, resize, move, hide, large
  const GAP = 16;
  function shownMins(card) {
    const mins = [];
    for (const key of $$(".keys > .key", card)) {
      if (key.hidden) continue;
      for (const v of $$(":scope > .vplot", key)) {
        if (v.hidden) continue;
        for (const p of $$(".plot", v)) mins.push((specOf(p.dataset.spec).size || { min: [300, 260] }).min[0]);
      }
    }
    return mins;
  }
  function layoutPage(page) {
    if (!page) return;
    const lay = mem.layout[page.id] || {};
    for (const grid of $$(".grid", page)) {
      const gridW = grid.clientWidth || page.clientWidth || 1200;
      for (const card of $$(":scope > .card", grid)) {
        if (card.classList.contains("is-large")) continue;
        const built = LAY.WIDTH[card.dataset.w] || 12;
        const want = (lay.span || {})[card.dataset.card] || LAY.presetSpan(mem.preset, built, !!$(".plot", card));
        const mins = shownMins(card);
        const both = $(".keys.both", card);
        const multi = $$(".vplot.multi", card).filter((v) => !v.hidden);
        let spanInfo;
        if (prefs.read) spanInfo = { span: 12, stack: LAY.needSide(mins) > gridW };
        else spanInfo = LAY.cardSpan(want, mins, gridW, GAP);
        card.style.setProperty("--span", spanInfo.span);
        if (both) both.classList.toggle("stack", spanInfo.stack);
        for (const v of multi) { v.style.setProperty("--n", v.dataset.n); v.classList.toggle("stack", spanInfo.stack); }
      }
    }
    // a drawn figure whose slot changed (its height, or its width alone: both MEG types side by side) drawn again
    // at its slot's size, through the draw queue
    for (const el of $$(".plot", page)) if (isShown(el)) {
      const h = heightOf(el) + "px", newHeight = el.style.height !== h;
      if (newHeight) el.style.height = h;
      if (el._fullLayout && (newHeight || Math.abs(el.clientWidth - el._fullLayout.width) > 1)) resize(el);
    }
    foldAll(page);
  }
  // the layout laid out at once (a frame can come late on a busy page), then every figure shown resized in the queue
  function afterLayout() { layoutPage($(".page.active")); for (const el of live.keys()) if (el._fullLayout && isShown(el)) resize(el); return drawShown(); }
  function saveCard(page, card, what, value) {
    const lay = mem.layout[page.id] = mem.layout[page.id] || {};
    (lay[what] = lay[what] || {})[card.dataset.card] = value; saveMem();
  }
  function saveOrder(page) {
    const lay = mem.layout[page.id] = mem.layout[page.id] || {};
    lay.order = $$(".grid > .card", page).map((c) => c.dataset.card); saveMem();
  }
  function restoreLayout(page) {
    const lay = mem.layout[page.id] || {};
    if (lay.order) for (const grid of $$(".grid", page)) {
      const cards = $$(":scope > .card", grid), pos = new Map(lay.order.map((id, i) => [id, i]));
      cards.sort((a, b) => (pos.has(a.dataset.card) ? pos.get(a.dataset.card) : 999) - (pos.has(b.dataset.card) ? pos.get(b.dataset.card) : 999)).forEach((c) => grid.appendChild(c));
    }
    const hidden = new Set(lay.hidden || []);
    $$(".card", page).forEach((c) => c.classList.toggle("hidden-card", hidden.has(c.dataset.card)));
    const bar = $(".hidden-bar", page);
    const list = $$(".card.hidden-card", page);
    bar.hidden = !list.length;
    $(".hidden-list", bar).innerHTML = "";
    for (const c of list) { const b = document.createElement("button"); b.type = "button"; b.className = "chip-btn"; b.dataset.unhide = c.dataset.card;
      b.textContent = "Show " + $(".card-title", c).firstChild.textContent.trim(); $(".hidden-list", bar).appendChild(b); }
  }
  function preset(name) {
    mem.preset = name;
    for (const page of $$(".page")) { const lay = mem.layout[page.id] || {}; delete lay.span; delete lay.h; mem.layout[page.id] = lay; }
    saveMem(); afterLayout();
  }
  // resizing a card by its lower right corner: width snaps to the grid's spans, height to 10 px, never below what it needs
  let resizing = null;
  document.addEventListener("pointerdown", (ev) => {
    const g = ev.target.closest && ev.target.closest(".resize-grip"); if (!g || prefs.read) return;
    const card = g.closest(".card"), page = card.closest(".page"), grid = card.parentElement, plot = $(".key:not([hidden]) .vplot:not([hidden]) .plot", card);
    resizing = { card, page, grid, x: ev.clientX, y: ev.clientY, w: card.getBoundingClientRect().width, h: plot ? plot.getBoundingClientRect().height : 0, plot };
    card.classList.add("resizing"); g.setPointerCapture(ev.pointerId); ev.preventDefault();
  });
  document.addEventListener("pointermove", (ev) => {
    if (!resizing) return;
    const r = resizing, mins = shownMins(r.card);
    const span = LAY.snapSpan(r.w + ev.clientX - r.x, mins, r.grid.clientWidth, GAP);
    r.card.style.setProperty("--span", span); r.span = span;
    if (r.plot) { const s = specOf(r.plot.dataset.spec).size; r.hgt = LAY.height(0, s.min[1], r.h + ev.clientY - r.y);
      for (const p of $$(".plot", r.card)) p.style.height = Math.max(r.hgt, specOf(p.dataset.spec).size.min[1]) + "px"; }
  });
  document.addEventListener("pointerup", () => {
    if (!resizing) return;
    const r = resizing; resizing = null; r.card.classList.remove("resizing");
    if (r.span) saveCard(r.page, r.card, "span", r.span);
    if (r.hgt) saveCard(r.page, r.card, "h", r.hgt);
    afterLayout();
  });
  // moving: drag by the grip, or Alt and an arrow key on it
  let dragCard = null;
  document.addEventListener("dragstart", (ev) => { const g = ev.target.closest && ev.target.closest(".grip-drag"); if (!g) return;
    dragCard = g.closest(".card"); dragCard.classList.add("dragging"); ev.dataTransfer.effectAllowed = "move"; try { ev.dataTransfer.setData("text/plain", dragCard.dataset.card); } catch (e) { /* some browsers refuse */ } });
  document.addEventListener("dragover", (ev) => { if (!dragCard) return; const over = ev.target.closest && ev.target.closest(".card");
    if (!over || over === dragCard || over.parentElement !== dragCard.parentElement) return; ev.preventDefault();
    const r = over.getBoundingClientRect(); const after = (ev.clientY - r.top) > r.height / 2 || (ev.clientX - r.left) > r.width * 0.66;
    over.parentElement.insertBefore(dragCard, after ? over.nextSibling : over); });
  document.addEventListener("dragend", () => { if (!dragCard) return; dragCard.classList.remove("dragging"); saveOrder(dragCard.closest(".page")); dragCard = null; numberFigures(); afterLayout(); });
  function moveCard(card, d) {
    const sib = d < 0 ? card.previousElementSibling : card.nextElementSibling; if (!sib) return;
    if (d < 0) card.parentElement.insertBefore(card, sib); else card.parentElement.insertBefore(sib, card);
    saveOrder(card.closest(".page")); numberFigures(); afterLayout(); $(".grip-drag", card).focus();
  }
  function openLarge(card) {
    const ov = $("#large"), slot = $(".large-body", ov);
    const ph = document.createElement("div"); ph.className = "card-placeholder"; card.parentElement.insertBefore(ph, card);
    card._ph = ph; slot.appendChild(card); card.classList.add("is-large"); ov.hidden = false;
    $(".large-close", ov).focus();
    for (const p of $$(".plot", card)) resize(p);
    drawShown();
  }
  function closeLarge() {
    const ov = $("#large"), card = $(".card", ov); if (!card) { ov.hidden = true; return; }
    card.classList.remove("is-large"); card._ph.parentElement.insertBefore(card, card._ph); card._ph.remove(); ov.hidden = true;
    afterLayout();
  }
  function cardMenu(card, btn) {
    const pop = popover(btn, "menu-pop", "Card layout");
    const page = card.closest(".page");
    const item = (label, fn, on) => { const b = document.createElement("button"); b.type = "button"; b.setAttribute("role", "menuitem"); b.textContent = label;
      if (on) b.classList.add("on"); b.addEventListener("click", () => { closeMenus(); fn(); }); pop.appendChild(b); };
    const t = document.createElement("div"); t.className = "pop-title"; t.textContent = "Width"; pop.appendChild(t);
    const cur = +getComputedStyle(card).getPropertyValue("--span") || 12;
    for (const [label, span] of [["A third", 4], ["Half", 6], ["Two thirds", 8], ["Full width", 12]])
      item(label, () => { saveCard(page, card, "span", span); afterLayout(); }, cur === span);
    const sep = document.createElement("div"); sep.className = "pop-sep"; pop.appendChild(sep);
    item("Open large", () => openLarge(card)); item("Move up", () => moveCard(card, -1)); item("Move down", () => moveCard(card, 1));
    item("Hide", () => { const lay = mem.layout[page.id] = mem.layout[page.id] || {}; lay.hidden = Array.from(new Set((lay.hidden || []).concat([card.dataset.card])));
      saveMem(); restoreLayout(page); afterLayout(); });
    place(pop, btn);
  }
  function exportLayout() {
    const blob = new Blob([JSON.stringify({ meegqc_layout: 1, report_kind: META.kind, preset: mem.preset, layout: mem.layout }, null, 1)], { type: "application/json" });
    const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = `meegqc-layout-${META.kind}.json`; document.body.appendChild(a); a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 500);
  }
  function importLayout(file) {
    const r = new FileReader();
    r.onload = () => { try { const d = JSON.parse(r.result); if (!d.meegqc_layout) throw new Error("not a layout");
      mem.layout = d.layout || {}; mem.preset = d.preset || "dashboard"; saveMem(); $$(".page").forEach(restoreLayout); afterLayout(); toast("Layout read from " + file.name); }
      catch (e) { toast("This file is not a MEEGqc layout file."); } };
    r.readAsText(file);
  }

  // ------------------------------------------------------------------ folding: a row of buttons that does not fit its panel becomes a menu
  function foldAll(scope) {
    for (const seg of $$(".vbar .seg, .ctl-row .seg, .switch-wrap .seg", scope || document)) foldOne(seg);
  }
  function foldOne(seg) {
    const host = seg.parentElement; if (!host || !host.offsetParent) return;
    seg.classList.remove("folded");
    let btn = host.querySelector(":scope > .fold-btn"); if (btn) btn.hidden = true;
    // the room a row can take: its panel's (the top bar's switches, a figure's cell, the card), not the row's own
    const panel = host.closest(".switches") || host.closest(".vcell") || host.closest(".card") || host;
    const label = host.querySelector(":scope > .ctl-label, :scope > .switch-label");
    const avail = panel.clientWidth - (label ? label.offsetWidth + 8 : 0) - 4;
    const widest = Math.max(0, ...$$("button", seg).map((b) => b.scrollWidth + 22));
    if (!LAY.shouldFold(seg.offsetHeight, 32, widest, avail)) return;
    if (!btn) { btn = document.createElement("button"); btn.type = "button"; btn.className = "fold-btn"; btn.setAttribute("aria-haspopup", "menu"); host.appendChild(btn);
      btn.addEventListener("click", () => { const pop = popover(btn, "menu-pop", seg.getAttribute("aria-label") || "Choose");
        $$("button", seg).forEach((b) => { const x = document.createElement("button"); x.type = "button"; x.textContent = b.textContent; x.className = b.classList.contains("on") ? "on" : "";
          x.addEventListener("click", () => { closeMenus(); b.click(); btn.textContent = b.textContent; }); pop.appendChild(x); });
        place(pop, btn); }); }
    const on = $("button.on", seg) || $("button", seg);
    btn.textContent = on ? on.textContent : "Choose"; btn.hidden = false; seg.classList.add("folded");
  }

  // ------------------------------------------------------------------ popovers, the Style menu, the Plot settings drawer
  function popover(anchor, cls, label) {
    closeMenus();
    const pop = document.createElement("div"); pop.className = "popover " + (cls || ""); pop.setAttribute("role", cls === "menu-pop" ? "menu" : "dialog");
    pop.setAttribute("aria-label", label || "Menu"); return pop;
  }
  function place(pop, anchor) {
    document.body.appendChild(pop);
    const r = anchor.getBoundingClientRect();
    const top = window.scrollY + r.bottom + 6, maxLeft = window.innerWidth - pop.offsetWidth - 8;
    pop.style.top = top + "px"; pop.style.left = Math.max(8, Math.min(maxLeft, r.right - pop.offsetWidth)) + "px";
    const first = $("button", pop); if (first) first.focus();
  }
  function closeMenus() { $$("body > .popover").forEach((p) => p.remove()); }
  function openStyle(card, btn) {
    const plots = $$(".plot", card).filter((el) => live.has(el) && el._fullLayout && isShown(el));
    const pop = popover(btn, "", "Style");
    const seen = new Set();
    for (const el of plots) for (const c of allControls(el)) {
      if (c.group !== "style" || seen.has(c.title)) continue; seen.add(c.title);
      const g = document.createElement("div"); g.className = "pop-group";
      const t = document.createElement("div"); t.className = "pop-title"; t.textContent = c.title; g.appendChild(t);
      const seg = document.createElement("div"); seg.className = "seg";
      c.buttons.forEach((b, i) => { const x = document.createElement("button"); x.type = "button"; x.textContent = String(b.label); x.classList.toggle("on", c.cur === i);
        x.addEventListener("click", async () => { for (const p of plots) { const cc = allControls(p).find((y) => y.title === c.title); if (cc) { const j = cc.buttons.findIndex((y) => String(y.label) === String(b.label)); if (j >= 0) await runButton(p, cc, j); } }
          $$("button", seg).forEach((y) => y.classList.toggle("on", y === x)); });
        seg.appendChild(x); });
      g.appendChild(seg); pop.appendChild(g);
    }
    if (!seen.size) { const p = document.createElement("p"); p.className = "note"; p.textContent = plots.length ? "This figure has no style choices." : "The figure is being drawn."; pop.appendChild(p); }
    const n = document.createElement("p"); n.className = "pop-note"; n.textContent = "Plot settings in the top bar sets these on every figure of a kind."; pop.appendChild(n);
    place(pop, btn);
  }
  function controlsByKind() {
    const kinds = {};
    for (const [el, L] of live) { if (!el._fullLayout) continue;
      for (const c of allControls(el)) { const e = ((kinds[L.kind] = kinds[L.kind] || {})[c.title] = (kinds[L.kind] || {})[c.title] || { labels: [], group: c.group });
        for (const b of c.buttons) if (!e.labels.includes(String(b.label))) e.labels.push(String(b.label)); } }
    return kinds;
  }
  function openDrawer() { const d = $("#drawer"); d.hidden = false; d.setAttribute("aria-hidden", "false"); renderDrawer(); $("#drawer-palette").focus(); }
  function closeDrawer() { const d = $("#drawer"); d.hidden = true; d.setAttribute("aria-hidden", "true"); }
  function renderDrawer() {
    const pal = $("#drawer-palette");
    pal.innerHTML = Object.entries(COLORS.palettes).map(([k, p]) => `<option value="${k}">${p.label}</option>`).join(""); pal.value = prefs.palette;
    const kinds = controlsByKind(), scope = $("#drawer-scope"), prev = scope.value || "*";
    scope.innerHTML = "<option value='*'>Every kind of figure</option>" + Object.keys(kinds).sort().map((k) => `<option value="${k}">${k}</option>`).join("");
    scope.value = prev === "*" || kinds[prev] ? prev : "*";
    const host = $("#drawer-body"); host.innerHTML = "";
    const titles = {};
    for (const [k, byT] of Object.entries(kinds)) { if (scope.value !== "*" && k !== scope.value) continue;
      for (const [t, e] of Object.entries(byT)) { const x = (titles[t] = titles[t] || { labels: [], kinds: [] }); x.kinds.push(k); for (const l of e.labels) if (!x.labels.includes(l)) x.labels.push(l); } }
    if (!Object.keys(titles).length) { host.innerHTML = "<p class='note'>Open a page with figures: the list holds the choices of the figures drawn.</p>"; return; }
    for (const t of Object.keys(titles).sort()) {
      const g = document.createElement("div"); g.className = "drawer-group";
      g.innerHTML = `<div class="drawer-name"></div><div class="drawer-hint"></div>`;
      g.firstChild.textContent = t; g.children[1].textContent = scope.value === "*" ? titles[t].kinds.join(", ") : "";
      const seg = document.createElement("div"); seg.className = "seg";
      for (const l of titles[t].labels) { const b = document.createElement("button"); b.type = "button"; b.textContent = l;
        b.classList.toggle("on", titles[t].kinds.some((k) => ((mem.kind[k] || {})[t] || {}).label === l));
        b.addEventListener("click", () => applyToKinds(titles[t].kinds, t, l)); seg.appendChild(b); }
      g.appendChild(seg); host.appendChild(g);
    }
  }
  async function applyToKinds(kinds, title, label) {
    const t = tick();
    for (const k of kinds) (mem.kind[k] = mem.kind[k] || {})[title] = { label, t };
    saveMem();
    for (const [el, L] of live) { if (!el._fullLayout || !kinds.includes(L.kind)) continue;
      const c = allControls(el).find((x) => x.title === title); if (!c) continue;
      const i = c.buttons.findIndex((b) => String(b.label) === label); if (i >= 0) await runButton(el, c, i, false); }
    renderDrawer();
  }

  // ------------------------------------------------------------------ reading mode, theme, palette, grids
  function setMode(m) { prefs.mode = m; savePrefs(); root.dataset.mode = m; markTop(); rethemeAll(); }
  function setPalette(p) { prefs.palette = p; savePrefs(); root.dataset.palette = p; rethemeAll(); }
  function setRead(r) { prefs.read = r; savePrefs(); root.dataset.read = r ? "read" : "dash"; body.classList.toggle("read", r); markTop(); numberFigures(); afterLayout(); rethemeAll(); }
  async function setGrids(on) {
    prefs.grids = on; savePrefs(); markTop();
    for (const el of live.keys()) { if (!el._fullLayout) continue; const lay = {};
      for (const k of Object.keys(el._fullLayout)) { if (/^[xy]axis\d*$/.test(k)) lay[k + ".showgrid"] = on; if (/^scene\d*$/.test(k)) for (const a of ["xaxis", "yaxis", "zaxis"]) lay[`${k}.${a}.showgrid`] = on; }
      if (Object.keys(lay).length) await Plotly.relayout(el, lay); }
  }
  function markTop() {
    $$("[data-mode-toggle]").forEach((b) => { b.setAttribute("aria-pressed", prefs.mode === "dark"); b.title = prefs.mode === "dark" ? "Light theme" : "Dark theme"; });
    $$("[data-reading]").forEach((b) => { const on = (b.dataset.reading === "read") === prefs.read; b.classList.toggle("on", on); b.setAttribute("aria-checked", on); });
    $$("[data-grids-toggle]").forEach((b) => { b.setAttribute("aria-pressed", !prefs.grids); b.title = prefs.grids ? "Hide grids" : "Show grids"; b.setAttribute("aria-label", b.title); });
    $$("[data-qc-toggle]").forEach((b) => { b.setAttribute("aria-pressed", prefs.qc); b.classList.toggle("on", prefs.qc); });
  }
  function numberFigures() {
    const page = $(".page.active"); if (!page) return;
    let n = 0; const base = page.dataset.no || "";
    for (const c of $$(".card", page)) { const no = $(".fig-no", c); if (!no) continue;
      if (c.classList.contains("hidden-card") || !$(".plot", c) || getComputedStyle(c).display === "none") { no.textContent = ""; continue; }
      n++; no.textContent = `Figure ${base}.${n}`; }
  }

  // ------------------------------------------------------------------ routing
  function route() {
    const t0 = performance.now();
    let hash = decodeURIComponent((location.hash || "").slice(1));
    let id = hash, anchor = null;
    let target = hash && document.getElementById(hash);
    if (!document.getElementById("page-" + id)) {
      const page = target && target.closest && target.closest(".page");
      if (page) { id = page.id.slice(5); anchor = hash; }
      else if (META.files && META.files[id] && META.entry && META.entry !== id) { location.href = META.files[id]; return; }
      else id = META.entry || (document.getElementById("page-overview") ? "overview" : META.pages[0]);
    }
    const page = document.getElementById("page-" + id);
    if (page.dataset.qcPage && !prefs.qc) { location.hash = "#overview"; return; }
    window.__switch = { t0, first: null, page: id };
    $$(".page").forEach((p) => { const on = p === page; p.hidden = !on; p.classList.toggle("active", on); });
    $$(".menu a[data-page]").forEach((a) => { const on = a.dataset.page === id && (!a.dataset.anchor || a.dataset.anchor === anchor); a.toggleAttribute("aria-current", on); if (on) a.setAttribute("aria-current", "page"); });
    const uses = (page.dataset.uses || "").split(",").filter(Boolean);
    $$("[data-switch-wrap]").forEach((w) => w.classList.toggle("unused", !uses.includes(w.dataset.switchWrap === "type" || w.dataset.switchWrap === "attempt" ? w.dataset.switchWrap : "rec")));
    document.title = page.dataset.title + ": " + META.about;
    if (window.innerWidth < 900) body.classList.add("menu-collapsed");
    restoreLayout(page);
    applySwitches();
    if (anchor) { const a = document.getElementById(anchor); if (a) a.scrollIntoView(); } else window.scrollTo(0, 0);
    window.__lastRoute = performance.now() - t0;
    if (window.__shown === undefined) window.__shown = performance.now();
  }

  // ------------------------------------------------------------------ events
  document.addEventListener("click", async (ev) => {
    const t = ev.target;
    if (!t.closest(".popover") && !t.closest("[data-style]") && !t.closest("[data-card-menu]") && !t.closest("[data-layout-menu]") && !t.closest(".fold-btn")) closeMenus();
    const sw = t.closest("[data-switch] [data-value]");
    if (sw) { const id = sw.closest("[data-switch]").dataset.switch, v = sw.dataset.value;
      window.__switch = { t0: performance.now(), first: null, page: "switch" };
      if (id === "type") state.type = v; else if (id === "attempt") state.attempt = v; else state.rec = pickRecording(id, v);
      mem.sw = { rec: state.rec, type: state.type, attempt: state.attempt }; saveMem();
      await applySwitches(); return; }
    const cb = t.closest(".ctl-rows button[data-ci]");
    if (cb) { const el = $(".plot", cb.closest(".vcell")); await runButton(el, allControls(el)[+cb.dataset.ci], +cb.dataset.bi); return; }
    const vb = t.closest(".vbar button[data-view]");
    if (vb) { const card = vb.closest(".card"); card.dataset.view = vb.dataset.view; mem.card[card.dataset.card] = vb.dataset.view; saveMem();
      applyView(card); layoutPage(card.closest(".page")); drawShown(); return; }
    if (t.closest("[data-style]")) { openStyle(t.closest(".card"), t.closest("[data-style]")); return; }
    if (t.closest("[data-large]")) { openLarge(t.closest(".card")); return; }
    if (t.closest("[data-card-menu]")) { cardMenu(t.closest(".card"), t.closest("[data-card-menu]")); return; }
    if (t.closest(".large-close")) { closeLarge(); return; }
    if (t.closest("[data-unhide]")) { const page = t.closest(".page"), id = t.closest("[data-unhide]").dataset.unhide, lay = mem.layout[page.id] || {};
      lay.hidden = (lay.hidden || []).filter((x) => x !== id); mem.layout[page.id] = lay; saveMem(); restoreLayout(page); afterLayout(); return; }
    if (t.closest("[data-mode-toggle]")) { setMode(prefs.mode === "dark" ? "light" : "dark"); return; }
    if (t.closest("[data-reading]")) { setRead(t.closest("[data-reading]").dataset.reading === "read"); return; }
    if (t.closest("[data-qc-toggle]")) { setQC(!prefs.qc); return; }
    if (t.closest("[data-grids-toggle]")) { setGrids(!prefs.grids); return; }
    if (t.closest("[data-drawer-open]")) { openDrawer(); return; }
    if (t.closest("[data-drawer-close]")) { closeDrawer(); return; }
    if (t.closest("[data-layout-menu]")) { const btn = t.closest("[data-layout-menu]"); closeMenus();
      const pop = $("#layout-menu").content.firstElementChild.cloneNode(true);
      $$("[data-preset]", pop).forEach((b) => b.classList.toggle("on", mem.preset === b.dataset.preset)); place(pop, btn); return; }
    if (t.closest("[data-preset]")) { const b = t.closest("[data-preset]"); closeMenus(); preset(b.dataset.preset); toast("Layout: " + b.textContent.split(":")[0]); return; }
    if (t.closest("[data-layout-export]")) { closeMenus(); exportLayout(); return; }
    if (t.closest("[data-layout-import]")) { closeMenus(); $("#layout-file").click(); return; }
    if (t.closest("[data-layout-reset]")) { closeMenus(); mem.layout = {}; preset("dashboard"); $$(".page").forEach(restoreLayout); toast("Layout reset"); return; }
    if (t.closest("[data-menu-toggle]")) { body.classList.toggle("menu-collapsed"); afterLayout(); return; }
    const grp = t.closest(".menu-group > button");
    if (grp) { const open = grp.getAttribute("aria-expanded") !== "true"; grp.setAttribute("aria-expanded", open); grp.parentElement.classList.toggle("closed", !open); return; }
    if (t.closest("[data-copy-ini]")) { copyIni(t.closest("[data-copy-ini]")); return; }
    if (t.closest("[data-download-ini]")) { downloadIni(t.closest("[data-download-ini]")); return; }
    if (t.closest("[data-print]")) { printPage(); return; }
    const menuLink = t.closest(".menu a[data-page]");
    if (menuLink && window.innerWidth < 900) body.classList.add("menu-collapsed");
  });
  $("#layout-file").addEventListener("change", (ev) => { const f = ev.target.files[0]; if (f) importLayout(f); ev.target.value = ""; });
  $("#drawer-scope").addEventListener("change", renderDrawer);
  $("#drawer-palette").addEventListener("change", (ev) => setPalette(ev.target.value));
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") { closeMenus(); if (!$("#large").hidden) closeLarge(); if (!$("#drawer").hidden) closeDrawer(); }
    const g = ev.target.closest && ev.target.closest(".grip-drag");
    if (g && ev.altKey && (ev.key === "ArrowUp" || ev.key === "ArrowLeft")) { ev.preventDefault(); moveCard(g.closest(".card"), -1); }
    if (g && ev.altKey && (ev.key === "ArrowDown" || ev.key === "ArrowRight")) { ev.preventDefault(); moveCard(g.closest(".card"), 1); }
  });
  $(".menu").addEventListener("keydown", (ev) => {
    if (!["ArrowDown", "ArrowUp", "Home", "End"].includes(ev.key)) return;
    const links = $$(".menu a, .menu .menu-group > button").filter((a) => a.offsetParent !== null);
    const i = links.indexOf(document.activeElement);
    const j = ev.key === "ArrowDown" ? i + 1 : ev.key === "ArrowUp" ? i - 1 : ev.key === "Home" ? 0 : links.length - 1;
    links[Math.max(0, Math.min(links.length - 1, j))].focus(); ev.preventDefault();
  });
  window.addEventListener("hashchange", route);
  let resizeT = null;
  window.addEventListener("resize", () => { clearTimeout(resizeT); resizeT = setTimeout(() => { layoutPage($(".page.active")); foldAll(); }, 120); });

  // ------------------------------------------------------------------ the settings viewer, copy and download of the .ini
  /** A setting's value as the comparison with its default reads it (meg_qc.report.info._norm). */
  const settingValue = (v) => v.trim().replace(/\s*,\s*/g, ",").toLowerCase();
  /** Each setting marked changed when its value differs from its default (a row without one never is), and the
      counts of its section and of all; and each row's text the search reads (its section, key, value, default and
      description). Made here, from the row as it reads, so a conversion between file layouts, which rewrites the
      output_format row's value and nothing else (meg_qc.outputs.report_row), leaves them right. */
  function markChanged(host) {
    let total = 0;
    for (const sec of $$(".set-section", host)) {
      let n = 0;
      const name = $("h3 span", sec).textContent.slice(1, -1);
      for (const r of $$(".set-row", sec)) {
        const shown = $(".set-val", r).textContent, value = shown === "(empty)" ? "" : shown;
        const on = r.dataset.default !== undefined && settingValue(value) !== r.dataset.default;
        r.classList.toggle("changed", on); if (on) n++;
        r.dataset.text = (name + " " + r.textContent).toLowerCase();
      }
      const out = $(".set-n-changed", sec); if (out) out.textContent = n ? ", " + n + " changed" : "";
      total += n;
    }
    $$(".set-changed-total", host).forEach((t) => { t.textContent = String(total); });
  }
  for (const viewer of $$(".set-tools")) {
    const host = viewer.parentElement, search = $(".settings-search", viewer), only = $(".settings-changed", viewer), count = $(".settings-count", viewer);
    markChanged(host);
    if (search) search.addEventListener("input", () => {
      const q = search.value.trim().toLowerCase(); let n = 0;
      $$(".set-row", host).forEach((r) => { const on = !q || r.dataset.text.includes(q); r.hidden = !on; if (on) n++; });
      $$(".set-section", host).forEach((s) => { s.hidden = !$(".set-row:not([hidden])", s); });
      count.textContent = q ? `${n} settings match` : "";
    });
    if (only) only.addEventListener("change", () => host.classList.toggle("only-changed", only.checked));
  }
  /** The .ini as the calculation saved it, its output_format as the page's settings row says: a conversion between
      layouts changes that row (meg_qc.outputs.report_row), and the .ini follows it. */
  function iniText(btn) {
    const text = JSON.parse(document.getElementById(btn.dataset.src).textContent);
    const row = $$(".set-row").find((r) => { const k = $(".set-key", r); return k && k.textContent === "output_format"; });
    return row ? text.replace(/^([ \t]*output_format[ \t]*=[ \t]*).*$/m, (_m, head) => head + $(".set-val", row).textContent) : text;
  }
  function copyIni(btn) {
    const text = iniText(btn), done = () => { btn.textContent = "Copied"; setTimeout(() => { btn.textContent = "Copy the .ini"; }, 1600); };
    const fallback = () => { const ta = document.createElement("textarea"); ta.value = text; ta.style.position = "fixed"; ta.style.opacity = "0"; document.body.appendChild(ta); ta.select();
      try { document.execCommand("copy"); done(); } catch (e) { toast("Copying is blocked here: select the text in the file instead."); } ta.remove(); };
    if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(text).then(done, fallback); else fallback();
  }
  function downloadIni(btn) {
    const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([iniText(btn)], { type: "text/plain" })); a.download = btn.dataset.name;
    document.body.appendChild(a); a.click(); setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 500);
  }
  function toast(msg) { const t = $("#toast"); t.textContent = msg; t.hidden = false; clearTimeout(t._h); t._h = setTimeout(() => { t.hidden = true; }, 2600); }

  // ------------------------------------------------------------------ print: Read mode, every figure of the page drawn first
  async function printPage() {
    if (!prefs.read) setRead(true);
    await drawShown(); await new Promise((r) => setTimeout(r, 300)); window.print();
  }

  // ------------------------------------------------------------------ "How to read this": the explanations' parts, as text
  (function fillHelp() {
    const texts = JSON.parse($("#help-texts").textContent || "{}");
    for (const d of $$("details.figure-help")) { const parts = texts[d.dataset.explanation]; if (!parts) { d.remove(); continue; }
      for (const [h, t] of parts) { const h5 = document.createElement("h5"); h5.textContent = h; d.appendChild(h5); const p = document.createElement("p"); p.textContent = t; d.appendChild(p); } }
  })();

  // ------------------------------------------------------------------ start
  const topbar = $(".topbar");
  const setTop = () => root.style.setProperty("--topbar-h", topbar.offsetHeight + "px");
  if (typeof ResizeObserver !== "undefined") new ResizeObserver(setTop).observe(topbar);
  setTop();
  root.dataset.mode = prefs.mode; root.dataset.read = prefs.read ? "read" : "dash"; root.dataset.palette = prefs.palette;
  body.classList.toggle("read", prefs.read); body.classList.toggle("qc-off", !prefs.qc);
  for (const card of $$(".card")) { if (mem.card[card.dataset.card] && $(`.vbar button[data-view="${CSS.escape(mem.card[card.dataset.card])}"]`, card)) card.dataset.view = mem.card[card.dataset.card];
    if (card.dataset.view) applyView(card); }
  if (window.innerWidth < 900) body.classList.add("menu-collapsed");
  markTop();
  route();
  window.__api = { setMode, setRead, setQC, setGrids, setPalette, preset, live, specOf, allControls, runButton, prefs, mem, state, applySwitches,
    openDrawer, closeDrawer, openLarge, closeLarge, layoutPage, drawShown, foldAll, heightOf, route, effectiveType, queue: () => queue };
})();
