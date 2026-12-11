/* MEEGqc report: the page. Routing between the menu's entries, the top bar's switches (the recording by its task,
   run and the other entities that name it; the channel type, "MAG and GRAD" only when both exist; the GQI attempt),
   the QC switch, Dashboard and Read, light and dark, the palettes, Hide grids, the Plot settings drawer, the Style menu
   of each card, the layout (resizable, movable, hidden and opened-large cards, presets, saved and shared as a file),
   lazy drawing (a figure is parsed and drawn only when it is shown; 2-D figures before 3-D scenes), and the memory of
   every choice (localStorage, per report kind). Every figure's height is its card's, never measured from the figure.
   A row of choices that does not fit as buttons is one pick (a dropdown: the current choice whole, the previous
   and the next a click away, its list searched as one types), the same for every row; a hover label stays inside
   its card. */
(function () {
  "use strict";
  const M = window.MEEGQC, K = M.kinds, LAY = M.layout;
  const $ = (sel, root) => (root || document).querySelector(sel);
  const $$ = (sel, root) => Array.from((root || document).querySelectorAll(sel));
  const META = JSON.parse($("#report-meta").textContent);
  const COLORS = JSON.parse($("#report-colors").textContent);
  const root = document.documentElement, body = document.body;
  window.__draws = []; window.__ff = null; window.__errors = []; window.__switches = []; window.__follow = [];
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
    // numbers in plain digits (1,440, never 1.44e+3 or 1.44k), unless a figure asks for powers of ten (a log axis)
    const plain = { exponentformat: "none", separatethousands: true };
    const axis = Object.assign({ gridcolor: u.grid, linecolor: u.axis, zerolinecolor: u.grid, tickcolor: u.axis, title: { font: { color: u.fg2 } }, tickfont: { color: u.fg2 } }, plain);
    const bar = Object.assign({ outlinewidth: 0, tickfont: { color: u.fg2 }, title: { font: { color: u.fg2 } } }, plain);
    const scene = { backgroundcolor: "rgba(0,0,0,0)", gridcolor: u.grid, linecolor: u.axis, zerolinecolor: u.grid };
    return { layout: {
      font: { family: "Inter, system-ui, sans-serif", color: u.fg, size: 12 }, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
      colorway: Array.from({ length: 8 }, (_, i) => c.named["series." + i]),
      xaxis: axis, yaxis: axis, hoverlabel: { bgcolor: u.surface, bordercolor: u.border, font: { color: u.fg, family: "Inter, system-ui, sans-serif" } },
      legend: { font: { color: u.fg2 }, bgcolor: "rgba(0,0,0,0)", title: { font: { color: u.fg2 } } },
      coloraxis: { colorbar: bar },
      scene: { xaxis: scene, yaxis: scene, zaxis: scene }, polar: { bgcolor: "rgba(0,0,0,0)" },
      annotationdefaults: { font: { color: u.fg2 } },
    }, data: { heatmap: [{ colorbar: bar }], mesh3d: [{ colorbar: bar }], scatter: [{ marker: { colorbar: bar } }],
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
    else if (s.t === "dist") f = K.dist(s, st);
    else f = { data: s.data, layout: s.layout, controls: s.controls || [], qc: s.qc || {} };
    const data = M.resolve(f.data, c, ref);
    const layout = M.resolve(JSON.parse(JSON.stringify(f.layout || {})), c, ref);
    for (const tr of data) if (tr.field) { Object.assign(tr, fieldOf(tr.field, st, c)); delete tr.field; }
    LAY.keepView(layout, L0.view);
    if (s.t === "cem") for (const tr of data) if (tr.type === "heatmap" && Array.isArray(tr.customdata) && typeof tr.customdata[0] === "string")
      tr.customdata = tr.customdata.map((n) => new Array(tr.x.length).fill(n));
    layout.template = template(c);
    delete layout.height; delete layout.width; layout.autosize = true;
    // the mode bar in the theme's colors (never plotly's gray block on a light page)
    layout.modebar = { bgcolor: M.rgba(c.ui.surface2, 0.92), color: c.ui.muted, activecolor: c.ui.accent, orientation: "h" };
    // a 3-D scene starts under the mode bar, which never covers it
    if (s.three_d) layout.margin = Object.assign({}, layout.margin, { t: Math.max(36, (layout.margin || {}).t || 0) });
    if (!prefs.grids) gridsOff(layout);
    // the wheel zooms every figure, once the reader has clicked in it (zoomGate): until then the page scrolls over it
    const config = { displaylogo: false, responsive: false, modeBarButtonsToRemove: ["lasso2d", "select2d", "toImage"]
      .concat(s.frame3d ? ["resetCameraDefault3d", "resetCameraLastSave3d"] : []), scrollZoom: true };
    return { s, st, data, layout, config, controls: f.controls || [], qc: f.qc || s.qc || {}, keep: f.keep, regions: f.regions };
  }
  /** A field over a surface (the EEG head, a MEG helmet): its values at the sensors spread over the vertices with the
      weights held once on the page (M.field), each vertex colored by the color map the reader chose (reversed when
      asked), faded to the surface's own color beyond the sensors; the hover reads the field where it shows. */
  function fieldOf(f, st, c) {
    const v = M.field(f.weights, f.values), reach = M.dec(f.weights.reach);
    const scale = st.colormap && c.colors.colormaps[st.colormap] ? c.colors.colormaps[st.colormap] : M.scale(c, f.scale);
    const unit = f.unit ? " " + f.unit : "";
    return { vertexcolor: M.fieldColors(v, reach, scale, f.cmin, f.cmax, f.base, !!st.reverse),
      text: Array.from(v, (x, i) => (reach[i] >= 0.5 ? `${f.near} ${M.num(x)}${unit}` : f.far)) };
  }
  /** The fields of a drawn figure colored again (another color map, reversed or not). */
  async function repaintFields(el) {
    const L = live.get(el), c = ctx(), idx = [], colors = [];
    (L.s.data || []).forEach((t, i) => { if (t.field) { idx.push(i); colors.push(fieldOf(M.resolve(t.field, c, ref), L.st, c).vertexcolor); } });
    if (idx.length) await Plotly.restyle(el, { vertexcolor: colors }, idx);
  }
  /** The reader's turn and zoom kept through every redraw (LAY.keepView), as the reader leaves them (LAY.viewChange). */
  function rememberView(el, ev) {
    const L = live.get(el); if (!L || !ev) return;
    L.view = LAY.viewChange(L.view || {}, el.layout, ev);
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
    zoomGate(el);
    renderControls(el);
    await replay(el);
    await applySurface(el);
    applyQC(el);
    resetButton(el);
    channelTable(el);
    const t1 = performance.now();
    if (window.__ff === null) window.__ff = t1;
    if (window.__switch && window.__switch.first === null) window.__switch.first = t1;
    window.__draws.push({ id: el.dataset.spec, kind: L.kind, ms: Math.round(t1 - t0), at: Math.round(t1) });
    if (ro) ro.observe(el);
    await fitCamera(el);
    await fitTitles(el);
    flatTicks(el);   // the first draw's afterplot came before its hook
  }
  /** Resize a drawn figure to its element (its height the card's), in the draw queue, so a page that waits for the
      queue waits for the resize too; then its axis titles are fitted again. A window resize asks for every figure
      several times (the page laid out again, then each figure's box seen changing by the ResizeObserver), and
      plotly waits 100 ms in each resize before it draws: one at a time, the asks of a page of eight figures took
      five seconds, figures left at the old width's layout meanwhile (a color bar past its card). So the figures
      asked for before the queue reaches them are resized in one step (``LAY.gather``), all together (plotly's
      waits side by side), and a figure already at its element's size (within plotly's own 1 px) is left as it is. */
  const resize = LAY.gather((fn) => (queue = queue.then(fn).catch(fail)), async (asked) => {
    const shown = asked.filter((el) => el._fullLayout && isShown(el));
    for (const el of shown) { const h = heightOf(el) + "px"; if (el.style.height !== h) el.style.height = h; }
    const off = shown.filter((el) => Math.abs(el.clientWidth - el._fullLayout.width) > 1
      || Math.abs(el.clientHeight - el._fullLayout.height) > 1);
    for (const el of shown) { const L = live.get(el), cell = el.closest(".vcell");
      if (L && L.s.channel_table && cell) channelTable(el); }
    await Promise.all(off.map((el) => Plotly.Plots.resize(el)));
    for (const el of off) { await fitCamera(el); await fitTitles(el); }
  });
  /** An axis title longer than its axis is wrapped onto lines that fit it (a narrow card, a long title), fitted
      again on every resize and back on one line when it fits. */
  /** The axis titles broken into lines that fit their axis (as relayout updates; none when they fit). */
  function wrappedTitles(el) {
    const fl = el._fullLayout, upd = {};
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
    return upd;
  }
  async function fitTitles(el) {
    const fl = el._fullLayout; if (!fl || !fl._size) return;
    const upd = wrappedTitles(el), wrapped = Object.keys(upd).length > 0;
    // the margins clearTitles widened back to the figure's own, measured again from there
    const own = ((live.get(el) || {}).s || {}).layout, base = (own && own.margin) || {};
    for (const side of ["l", "b"]) if (typeof base[side] === "number" && el.layout.margin && el.layout.margin[side] !== base[side] && el._titleRoom) upd[`margin.${side}`] = base[side];
    el._titleRoom = false;
    if (Object.keys(upd).length) await Plotly.relayout(el, upd);
    // once more: a title broken into lines takes room from the other axis, whose title may then need lines too
    if (wrapped) { const again = wrappedTitles(el); if (Object.keys(again).length) await Plotly.relayout(el, again); }
    await clearTitles(el);
    await declutter(el);
    await clearLegend(el);
    placeTitles(el);
  }
  /** Each left or bottom axis title with what it is placed against: its text, the edge of its tick labels facing it
      (their left for a vertical title, their bottom for a horizontal one), the figure's box. */
  function titleParts(el) {
    const fl = el._fullLayout, out = [];
    if (!fl) return out;
    for (const name of Object.keys(fl).filter((n) => /^[xy]axis\d*$/.test(n))) {
      const ax = fl[name], node = ax && ax.visible && ax.title && ax.title.text && el.querySelector(`.g-${ax._id}title text`);
      if (!node || !(ax.side === "left" || ax.side === "bottom")) continue;
      const labels = Array.from(el.querySelectorAll(`.${ax._id}tick text`)).map((x) => x.getBoundingClientRect()).filter((r) => r.width);
      if (!labels.length) continue;
      const vertical = name[0] === "y", r = node.getBoundingClientRect(), f = el.getBoundingClientRect();
      out.push({ node, vertical, side: vertical ? "l" : "b", t: [r.left, r.top, r.right, r.bottom], fig: [f.left, f.top, f.right, f.bottom],
        edge: vertical ? Math.min(...labels.map((b) => b.left)) : Math.max(...labels.map((b) => b.bottom)) });
    }
    return out;
  }
  /** Room for every axis title beside its tick labels and inside its figure: plotly places a title of several lines,
      or a large one in a small figure, partly over the labels (a vertical title's second line is drawn toward them)
      or past the figure's edge, and its automargin does not count the extra lines. Where a title has less room than
      it needs the plot area is moved away from it (the left or bottom margin widened by what it lacks), again until
      it has it; then the titles are placed (placeTitles). */
  async function clearTitles(el) {
    for (let k = 0; k < 3; k++) {
      const fl = el._fullLayout, need = { l: 0, b: 0 };
      if (!fl || !fl.margin) return;
      for (const it of titleParts(el)) need[it.side] = Math.max(need[it.side], LAY.titleRoomLack(it.t, it.edge, it.fig, it.vertical, 4));
      const upd = {};
      for (const side of ["l", "b"]) if (need[side] > 0.5) upd[`margin.${side}`] = Math.ceil((fl.margin[side] || 0) + need[side]);
      if (!Object.keys(upd).length) break;
      el._titleRoom = true;
      await Plotly.relayout(el, upd);
    }
    placeTitles(el);
  }
  /** Every left or bottom axis title moved beside its tick labels (``LAY.titleShift``), drawn again by plotly at its
      own place after every redraw (so placed again on plotly_afterplot). */
  function placeTitles(el) {
    for (const it of titleParts(el)) {
      const d = LAY.titleShift(it.t, it.edge, it.fig, it.vertical, 4), g = it.node.parentNode;
      // and along the axis: a title longer than the plot area kept inside the figure
      const [ix, iy] = LAY.inside(it.t, it.fig, 2), dx = it.vertical ? d : ix, dy = it.vertical ? iy : d;
      if ((Math.abs(dx) < 0.5 && Math.abs(dy) < 0.5) || !g) continue;
      g.setAttribute("transform", `${g.getAttribute("transform") || ""} translate(${dx},${dy})`.trim());
    }
  }

  /** A legend outside the plot never over it: plotly can lay a legend out against the margins of the size before
      a resize (a legend that changed its number of rows lands on the plot, its lines and labels crossing). Laid
      out again until it is clear of the plot area; then, if needed, the plot area is moved away from it. */
  function legendOverlap(el) {
    const fl = el._fullLayout, lg = el.querySelector(".legend .bg");
    // only a legend lying across the figure above or under the plot (a vertical one beside it holds its own room)
    if (!fl || !fl._size || !lg || !fl.showlegend || fl.legend.orientation !== "h") return 0;
    const r0 = el.getBoundingClientRect(), r = lg.getBoundingClientRect(), s = fl._size;
    if (!r.height) return 0;
    const top = r.top - r0.top, bottom = r.bottom - r0.top, above = (fl.legend.y || 0) >= 1,
      below = (fl.legend.y || 0) <= 0 && fl.legend.yanchor !== "bottom";
    if (above && bottom > s.t + 1) return bottom - s.t;
    // under the plot: its top above the plot's bottom (also a legend pushed wholly inside the figure)
    if (below && top < s.t + s.h - 1) return -(s.t + s.h - top);
    return 0;
  }
  async function clearLegend(el) {
    for (let k = 0; k < 2 && legendOverlap(el); k++) await Plotly.relayout(el, { "legend.y": el._fullLayout.legend.y });
    const over = legendOverlap(el);
    if (!over) return;
    const m = el._fullLayout.margin;
    await Plotly.relayout(el, over > 0 ? { "margin.t": Math.ceil((m.t || 0) + over + 6) } : { "margin.b": Math.ceil((m.b || 0) - over + 6) });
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
  /** A figure's threshold labels (annotations marked ``inside``: "noisy above", "flat below", "drifting above") kept
      inside its plot at every width and value: each on the side of its line it prefers when it fits there, else on the
      other side, else centered on the line and moved inside (LAY.labelSide); labels that would meet one another on
      rows of their own, upward from the plot's foot (LAY.labelRows). Laid out again after every draw; a relayout only
      when a label moves. */
  function placeThresholds(el) {
    const fl = el._fullLayout, anns = (el.layout && el.layout.annotations) || [];
    if (!fl || !fl._size || !anns.some((a) => a.inside)) return;
    const s = fl._size, width = new Map();
    for (const g of el.querySelectorAll(".infolayer .annotation")) { const r = g.getBoundingClientRect(); if (r.width) width.set(+g.getAttribute("data-index"), r.width); }
    const placed = [];
    anns.forEach((a, i) => {
      const xa = fl[(a.xref || "x").replace("x", "xaxis")];
      if (!a.inside || a.visible === false || !width.has(i) || !xa || !xa.l2p) return;
      const x = xa._offset + xa.l2p(+a.x), w = width.get(i);
      const [anchor, shift] = LAY.labelSide(x, w, s.l, s.l + s.w, a.prefers || a.xanchor, Math.abs(a.gap || 4));
      const left = x + shift - (anchor === "left" ? 0 : anchor === "right" ? w : w / 2);
      placed.push({ i, a, anchor, shift: Math.round(shift), span: [left, left + w] });
    });
    const rows = LAY.labelRows(placed.map((p) => p.span)), upd = {};
    placed.forEach((p, k) => {
      const ys = 16 * rows[k];
      if (p.a.xanchor === p.anchor && Math.round(p.a.xshift || 0) === p.shift && (p.a.yshift || 0) === ys) return;
      Object.assign(upd, { [`annotations[${p.i}].xanchor`]: p.anchor, [`annotations[${p.i}].xshift`]: p.shift, [`annotations[${p.i}].yshift`]: ys });
    });
    if (Object.keys(upd).length) Plotly.relayout(el, upd).catch(fail);
  }
  /** A figure's numeric x axes (``s.flat_ticks``: the multi-dataset report's own figures) keep their tick labels
      level and apart at every width and zoom: where plotly would slant them, or they would meet, they stand level and
      a longer step (LAY.nextStep) draws fewer, never fewer than two, and two that still meet (or one left where
      plotly hid the other past the figure's edge) are written in the report's compact form (``exponentformat:
      "power"``, as its spectra's axes); never a smaller font. Another width or zoom starts again from plotly's own
      ticks. An axis whose spec sets its own angle or step is left as it is. The width is the figure's and a range
      counts only when the reader zoomed (the plot's width, and an automatic range, move with the margins the labels
      take), and each width and zoom gets at most FLAT_RUNS relayouts. */
  const FLAT_RUNS = 8, FLAT_SET = ["tickmode", "tick0", "dtick", "exponentformat"];
  function flatTicks(el) {
    const L = live.get(el), fl = el._fullLayout;
    if (!L || !L.s || !L.s.flat_ticks || !fl || !fl._size) return;
    const own = L.s.layout || {}, upd = {};
    const axes = Object.keys(fl).filter((k) => /^xaxis\d*$/.test(k) && fl[k] && fl[k].type === "linear" &&
      (own[k] || {}).tickangle === undefined && (own[k] || {}).dtick === undefined);
    if (!axes.length) return;
    // the width, and the range the reader zoomed to (an automatic range moves with the margins the labels take)
    const key = Math.round(fl.width) + "|" + axes.map((k) => (fl[k].autorange ? "auto" : fl[k].range.map((v) => (+v).toPrecision(6)).join(","))).join(";");
    const F = L.flat || {}, mine = axes.some((k) => fl[k].tickangle === 0);
    if (F.key !== key || (F.set && !mine)) {
      // another width or zoom: plotly's own ticks again (a figure drawn anew has them already)
      L.flat = { key, runs: 0, set: false };
      if (F.key !== undefined && F.set && mine) {
        for (const k of axes) for (const a of FLAT_SET) upd[`${k}.${a}`] = null;
        L.flat.runs = 1;
        Plotly.relayout(el, upd).catch(fail);
        return;
      }
    }
    if (L.flat.runs >= FLAT_RUNS) return;
    for (const k of axes) {
      const ax = fl[k], d = +ax.dtick, t0 = +ax.tick0 || 0;
      const texts = el.querySelectorAll(`.xaxislayer-above .${ax._id}tick text`);
      const boxes = Array.from(texts).map((t) => t.getBoundingClientRect()).filter((b) => b.width).sort((a, b) => a.left - b.left);
      const slanted = ax.tickangle !== 0 && ((ax._tickAngles || {})[ax._id + "tick"] || 0) !== 0;
      // a label plotly hid (past the figure's edge) leaving one: the compact form, at the step before when a longer
      // one left it
      if (boxes.length < 2 && texts.length >= 2 && ax.exponentformat !== "power") {
        upd[`${k}.exponentformat`] = "power";
        if ((L.flat.prev || {})[k]) upd[`${k}.dtick`] = L.flat.prev[k];
        continue;
      }
      if (!slanted && !boxes.some((b, i) => i && b.left < boxes[i - 1].right + 6)) continue;
      upd[`${k}.tickangle`] = 0;
      if (!(d > 0)) continue;
      const step = LAY.nextStep(d);
      if (LAY.tickCount(ax.range[0], ax.range[1], t0, step) >= 2) {
        Object.assign(upd, { [`${k}.tickmode`]: "linear", [`${k}.tick0`]: t0, [`${k}.dtick`]: step });
        (L.flat.prev = L.flat.prev || {})[k] = d;
      }
      else if (ax.exponentformat !== "power") upd[`${k}.exponentformat`] = "power";
    }
    if (Object.keys(upd).length) { L.flat.runs += 1; L.flat.set = true; Plotly.relayout(el, upd).catch(fail); }
  }
  // ------------------------------------------------------------------ an EEG head in 3-D: its camera, its QC marks
  /** A figure with a frame (``s.frame3d``, meg_qc.report.figures.scene3d.frame) has its camera set at the nearest
      distance at which the drawn head stays whole turned to any side (``LAY.fitDistance``), for the figure's own size
      (drawn, resized, opened large) and the height the reader has tilted it to, from the reader's direction; then its
      QC marks are faced to it. */
  async function fitCamera(el) {
    const L = live.get(el), f = L && L.s.frame3d, fl = el._fullLayout;
    if (!f || !fl || !fl._size || !fl._size.h) return;
    const part = L.surfaceShown === false && f.alone ? f.alone : { outline: f.outline, center: [0, 0, 0] };
    const cam = el.layout.scene.camera, e = cam.eye, c0 = cam.center || { x: 0, y: 0, z: 0 };
    const rel = [e.x - c0.x, e.y - c0.y, e.z - c0.z], r = Math.hypot(...rel);
    L.fitted = LAY.fitDistance(M.dec(ref(part.outline.$ref)), rel, f.fov, f.fill, fl._size.w / fl._size.h, f.turn_step);
    const d = L.fitted * (L.zoom || 1), [cx, cy, cz] = part.center;
    const moved = Math.abs(c0.x - cx) + Math.abs(c0.y - cy) + Math.abs(c0.z - cz) > 1e-6;
    if (r > 0 && (Math.abs(r - d) > d * 0.005 || moved)) {
      L.fitting = true;
      try { await Plotly.relayout(el, { "scene.camera.eye": { x: cx + rel[0] * d / r, y: cy + rel[1] * d / r, z: cz + rel[2] * d / r },
        "scene.camera.center": { x: cx, y: cy, z: cz } }); }
      finally { L.fitting = false; }
    }
    drawMarks(el, cameraOf(el));
  }
  /** The camera back where the figure opened: its first direction, its fitted distance, the reader's zoom forgotten. */
  async function resetCamera(el) {
    const L = live.get(el); if (!L || !el._fullLayout) return;
    const cam = L.s.layout.scene.camera;
    L.zoom = 1; if (L.view) delete L.view.scene;
    L.fitting = true;
    try { await Plotly.relayout(el, { "scene.camera.eye": Object.assign({}, cam.eye), "scene.camera.up": Object.assign({}, cam.up),
      "scene.camera.center": Object.assign({}, cam.center), "scene.dragmode": el.layout.scene.dragmode || "turntable" }); }
    finally { L.fitting = false; }
    await fitCamera(el);
  }
  /** A 3-D map's reset button: in the scene's top left corner, in the room the scene leaves above itself for the
      mode bar, so it is never over what is drawn; in the theme's colors (report.css ``.reset3d``). */
  function resetButton(el) {
    if (!live.get(el).s.frame3d || el.parentElement.querySelector(":scope > .reset3d")) return;
    const b = document.createElement("button"); b.type = "button"; b.className = "reset3d";
    b.title = "Reset the view: turn and zoom back where they started"; b.setAttribute("aria-label", "Reset the view");
    b.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 12a8 8 0 1 0 2.3-5.6"/><path d="M4 4v4h4"/><circle cx="12" cy="12" r="1.6" fill="currentColor"/></svg>';
    b.addEventListener("click", () => { resetCamera(el).catch(fail); });
    el.parentElement.insertBefore(b, el);
  }
  /** Which traces of a 3-D map show (the spec's ``surface`` roles): from its Color choice (the measure on the surface,
      on the sensors, or on both) and whether its surface is shown; the surface hidden, the sensors carry the measure
      and the Color choice offers only that. The camera fitted again to what is drawn when the surface comes or goes. */
  async function applySurface(el) {
    const L = live.get(el), roles = L && L.s.surface; if (!roles || !el._fullLayout) return;
    const ctl = allControls(el), color = ctl.find((c) => c.surface === "color"), shown = ctl.find((c) => c.surface === "shown");
    const on = !shown || shown.cur === 0, vis = LAY.surfaceVisible(color ? color.cur : 0, on);
    const idx = Object.keys(roles).map((k) => roles[k]);
    await Plotly.restyle(el, { visible: Object.keys(roles).map((k) => vis[k]) }, idx);
    if (color) color.buttons.forEach((b, i) => { b.off = !on && i !== 1;
      b.why = shown ? `With the ${shown.title.toLowerCase()} hidden, the ${String(color.buttons[1].label).toLowerCase()} carry the measure.` : ""; });
    const was = L.surfaceShown; L.surfaceShown = on;
    if (was !== undefined && was !== on) await fitCamera(el);
  }

  // ------------------------------------------------------------------ channel names beside the sensors (M6)
  /** Each name's anchor on the figure (px from its top left), its order (nearest first) and whether it is written at
      all (a 3-D sensor facing away is not); and the area names stay inside (the plot, or the 3-D scene). */
  /** Points of a 3-D map on the figure (px from its top left) as the camera ``cam`` shows them (``at``: x y z after
      each other, m), each with its depth and whether it faces the camera (``normal``: each point's outward direction;
      none: away from the scene's middle); and the scene's box. */
  function scenePoints(el, at, normal, cam) {
    const fl = el._fullLayout, s = fl._size, f = live.get(el).s.frame3d, d = fl.scene.domain;
    const box = [s.l + s.w * d.x[0], s.t + s.h * (1 - d.y[1]), s.l + s.w * d.x[1], s.t + s.h * (1 - d.y[0])];
    const W = box[2] - box[0], H = box[3] - box[1];
    const p = LAY.project(at, f.mid, f.unit, cam, f.fov, W / H), eye = [0, 1, 2].map((a) => f.mid[a] + [cam.eye.x, cam.eye.y, cam.eye.z][a] * f.unit);
    const out = (i, a) => (normal ? normal[3 * i + a] : at[3 * i + a] - f.mid[a]);
    return { area: box, pts: p.map((q, i) => ({ x: box[0] + (q.x + 1) / 2 * W, y: box[1] + (1 - q.y) / 2 * H, depth: q.depth,
      seen: q.front && [0, 1, 2].reduce((acc, a) => acc + out(i, a) * (eye[a] - at[3 * i + a]), 0) > 0 })) };
  }
  function namePoints(el, n) {
    const fl = el._fullLayout, s = fl._size;
    if (n.at) return scenePoints(el, M.dec(n.at), M.dec(n.normal), cameraOf(el));
    const xa = fl.xaxis, ya = fl.yaxis, xs = M.dec(n.x), ys = M.dec(n.y);
    return { area: [s.l, s.t, s.l + s.w, s.t + s.h],
      pts: Array.from(xs, (x, i) => ({ x: xa._offset + xa.l2p(x), y: ya._offset + ya.l2p(ys[i]), depth: i, seen: true })) };
  }
  /** The names written over a figure when its Names choice is Shown (a halo of the plot's color under each, beside its
      sensor), nearest first, each just under its sensor or, where a QC mark is drawn there, beside the mark (a mark
      never covers a name); one that would overlap a name already written or a mark, or leave the figure, left out; and
      a line under the figure saying how many are written (BIDS Manager's corner note). Again on every turn, zoom, size
      and QC switch. */
  function applyNames(el) {
    const L = live.get(el), n = L && L.s && L.s.names, cell = el.closest(".vcell");
    if (!n || !cell) return;
    const ctl = (L.all || allControls(el)).find((c) => c.names);
    let layer = cell.querySelector(":scope > .names-layer"), note = cell.querySelector(":scope > .names-note");
    if (!ctl || ctl.cur !== 1 || !el._fullLayout || !el._fullLayout._size) { if (layer) layer.remove(); if (note) note.remove(); return; }
    if (!layer) { layer = document.createElement("div"); layer.className = "names-layer"; layer.setAttribute("aria-hidden", "true"); el.parentElement.insertBefore(layer, el.nextSibling); }
    Object.assign(layer.style, { left: el.offsetLeft + "px", top: el.offsetTop + "px", width: el.offsetWidth + "px", height: el.offsetHeight + "px" });
    const { area, pts } = namePoints(el, n), order = pts.map((_p, i) => i).filter((i) => pts[i].seen).sort((a, b) => pts[a].depth - pts[b].depth);
    const size = nameSizes(layer, n.text), marks = markBoxes(el), reach = marks.length ? marks[0][2] - marks[0][0] : 0;
    const choices = order.map((i) => { const [w, h] = size[i]; return LAY.nameChoices(pts[i].x, pts[i].y, w, h, reach / 2); });
    const at = new Map(LAY.placeAround(choices, area, marks).map(([k, b]) => [order[k], b]));
    // each name moved by a transform, the others hidden: during a turn the names are moved, never made again
    layer._spans.forEach((sp, i) => { const b = at.get(i); sp.classList.toggle("off", !b); if (b) sp.style.transform = `translate(${b[0]}px,${b[1]}px)`; });
    if (!note) { note = document.createElement("p"); note.className = "note names-note"; cell.appendChild(note); }
    const all = order.length, where = n.at ? " of the sensors facing you" : "", them = marks.length ? "a name or a QC mark" : "a name";
    const text = at.size === all ? `Every name written (${all}${where}).`
      : `${at.size} of the ${all} names${where} written: the others would overlap ${them} or leave the figure; ${n.at ? "zoom in or turn the map" : "zoom in"} to read them.`;
    if (note.textContent !== text) note.textContent = text;
  }
  /** The boxes of a figure's QC marks as the reader sees them (none with QC off): a 3-D map's marks drawn over its
      scene (:func:`markPoints`), a 2-D figure's QC traces' markers (their size and line, the halo's the widest); each
      [left, top, right, bottom] in the figure's pixels. */
  function markBoxes(el) {
    const L = live.get(el), fl = el._fullLayout;
    if (!prefs.qc || !L || !fl) return [];
    if (L.s.marks3d) { const r = MARK.r + MARK.width / 2 + MARK.halo; return markPoints(el, cameraOf(el)).map((p) => [p.x - r, p.y - r, p.x + r, p.y + r]); }
    const out = [];
    for (const i of (L.qc && L.qc.traces) || []) {
      const tr = el._fullData && el._fullData[i];
      if (!tr || tr.visible !== true || !tr.marker || !tr.x) continue;
      const xa = fl[(tr.xaxis || "x").replace("x", "xaxis")], ya = fl[(tr.yaxis || "y").replace("y", "yaxis")];
      if (!xa || !ya || !xa.l2p) continue;
      const r = (+tr.marker.size || 0) / 2 + ((tr.marker.line && +tr.marker.line.width) || 0) / 2;
      for (let k = 0; k < tr.x.length; k++) {
        const x = xa._offset + xa.l2p(+tr.x[k]), y = ya._offset + ya.l2p(+tr.y[k]);
        if (Number.isFinite(x) && Number.isFinite(y)) out.push([x - r, y - r, x + r, y + r]);
      }
    }
    // the widest marks first: the names' reach is the largest a mark takes
    return out.sort((a, b) => (b[2] - b[0]) - (a[2] - a[0]));
  }
  /** A names layer's spans, one per name, made and measured once (their text never changes): each one's size, to the
      fraction of a pixel (offsetWidth and offsetHeight round: two names 13.125 px apart overlapped by a fraction). */
  function nameSizes(layer, texts) {
    if (!layer._spans || layer._spans.length !== texts.length) {
      layer.textContent = "";
      layer._spans = texts.map((tx) => { const sp = document.createElement("span"); sp.className = "chname"; sp.textContent = tx; layer.appendChild(sp); return sp; });
      layer._size = null;
    }
    if (!layer._size || !layer._size.some((s) => s[0] > 0)) layer._size = layer._spans.map((sp) => { const r = sp.getBoundingClientRect(); return [r.width, r.height]; });
    return layer._size;
  }

  // ------------------------------------------------------------------ the wheel zooms a figure once clicked in (R5)
  // Until the reader clicks in a figure the wheel scrolls the page over it (the figure never takes it), and a hint in
  // the theme says how to zoom: shown when the pointer comes onto the figure, a moment, and again when the wheel is
  // turned over it. A click in it lets the wheel zoom it (plotly's own wheel zoom, 2-D and 3-D) until the pointer
  // leaves it or Esc is pressed; meanwhile its outline is the accent.
  const ZOOM_HINT = "Click to zoom with the scroll wheel", ZOOM_ON = "Scroll to zoom; Esc or leaving the figure stops it";
  /** A figure the wheel can zoom: a 3-D scene, or an axis that is not fixed. */
  const zoomable = (el) => { const fl = el._fullLayout || {};
    return Object.keys(fl).some((k) => /^scene\d*$/.test(k) || (/^[xy]axis\d*$/.test(k) && fl[k] && fl[k].fixedrange === false)); };
  function zoomGate(el) {
    if (el.dataset.zoomGate || !zoomable(el)) return;
    el.dataset.zoomGate = "1";
    // in the capture phase: the wheel of a figure not clicked in is stopped before plotly's own listeners (it is never
    // prevented, so the page scrolls), and the hint says how to zoom
    el.addEventListener("wheel", (ev) => { if (el.classList.contains("zoom-on")) { sceneZoomed(el); return; } ev.stopPropagation(); zoomHint(el, ZOOM_HINT); },
      { capture: true, passive: true });
    el.addEventListener("pointerdown", (ev) => { if (!ev.target.closest(".modebar")) setZoom(el, true); }, true);
    el.addEventListener("pointerenter", () => { if (!el.classList.contains("zoom-on")) zoomHint(el, ZOOM_HINT); });
    // a drag in a 2-D figure lays plotly's cover over the page: the pointer has not left the figure
    el.addEventListener("pointerleave", (ev) => { if (!ev.buttons && !(ev.relatedTarget && ev.relatedTarget.closest && ev.relatedTarget.closest(".dragcover"))) setZoom(el, false); });
  }
  /** A 3-D scene zoomed by the wheel: plotly reports the camera before its camera has zoomed (its own wheel listener
      runs first), so, a frame later, its scene is asked again the way a release of the mouse asks it (plotly's own
      listener): the figure's camera is the one shown, and the names, the marks and the reader's view follow it. */
  function sceneZoomed(el) {
    const canvas = el._fullLayout && el._fullLayout.scene && el.querySelector(".gl-container canvas");
    if (canvas) requestAnimationFrame(() => canvas.dispatchEvent(new MouseEvent("mouseup")));
  }
  function setZoom(el, on) {
    if (el.classList.contains("zoom-on") === on) return;
    el.classList.toggle("zoom-on", on);
    zoomHint(el, on ? ZOOM_ON : null);
  }
  /** The hint over a figure (``text``; null: hidden), in the theme, for a moment. */
  function zoomHint(el, text) {
    const cell = el.parentElement; if (!cell) return;
    let hint = cell.querySelector(":scope > .zoom-hint");
    if (!text) { if (hint) hint.hidden = true; return; }
    if (!hint) { hint = document.createElement("div"); hint.className = "zoom-hint"; hint.setAttribute("role", "status"); cell.insertBefore(hint, el.nextSibling); }
    hint.textContent = text; hint.hidden = false;
    hint.style.left = el.offsetLeft + el.offsetWidth / 2 + "px"; hint.style.top = el.offsetTop + 8 + "px";
    clearTimeout(hint._t); hint._t = setTimeout(() => { hint.hidden = true; }, 2600);
  }

  // ------------------------------------------------------------------ download a figure as an image (R8)
  // The figure as the reader sees it (its view, its choices, the names and the fit written over it, the theme), its
  // card's title above it, as PNG at the screen's resolution, twice and four times it, or as SVG (2-D figures), named
  // by the dataset, the recording, the figure and its view. plotly draws the figure (Plotly.toImage, its public API);
  // what the page writes over it is drawn on the image here, at the same places.
  const QUALITIES = [["png", 1, "PNG at screen resolution"], ["png", 2, "PNG at twice the resolution"],
    ["png", 4, "PNG at four times the resolution"], ["svg", 1, "SVG (vector, for print)"]];
  function openDownload(card, btn) {
    const plots = $$(".plot", card).filter((el) => live.has(el) && el._fullLayout && isShown(el));
    const pop = popover(btn, "menu-pop dl-pop", "Download");
    const tables = plots.length ? [] : $$("table", card).filter(isShown);
    const title = document.createElement("div"); title.className = "pop-title";
    title.textContent = plots.length || !tables.length ? "Download the figure" : "Download the table"; pop.appendChild(title);
    plots.forEach((el, k) => {
      if (plots.length > 1) { const t = document.createElement("div"); t.className = "pop-sub"; t.textContent = figureLabel(el) || `Figure ${k + 1}`; pop.appendChild(t); }
      for (const [fmt, scale, label] of QUALITIES) {
        if (fmt === "svg" && live.get(el).s.three_d) continue;
        const b = document.createElement("button"); b.type = "button"; b.setAttribute("role", "menuitem"); b.textContent = label;
        b.addEventListener("click", () => { closeMenus(); saveImage(el, fmt, scale).catch((e) => { fail(e); toast("The image could not be made: " + (e && e.message || e)); }); });
        pop.appendChild(b);
      }
    });
    tables.forEach((tb, k) => {
      const b = document.createElement("button"); b.type = "button"; b.setAttribute("role", "menuitem");
      b.textContent = tables.length > 1 ? `Table ${k + 1} as CSV (text)` : "The table as CSV (text)";
      b.addEventListener("click", () => { closeMenus(); saveTable(card, tb); });
      pop.appendChild(b);
    });
    if (!plots.length && !tables.length) { const n = document.createElement("p"); n.className = "note"; n.textContent = noFigure(card, "nothing to download"); pop.appendChild(n); }
    const n = document.createElement("p"); n.className = "pop-note";
    n.textContent = plots.length ? "As you see it now: its view, its choices, the names and marks written over it, in this theme." + (plots.some((el) => live.get(el).s.three_d) ? " A 3-D figure only as PNG." : "")
      : tables.length ? "This choice shows a table, not a figure: its rows as they are shown." : "Choose a view or a recording that shows a figure to download it.";
    pop.appendChild(n);
    place(pop, btn);
  }
  /** Why a card's menu has no figure to act on (``what``: what is missing, "nothing to download"): a figure shown and
      not drawn yet is being drawn; else the card's choice shows no figure (a table, a text, or no values). */
  function noFigure(card, what) {
    return $$(".plot", card).some(isShown) ? "The figure is being drawn: open this menu again in a moment." : `This choice shows no figure: ${what}.`;
  }
  /** A table a card shows, saved as CSV: its header and rows as their text, every cell quoted. */
  function saveTable(card, tb) {
    const q = (s) => '"' + String(s).trim().replace(/\s+/g, " ").replace(/"/g, '""') + '"';
    const rows = Array.from(tb.rows).map((tr) => Array.from(tr.cells).map((c) => q(c.textContent)).join(","));
    const blob = new Blob([rows.join("\r\n") + "\r\n"], { type: "text/csv" });
    const name = [(META.names || {}).dataset, recWord(), card.dataset.card].filter(Boolean).join("_").replace(/[^A-Za-z0-9.+-]+/g, "_");
    offerFile(blob, name.replace(/_+/g, "_") + ".csv");
  }
  /** The recording a file is named by: the recording shown (a dataset report: the task shown, or all tasks). */
  const recWord = () => META.kind === "dataset" ? (state.rec === "all" ? "all-tasks" : "task-" + state.rec) : state.rec;
  /** What a figure of a card is when the card shows several (its key's label: MAG, GRAD). */
  const figureLabel = (el) => { const k = el.closest(".key"), lab = k && $(":scope > .key-label", k); return lab && $(".keys.both", el.closest(".card")) ? lab.textContent.trim() : ""; };
  /** The image's file name: the dataset, the recording (or the task), the figure and its view, its label, the quality. */
  function imageName(el, fmt, scale) {
    const card = el.closest(".card"), vplot = el.closest(".vplot"), names = META.names || {};
    const key = el.closest(".key"), rec = recWord();
    const what = [names.dataset, rec, card.dataset.card, vplot && vplot.dataset.v, figureLabel(el) || (key && key.dataset.type),
      fmt === "png" && scale > 1 ? scale + "x" : ""];
    return what.filter(Boolean).join("_").replace(/[^A-Za-z0-9.+-]+/g, "_").replace(/_+/g, "_") + "." + fmt;
  }
  async function saveImage(el, fmt, scale) {
    const blob = fmt === "svg" ? await svgImage(el) : await pngImage(el, scale);
    return offerFile(blob, imageName(el, fmt, scale));
  }
  /** A file the page made, offered to the reader as a download (recorded in window.__saved for the checks). */
  function offerFile(blob, name) {
    const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = name;
    document.body.appendChild(a); a.click(); setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1500);
    window.__saved = (window.__saved || []).concat([{ name: a.download, size: blob.size, type: blob.type }]);
    return a.download;
  }
  /** What the page writes over a figure, in the figure's pixels: the names ([text, x, y, width, height]), the fit
      line ([x1, y1, x2, y2, color, the clip box]) and a 3-D map's QC marks when shown ([circle or rect, x, y, r,
      color, width]). */
  function overlays(el) {
    const cell = el.closest(".vcell"), at = el.getBoundingClientRect(), out = { names: [], lines: [], marks: [] };
    const marks = cell.querySelector(":scope > .marks-layer");
    if (marks && getComputedStyle(marks).display !== "none") for (const m of marks.firstChild.children) {
      const round = m.tagName === "circle", r = +(m.getAttribute(round ? "r" : "width")) / (round ? 1 : 2);
      out.marks.push([m.tagName, round ? +m.getAttribute("cx") : +m.getAttribute("x") + r, round ? +m.getAttribute("cy") : +m.getAttribute("y") + r,
        r, m.getAttribute("stroke"), +m.getAttribute("stroke-width")]);
    }
    for (const sp of $$(":scope > .names-layer .chname:not(.off)", cell)) { const r = sp.getBoundingClientRect(); out.names.push([sp.textContent, r.left - at.left, r.top - at.top, r.width, r.height]); }
    const fit = cell.querySelector(":scope > .fit-layer"), s = el._fullLayout._size;
    if (fit) { const l = fit.firstChild; out.lines.push([+l.getAttribute("x1"), +l.getAttribute("y1"), +l.getAttribute("x2"), +l.getAttribute("y2"), l.getAttribute("stroke"), [s.l, s.t, s.w, s.h]]); }
    return out;
  }
  const TITLE_H = 34;
  function imageTitle(el) { const card = el.closest(".card"); return [($(".card-title", card).firstChild || {}).textContent || "", figureLabel(el)].filter(Boolean).join(": "); }
  async function pngImage(el, scale) {
    const w = el._fullLayout.width, h = el._fullLayout.height, c = ctx();
    const url = await Plotly.toImage(el, { format: "png", width: w, height: h, scale });
    const img = await new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = no; i.src = url; });
    const cv = document.createElement("canvas"); cv.width = Math.round(w * scale); cv.height = Math.round((h + TITLE_H) * scale);
    const g = cv.getContext("2d"); g.scale(scale, scale);
    g.fillStyle = c.ui.surface; g.fillRect(0, 0, w, h + TITLE_H);
    g.fillStyle = c.ui.fg; g.font = "600 14px Inter, system-ui, sans-serif"; g.textBaseline = "middle"; g.fillText(imageTitle(el), 10, TITLE_H / 2, w - 20);
    g.drawImage(img, 0, TITLE_H, w, h);
    g.translate(0, TITLE_H);
    const o = overlays(el);
    for (const [x1, y1, x2, y2, color, [cx, cy, cw, ch]] of o.lines) {
      g.save(); g.beginPath(); g.rect(cx, cy, cw, ch); g.clip(); g.strokeStyle = color; g.lineWidth = 2.4; g.setLineDash([2, 4]); g.lineCap = "round";
      g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke(); g.restore();
    }
    for (const [kind, x, y, r, color, width] of o.marks) {
      g.beginPath(); if (kind === "circle") g.arc(x, y, r, 0, 2 * Math.PI); else g.rect(x - r, y - r, 2 * r, 2 * r);
      g.strokeStyle = color; g.lineWidth = width; g.setLineDash([]); g.stroke();
    }
    g.font = "10.5px Inter, system-ui, sans-serif"; g.textBaseline = "top";
    for (const [text, x, y, bw, bh] of o.names) {
      g.fillStyle = M.rgba(c.ui.plot, 0.68); g.fillRect(x, y, bw, bh); g.fillStyle = c.ui.fg; g.fillText(text, x + 2, y + (bh - 13) / 2);
    }
    return await new Promise((ok) => cv.toBlob(ok, "image/png"));
  }
  async function svgImage(el) {
    const w = el._fullLayout.width, h = el._fullLayout.height, c = ctx();
    const url = await Plotly.toImage(el, { format: "svg", width: w, height: h });
    const text = decodeURIComponent(url.slice(url.indexOf(",") + 1));
    const inner = new DOMParser().parseFromString(text, "image/svg+xml").documentElement;
    const svg = svgEl("svg", { xmlns: SVG_NS, width: w, height: h + TITLE_H, viewBox: `0 0 ${w} ${h + TITLE_H}` });
    svg.appendChild(svgEl("rect", { x: 0, y: 0, width: w, height: h + TITLE_H, fill: c.ui.surface }));
    const title = svgEl("text", { x: 10, y: TITLE_H / 2, "dominant-baseline": "middle", fill: c.ui.fg, "font-family": "Inter, system-ui, sans-serif", "font-size": 14, "font-weight": 600 });
    title.textContent = imageTitle(el); svg.appendChild(title);
    inner.setAttribute("y", TITLE_H); svg.appendChild(document.importNode(inner, true));
    const g = svgEl("g", { transform: `translate(0,${TITLE_H})` }), o = overlays(el);
    for (const [x1, y1, x2, y2, color, [cx, cy, cw, ch]] of o.lines) {
      const clip = svgEl("clipPath", { id: "fit-clip" }); clip.appendChild(svgEl("rect", { x: cx, y: cy, width: cw, height: ch })); g.appendChild(clip);
      g.appendChild(svgEl("line", { x1, y1, x2, y2, stroke: color, "stroke-width": 2.4, "stroke-dasharray": "2 4", "stroke-linecap": "round", "clip-path": "url(#fit-clip)" }));
    }
    for (const [kind, x, y, r, color, width] of o.marks) {
      g.appendChild(kind === "circle" ? svgEl("circle", { cx: x, cy: y, r, fill: "none", stroke: color, "stroke-width": width })
        : svgEl("rect", { x: x - r, y: y - r, width: 2 * r, height: 2 * r, rx: 1, fill: "none", stroke: color, "stroke-width": width }));
    }
    for (const [text, x, y, bw, bh] of o.names) {
      g.appendChild(svgEl("rect", { x, y, width: bw, height: bh, rx: 3, fill: c.ui.plot, "fill-opacity": 0.68 }));
      const t = svgEl("text", { x: x + 2, y: y + bh / 2, "dominant-baseline": "middle", fill: c.ui.fg, "font-family": "Inter, system-ui, sans-serif", "font-size": 10.5 });
      t.textContent = text; g.appendChild(t);
    }
    svg.appendChild(g);
    return new Blob([new XMLSerializer().serializeToString(svg)], { type: "image/svg+xml" });
  }

  // ------------------------------------------------------------------ hover labels: whole inside their card
  // plotly keeps a label inside the plot only when it fits on one side of the point: a wide one (a channel's name,
  // kind, area and value) beside a point in the middle of a narrow card crossed the card's edge. Every label drawn
  // (a point's, or the box of a unified hover) is moved back inside its card, again each time plotly draws it (a
  // watch while the pointer is on the figure).
  const hoverWatch = new WeakMap();
  function keepHoverInside(el) {
    const r = (el.closest(".card") || el).getBoundingClientRect(), panel = [r.left, r.top, r.right, r.bottom];
    // measured every time (plotly fills and moves a label's parts after placing it), moved only when outside: the
    // move itself is a change the watch sees, and the label is then inside
    for (const g of el.querySelectorAll("g.hovertext, .hoverlayer > g.legend")) {
      const b = g.getBoundingClientRect();
      if (!b.width) continue;
      const [dx, dy] = LAY.inside([b.left, b.top, b.right, b.bottom], panel, 4);
      const tr = g.getAttribute("transform") || "", m = /translate\(\s*([-\d.e]+)[\s,]+([-\d.e]+)\s*\)/.exec(tr);
      if ((dx || dy) && m) g.setAttribute("transform", tr.replace(m[0], `translate(${+m[1] + dx},${+m[2] + dy})`));
    }
  }
  function watchHover(el) {
    keepHoverInside(el);
    requestAnimationFrame(() => keepHoverInside(el));
    if (hoverWatch.has(el) || typeof MutationObserver === "undefined") return;
    const watch = new MutationObserver(() => keepHoverInside(el));
    watch.observe(el, { childList: true, subtree: true, characterData: true, attributes: true,
      attributeFilter: ["transform", "x", "y", "d"] });
    hoverWatch.set(el, watch);
  }
  function unwatchHover(el) { const watch = hoverWatch.get(el); if (watch) { watch.disconnect(); hoverWatch.delete(el); } }
  /** A figure's hover labels taken away, and its hover forgotten as plotly forgets it when the pointer leaves the plot
      area. plotly does not when the pointer leaves over a label (its hover layer has no mouseout), and its next redraw
      (a resize, a theme) draws that hover again where its point no longer is: over an axis title (3.3c5). */
  function forgetHover(el) {
    unwatchHover(el);
    if (el._fullLayout) { el._fullLayout._hoversubplot = null; Plotly.Fx.unhover(el); }
  }

  /** A 3-D map's camera as the reader sees it: during a turn the one the turn's event carries (plotly writes the
      figure's own camera only when the drag ends), else the figure's. */
  function cameraOf(el) {
    const L = live.get(el);
    return (L && L.liveCam) || (el.layout.scene && el.layout.scene.camera);
  }
  /** What is drawn over a figure (the names, a 3-D map's QC marks) following a zoom, a pan or a turn while it is made:
      once an animation frame, from the camera the event carries. */
  function follow(el, ev) {
    const L = live.get(el); if (!L) return;
    const cam = ev && ev["scene.camera"];
    if (cam) L.liveCam = cam;
    if (L.frame) return;
    L.frame = requestAnimationFrame(() => {
      const t0 = performance.now();
      L.frame = 0; applyNames(el); drawMarks(el, cameraOf(el));
      window.__follow.push(performance.now() - t0);   // what the overlays cost a frame (the page's checks read it)
      if (window.__follow.length > 400) window.__follow.shift();
    });
  }
  // A 3-D map's QC marks are drawn over its scene by the page (meg_qc.report.figures.scene3d.flag_marks), projected
  // with the camera the reader sees on every frame of a turn: a mark in the scene moved by a restyle during the drag
  // stopped the turn (plotly draws a scene again from its own camera), and a restyle after it was a second drawing
  // of the scene (R4). Only the marks of sensors facing the reader are drawn; QC off hides them (data-qc).
  /** The QC marks of a 3-D map drawn over it as the camera ``cam`` shows them: each its ring or square in its flag's
      color with a bright halo around it (the sensor's own color left to show inside), its channel and flag named. */
  const MARK = { r: 5, width: 2.2, halo: 2.2 };
  const markShape = (square, x, y, r) => (square ? svgEl("rect", { x: x - r, y: y - r, width: 2 * r, height: 2 * r, rx: 1 })
    : svgEl("circle", { cx: x, cy: y, r }));
  function drawMarks(el, cam) {
    const L = live.get(el), marks = L && L.s.marks3d, cell = el.parentElement;
    if (!marks || !marks.length || !el._fullLayout || !cam) return;
    // the layer an HTML element (QC off hides it as every QC element, and a check of what is shown sees it hidden)
    let layer = cell.querySelector(":scope > .marks-layer");
    if (!layer) {
      layer = document.createElement("div"); layer.className = "marks-layer"; layer.setAttribute("aria-hidden", "true"); layer.dataset.qc = "1";
      layer.appendChild(svgEl("svg", {})); cell.insertBefore(layer, el.nextSibling);
    }
    Object.assign(layer.style, { left: el.offsetLeft + "px", top: el.offsetTop + "px", width: el.offsetWidth + "px", height: el.offsetHeight + "px" });
    const svg = layer.firstChild;
    svg.setAttribute("viewBox", `0 0 ${el.offsetWidth} ${el.offsetHeight}`);
    svg.textContent = "";
    const c = ctx(), halo = M.token(c, "@u:halo");
    for (const p of markPoints(el, cam)) {
      const color = M.token(c, p.color);
      for (const [stroke, width, r] of [[halo, MARK.halo, MARK.r + (MARK.width + MARK.halo) / 2 - 0.2], [color, MARK.width, MARK.r]]) {
        const shape = markShape(p.square, p.x, p.y, r);
        for (const [a, v] of Object.entries({ fill: "none", stroke, "stroke-width": width })) shape.setAttribute(a, v);
        if (stroke === color) shape.dataset.name = p.name;
        svg.appendChild(shape);
      }
    }
  }
  /** A 3-D map's QC marks as the camera ``cam`` shows them: those whose sensor faces the reader and lies inside the
      scene (a mark of a sensor turned away, or beyond the scene's edge when zoomed in, is not drawn), each its place,
      shape, color and words. */
  function markPoints(el, cam) {
    const L = live.get(el), out = [];
    if (!L || !L.s.marks3d || !el._fullLayout || !cam) return out;
    for (const m of L.s.marks3d) {
      const { pts, area } = scenePoints(el, M.dec(m.at), M.dec(m.normal), cam);
      pts.forEach((q, k) => {
        if (q.seen && q.x >= area[0] && q.x <= area[2] && q.y >= area[1] && q.y <= area[3])
          out.push({ x: q.x, y: q.y, square: m.shape === "square", color: m.color, name: `${m.names[k]}: ${m.label}` });
      });
    }
    return out;
  }
  function hook(el, L) {
    el.on("plotly_afterplot", () => { placeTitles(el); placeThresholds(el); flatTicks(el); applyNames(el); drawFit(el); if (L.s.frame3d) drawMarks(el, cameraOf(el)); });
    // the drag ended: the figure holds the camera again
    el.on("plotly_relayout", () => { L.liveCam = null; });
    if (L.s.names || L.s.marks3d) el.on("plotly_relayouting", (ev) => follow(el, ev));
    if (L.s.names) el.on("plotly_relayout", () => follow(el));
    // the map turned by the reader: fitted again for its new height (a turn keeps the distance), its QC marks faced
    // to the new camera; a zoom is the reader's and is kept
    if (L.s.frame3d) el.on("plotly_relayout", (ev) => {
      if (L.fitting || !ev || !Object.keys(ev).some((k) => k.startsWith("scene.camera"))) return;
      const cam = el.layout.scene.camera, e = cam.eye, c = cam.center || { x: 0, y: 0, z: 0 };
      const r = Math.hypot(e.x - c.x, e.y - c.y, e.z - c.z), was = (L.fitted || r) * (L.zoom || 1);
      if (Math.abs(r - was) < was * 0.005) { fitCamera(el).catch(fail); return; }
      // a zoom: the reader's, kept from now on (a fit for a new size or tilt keeps it)
      if (L.fitted) L.zoom = r / L.fitted;
      drawMarks(el, cam);
    });
    el.on("plotly_relayout", (ev) => rememberView(el, ev));
    el.on("plotly_hover", () => watchHover(el));
    el.on("plotly_unhover", () => unwatchHover(el));
    el.onmouseleave = () => { if (!el._dragging) forgetHover(el); };   // a drag (a zoom box) is plotly's to end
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
      // the fit of the channel under the pointer; the chosen channel's (the table beside the plot) otherwise
      el.on("plotly_hover", (ev) => { const p = ev.points && ev.points[0]; if (p) showFit(el, p.data.meta || p.data.name); });
      el.on("plotly_unhover", () => showFit(el, L.chosen));
    }
  }
  /** A channel's own fit shown over the figure (none: hidden). Drawn over it, never into it: a hover that redrew the
      figure (a plotly restyle of 107 lines, about 75 ms) for every channel the pointer crossed froze the page (R6). */
  function showFit(el, name) {
    const L = live.get(el);
    if (L.fitShown === (name || null)) return;
    L.fitShown = name || null;
    drawFit(el);
  }
  /** The fit shown (``L.fitShown``) as a dotted line over the figure: a straight line in log-log axes, from the fit
      range's first frequency to its last, clipped to the plot area; again after every redraw (a zoom, a resize). */
  function drawFit(el) {
    const L = live.get(el), fits = L && L.s.channel_fits, cell = el.closest(".vcell");
    if (!fits || !cell) return;
    let layer = cell.querySelector(":scope > .fit-layer");
    const f = L.fitShown && fits.fits[L.fitShown], fl = el._fullLayout;
    if (!f || !fl || !fl._size) { if (layer) layer.remove(); return; }
    if (!layer) { layer = svgEl("svg", { class: "fit-layer", "aria-hidden": "true" }); layer.appendChild(svgEl("line", {})); el.parentElement.insertBefore(layer, el.nextSibling); }
    Object.assign(layer.style, { left: el.offsetLeft + "px", top: el.offsetTop + "px", width: el.offsetWidth + "px", height: el.offsetHeight + "px" });
    const xs = M.dec(fits.x), xa = fl.xaxis, ya = fl.yaxis, s = fl._size, at = (x) => Math.pow(10, f[1] - f[0] * Math.log10(x));
    const [x0, x1] = [xs[0], xs[xs.length - 1]], c = ctx();
    layer.setAttribute("viewBox", `0 0 ${el.offsetWidth} ${el.offsetHeight}`);
    layer.style.clipPath = `inset(${s.t}px ${el.offsetWidth - s.l - s.w}px ${el.offsetHeight - s.t - s.h}px ${s.l}px)`;
    const line = layer.firstChild;
    for (const [k, v] of Object.entries({ x1: xa._offset + xa.c2p(x0), y1: ya._offset + ya.c2p(at(x0)), x2: xa._offset + xa.c2p(x1),
      y2: ya._offset + ya.c2p(at(x1)), stroke: c.named["line.fit"], "stroke-width": 2.4, "stroke-dasharray": "2 4", "stroke-linecap": "round" })) line.setAttribute(k, v);
    layer.dataset.name = L.fitShown;
  }
  const SVG_NS = "http://www.w3.org/2000/svg";
  function svgEl(tag, attrs) { const e = document.createElementNS(SVG_NS, tag); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); return e; }
  /** The table beside an aperiodic fit (S2): every channel's exponent and R squared, sorted by a click on a header (a
      second click the other way), a click on a row showing that channel's spectrum bold and its fit (again: none). */
  function channelTable(el) {
    const L = live.get(el), t = L && L.s.channel_table, cell = el.closest(".vcell");
    if (!t || !cell) return;
    let box = cell.querySelector(":scope > .ch-table");
    if (!box) {
      box = document.createElement("div"); box.className = "ch-table";
      box.innerHTML = '<div class="table-wrap"><table class="t"><thead><tr></tr></thead><tbody></tbody></table></div><p class="note table-count"></p>';
      cell.appendChild(box); cell.classList.add("with-table");
      const ex = M.dec(t.exponent), r2 = M.dec(t.r2);
      L.tableRows = t.names.map((n, i) => ({ n, a: t.areas[i], e: ex[i], r: r2[i] }));
      L.tableSort = L.tableSort || ["n", 1];
      const head = $("thead tr", box);
      for (const [k, label, num] of [["n", "Channel", false], ["e", "Exponent", true], ["r", "R\u00b2", true]]) {
        const th = document.createElement("th"); if (num) th.className = "num";
        const b = document.createElement("button"); b.type = "button"; b.className = "sort"; b.dataset.k = k; b.textContent = label;
        b.addEventListener("click", () => { const [k0, d0] = L.tableSort; L.tableSort = [k, k0 === k ? -d0 : (k === "n" ? 1 : -1)]; fillTable(el); });
        th.appendChild(b); head.appendChild(th);
      }
      $("tbody", box).addEventListener("click", (ev) => { const tr = ev.target.closest("tr[data-name]"); if (tr) chooseChannel(el, tr.dataset.name).catch(fail); });
      $(".table-count", box).textContent = `${t.names.length} channels; a click on a row shows its spectrum and its fit.`;
    }
    placeTable(el, cell, box);
    box.style.maxHeight = el.style.height;
    fillTable(el);
    if (L.chosen) { const name = L.chosen; L.chosen = null; chooseChannel(el, name).catch(fail); }
  }
  /** The channel table beside its figure while both fit, the figure at no less than its own least width (the spec's
      ``size.min``) and the table at its own (LAY.sideBySide), else under it: a fixed 640 px let a 1024 px page squeeze
      the aperiodic plot to 300 px beside the table. */
  function placeTable(el, cell, box) {
    const L = live.get(el), min = ((L.s.size || {}).min || [480])[0];
    const was = box.style.width;
    box.style.width = "max-content";
    const own = box.offsetWidth;
    box.style.width = was;
    cell.classList.toggle("stack", !LAY.sideBySide(cell.clientWidth, min, own, 14));
  }
  function fillTable(el) {
    const L = live.get(el), box = el.closest(".vcell").querySelector(":scope > .ch-table"), [k, d] = L.tableSort;
    const rows = L.tableRows.slice().sort((p, q) => {
      const a = p[k], b = q[k];
      if (k === "n") return d * String(a).localeCompare(String(b), "en", { numeric: true });
      if (!Number.isFinite(a)) return 1; if (!Number.isFinite(b)) return -1;
      return d * (a - b);
    });
    $$("thead button.sort", box).forEach((b) => { const th = b.parentElement; th.setAttribute("aria-sort", b.dataset.k === k ? (d > 0 ? "ascending" : "descending") : "none"); });
    $("tbody", box).innerHTML = rows.map((r) => `<tr data-name="${r.n.replace(/"/g, "&quot;")}"${r.n === L.chosen ? ' class="on"' : ""}><td>${r.n.replace(/</g, "&lt;")}</td>`
      + `<td class="num">${fixed(r.e, 3)}</td><td class="num">${fixed(r.r, 2)}</td></tr>`).join("");
  }
  // a column of numbers to the same decimals (as BIDS Manager's table: the exponent to 3, R squared to 2)
  const fixed = (v, d) => (Number.isFinite(v) ? v.toFixed(d) : "n/a");
  /** A channel chosen in the table (again: none): its line drawn bold in its own color, the others faint, its fit
      shown. Only the line chosen before and the one chosen now are restyled (their color and width: no new data). */
  async function chooseChannel(el, name) {
    const L = live.get(el), before = L.chosen;
    L.chosen = before === name ? null : name;
    const lines = [before, L.chosen].filter(Boolean).map((n) => el.data.findIndex((tr) => tr.meta === n)).filter((i) => i >= 0);
    const c = ctx(), color = (i) => M.token(c, el.data[i].meta === L.chosen ? L.s.data[i].line.color.replace(/\/[0-9.]+$/, "") : L.s.data[i].line.color);
    if (lines.length) await Plotly.restyle(el, { "line.color": lines.map(color), "line.width": lines.map((i) => (el.data[i].meta === L.chosen ? 2.6 : 0.8)) }, lines);
    showFit(el, L.chosen);
    fillTable(el);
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
    await applySurface(el);
    applyQC(el);
    channelTable(el);
    await fitCamera(el);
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
    const axes = Object.keys(L).filter((k) => /^[xy]axis\d*$/.test(k) && L[k].visible !== false);
    if (axes.length) out.push({ title: "Axis text size", group: "style", active: 2, buttons: TICK.map((t, k) => {
      const p = {}; for (const a of axes) { p[a + ".tickfont.size"] = t; p[a + ".title.font.size"] = t + 2; }
      return { label: String(k + 1), method: "relayout", args: [p] };
    }) });
    // a 3-D scene's rotation is chosen in the figure itself (plotly's own buttons), never here
    return out;
  }
  /** A figure's Color map choice, and beside it whether the map runs the other way (Reverse). */
  function expand(c, el, L) {
    if (!("colormap" in c)) return [c];
    const names = Object.keys(COLORS.colormaps), first = (ctx().pal.scales || {}).topo || "Red-Blue";
    const target = c.colormap;
    const map = { title: "Color map", group: "style", active: Math.max(0, names.indexOf(L.st.colormap || first)), buttons: names.map((n) => (target === "boxes"
      ? { label: n, rebuild: { colormap: n } }
      : { label: n, method: "restyle", args: [{ colorscale: [COLORS.colormaps[n]] }, target], also: { colormap: n } })) };
    const rev = { title: "Reverse", group: "style", active: L.st.reverse ? 1 : 0, buttons: [false, true].map((on) => (target === "boxes"
      ? { label: on ? "Yes" : "No", rebuild: { reverse: on } }
      : { label: on ? "Yes" : "No", method: "restyle", args: [{ reversescale: on }, target], also: { reverse: on } })) };
    return [map, rev];
  }
  function allControls(el) {
    const L = live.get(el);
    if (!L.all) {
      const own = (L.controls || []).flatMap((c) => expand(c, el, L)).map((c) => Object.assign({ group: "view" }, c));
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
      if (b.also) { Object.assign(L.st, b.also); await repaintFields(el); }
    }
    c.cur = i;
    if (c.surface) await applySurface(el);
    if (c.names) applyNames(el);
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
    syncPicks(cell);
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
  /** With QC off, a card showing a view of what the thresholds flag shows its first other view (and its own
      choice again with QC on). */
  function qcViews() {
    for (const card of $$(".card")) {
      const cur = $(`.vbar button[data-view="${CSS.escape(card.dataset.view || "")}"]`, card);
      if (!prefs.qc && cur && cur.dataset.qc) {
        const other = $(".vbar button:not([data-qc])", card);
        if (other) { card.dataset.qcView = card.dataset.view; card.dataset.view = other.dataset.view; applyView(card); }
      } else if (prefs.qc && card.dataset.qcView) {
        card.dataset.view = card.dataset.qcView; card.removeAttribute("data-qc-view"); applyView(card);
      }
    }
  }
  function setQC(on) {
    prefs.qc = on; savePrefs();
    body.classList.toggle("qc-off", !on);
    qcViews();
    $$("[data-qc-toggle]").forEach((b) => { b.setAttribute("aria-pressed", on); b.classList.toggle("on", on); });
    // a 3-D map's names move beside its marks (or back) with the switch: its marks are drawn over it, never restyled
    for (const [el, L] of live) if (!L.pending) { applyQC(el); applyNames(el); }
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
  /** The recording whose channel types the type switch offers: the one the switches chose, or on a page that shows no
      recording's figures in a report comparing datasets (``all_types``: the multi-dataset report) every type. */
  const typesOf = () => (META.all_types && !state.usesRec ? Object.assign({}, recOf(state.rec), { types: META.all_types }) : recOf(state.rec));
  function effectiveType() {
    const r = typesOf(), types = r.types || [];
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
    const r = typesOf(), et = effectiveType();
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
    syncPicks($(".switches"));
  }
  /** A card's key, or a page's alert, is shown when its recording, channel type and GQI attempt are those the switches
      chose (with MAG and GRAD: a key of both when the card has one, else each type's). */
  function fits(k, et, hasBoth) {
    const t = k.dataset.type;
    const typeOk = !t || (et === "both" ? (hasBoth ? t === "both" : (t === "mag" || t === "grad")) : t === et);
    return (!k.dataset.rec || k.dataset.rec === state.rec) && typeOk && (!k.dataset.attempt || k.dataset.attempt === state.attempt);
  }
  function applySwitches() {
    const et = effectiveType();
    for (const a of $$(".alerts > .alert")) a.hidden = !fits(a, et, false);
    for (const box of $$(".keys")) {
      const keys = $$(":scope > .key", box);
      const hasBoth = keys.some((k) => k.dataset.type === "both" && (!k.dataset.rec || k.dataset.rec === state.rec));
      let shown = 0;
      for (const k of keys) {
        const ok = fits(k, et, hasBoth);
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
  /** A card's view (and, for a card whose figures can show more than one value, its value: the key's views of it are
      named "<view>.<value>", the first value's plain), its buttons marked and its title saying the value shown. */
  function applyView(card) {
    const base = card.dataset.view, value = card.dataset.figvalue || "", view = value ? `${base}.${value}` : base;
    $$(".vbar button[data-view]", card).forEach((b) => { const on = b.dataset.view === base; b.classList.toggle("on", on); b.setAttribute("aria-checked", on); });
    $$(".vbar button[data-figvalue]", card).forEach((b) => { const on = b.dataset.figvalue === value; b.classList.toggle("on", on); b.setAttribute("aria-checked", on);
      if (on && b.dataset.title) $(".card-title", card).firstChild.textContent = b.dataset.title; });
    $$(".vbar", card).forEach(syncPicks);
    for (const key of $$(".key", card)) {
      const plots = $$(":scope > .vplot", key);
      const has = plots.some((p) => p.dataset.v === view), hasBase = plots.some((p) => p.dataset.v === base);
      plots.forEach((p, i) => { p.hidden = has ? p.dataset.v !== view : hasBase ? p.dataset.v !== base : i !== 0; });
    }
  }

  // ------------------------------------------------------------------ the layout: spans from what the figures need, resize, move, hide, large
  const GAP = 16, GAP_KEYS = 14;   // between the grid's columns; between two keys side by side (report.css .keys.both)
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
  /** The width a card needs for its tables to show every column without scrolling sideways (0 without a table):
      ``one``, its widest table's narrowest width (its columns at their longest word or number) with the frame's
      border; ``side``, where two keys stand side by side (MAG and GRAD), all its tables side by side (else 0). */
  function tableNeed(card) {
    let one = 0, sum = 0, n = 0;
    for (const t of $$(".keys > .key:not([hidden]) .table-wrap > table", card)) {
      if (!t.offsetParent) continue;
      const w0 = t.style.width; t.style.width = "1px";
      const w = t.offsetWidth + 2; one = Math.max(one, w); sum += w; n++;
      t.style.width = w0;
    }
    const side = n > 1 && $(".keys.both", card) ? sum + GAP_KEYS * (n - 1) + LAY.CARD_PAD : 0;
    return { one: one ? one + LAY.CARD_PAD : 0, side };
  }
  function layoutPage(page) {
    if (!page) return;
    const lay = mem.layout[page.id] || {};
    for (const grid of $$(".grid", page)) {
      const gridW = grid.clientWidth || page.clientWidth || 1200;
      const placed = [];
      for (const card of $$(":scope > .card", grid)) {
        if (card.classList.contains("is-large")) continue;
        const built = LAY.WIDTH[card.dataset.w] || 12;
        const want = (lay.span || {})[card.dataset.card] || LAY.presetSpan(mem.preset, built, !!$(".plot", card));
        const mins = shownMins(card), need = tableNeed(card);
        // tables side by side when the widest card holds them, else one under the other
        const table = need.side && need.side <= LAY.spanWidth(LAY.COLUMNS, gridW, GAP) ? need.side : need.one;
        let span = prefs.read ? 12 : LAY.cardSpan(want, mins, gridW, GAP).span;
        while (span < LAY.COLUMNS && table > LAY.spanWidth(span, gridW, GAP)) span++;
        placed.push({ card, mins, span, side: need.side, shown: getComputedStyle(card).display !== "none" });
      }
      // a card that wraps or stands alone fills its row: never an empty part of a row beside a card
      LAY.fillRows(placed.filter((p) => p.shown));
      for (const p of placed) {
        p.card.style.setProperty("--span", p.span);
        const room = LAY.spanWidth(p.span, gridW, GAP) + 0.5;
        const stack = LAY.needSide(p.mins) > room || p.side > room;
        const both = $(".keys.both", p.card);
        if (both) both.classList.toggle("stack", stack);
        for (const v of $$(".vplot.multi", p.card).filter((x) => !x.hidden)) { v.style.setProperty("--n", v.dataset.n); v.classList.toggle("stack", stack); }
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

  // ------------------------------------------------------------------ the pick: a row of choices that does not fit as buttons
  // One dropdown for every row (the top bar's switches, a figure's controls, the view bar): more choices than
  // LAY.MAX_BUTTONS, or a row that would wrap past its lines (one in the top bar, two in a card) or holds a button
  // wider than its panel. The row's own buttons stay the choices (hidden), so choosing here is their click. The
  // page writes a pick for a switch with too many choices (meg_qc/report/page.py, pick_html); this makes the same.
  function foldAll(scope) {
    for (const seg of $$(".vbar .seg, .ctl-row .seg, .switch-wrap .seg", scope || document)) foldOne(seg);
  }
  const choicesOf = (seg) => $$(":scope > button", seg);
  const pickSeg = (pick) => $(":scope > .seg", pick.parentElement);
  function foldOne(seg) {
    const host = seg.parentElement; if (!host || !host.offsetParent) return;
    const buttons = choicesOf(seg);
    let pick = $(":scope > .pick", host), fold = buttons.length > LAY.MAX_BUTTONS;
    if (!fold) {
      seg.classList.remove("folded"); if (pick) pick.hidden = true;
      // the room a row can take: its panel's (the top bar's switches, a figure's cell, the card), not the row's own
      const top = host.closest(".switches");
      const panel = top || host.closest(".vcell") || host.closest(".card") || host;
      const label = host.querySelector(":scope > .ctl-label, :scope > .switch-label");
      const avail = panel.clientWidth - (label ? label.offsetWidth + 8 : 0) - 4;
      const widest = Math.max(0, ...buttons.map((b) => b.scrollWidth + 22));
      fold = LAY.asPick(buttons.length, seg.offsetHeight, 32, widest, avail, top ? 1 : 2);
    }
    if (!fold) return;
    if (!pick) pick = makePick(host, seg);
    seg.classList.add("folded"); pick.hidden = false; syncPick(pick);
  }
  function makePick(host, seg) {
    const name = seg.getAttribute("aria-label") || "Choice", pick = document.createElement("div");
    pick.className = "pick";
    for (const [cls, step] of [["pick-step", -1], ["pick-btn", 0], ["pick-step", 1]]) {
      const b = document.createElement("button"); b.type = "button"; b.className = cls;
      if (step) { b.dataset.step = step; b.setAttribute("aria-label", (step < 0 ? "Previous: " : "Next: ") + name); b.title = step < 0 ? "Previous" : "Next"; }
      else { b.setAttribute("aria-haspopup", "listbox"); b.setAttribute("aria-expanded", "false"); }
      pick.appendChild(b);
    }
    host.insertBefore(pick, seg.nextSibling);
    return pick;
  }
  const availOf = (buttons) => buttons.map((b) => !b.classList.contains("off"));
  const currentOf = (buttons) => buttons.findIndex((b) => b.classList.contains("on"));
  function syncPick(pick) {
    const seg = pickSeg(pick); if (!seg) return;
    const buttons = choicesOf(seg), cur = currentOf(buttons), btn = $(".pick-btn", pick);
    btn.textContent = cur >= 0 ? buttons[cur].textContent : buttons.length ? buttons[0].textContent : "";
    btn.setAttribute("aria-label", `${seg.getAttribute("aria-label") || "Choice"}: ${btn.textContent}. Choose another`);
    for (const s of $$(".pick-step", pick)) s.disabled = LAY.pickStep(availOf(buttons), cur, +s.dataset.step) < 0;
  }
  function syncPicks(scope) { if (scope) for (const pick of $$(".pick", scope)) syncPick(pick); }
  function stepPick(pick, dir) {
    const buttons = choicesOf(pickSeg(pick)), i = LAY.pickStep(availOf(buttons), currentOf(buttons), dir);
    if (i >= 0) buttons[i].click();
  }
  function openPick(pick) {
    const seg = pickSeg(pick), buttons = choicesOf(seg), btn = $(".pick-btn", pick), name = seg.getAttribute("aria-label") || "Choice";
    const pop = popover(btn, "pick-pop", name), labels = buttons.map((b) => b.textContent);
    const search = buttons.length >= LAY.SEARCH_FROM ? document.createElement("input") : null;
    if (search) { search.type = "search"; search.className = "pick-search"; search.placeholder = `Search ${buttons.length} choices`;
      search.setAttribute("aria-label", "Search: " + name); search.setAttribute("aria-controls", "pick-list"); pop.appendChild(search); }
    const list = document.createElement("div"); list.className = "pick-list"; list.id = "pick-list"; list.setAttribute("role", "listbox"); list.setAttribute("aria-label", name);
    const opts = buttons.map((b, i) => { const x = document.createElement("button"); x.type = "button"; x.className = "pick-opt"; x.id = "pick-opt-" + i;
      x.setAttribute("role", "option"); x.textContent = b.textContent; x.dataset.i = i; x.tabIndex = -1;
      x.classList.toggle("on", b.classList.contains("on")); x.setAttribute("aria-selected", b.classList.contains("on"));
      if (b.classList.contains("off")) { x.classList.add("off"); x.title = b.title; }
      list.appendChild(x); return x; });
    pop.appendChild(list);
    const none = document.createElement("p"); none.className = "pick-none"; none.textContent = "No choice matches."; none.hidden = true; pop.appendChild(none);
    let shown = opts.map((_x, i) => i), active = Math.max(0, currentOf(buttons)), typed = "", typedAt = 0;
    const mark = () => { opts.forEach((x, i) => x.classList.toggle("active", i === active)); const a = opts[active];
      if (!a) return; a.scrollIntoView({ block: "nearest" }); if (search) search.setAttribute("aria-activedescendant", a.id); else a.focus(); };
    const choose = (i) => { closeMenus(); btn.focus(); if (buttons[i] && !buttons[i].classList.contains("on")) buttons[i].click(); };
    list.addEventListener("click", (ev) => { const x = ev.target.closest(".pick-opt"); if (x) choose(+x.dataset.i); });
    if (search) search.addEventListener("input", () => {
      shown = LAY.pickFilter(labels, search.value);
      for (const x of opts) x.hidden = true;
      for (const i of shown) { opts[i].hidden = false; list.appendChild(opts[i]); }
      none.hidden = shown.length > 0; active = shown.length ? shown[0] : -1; mark(); });
    pop.addEventListener("keydown", (ev) => {
      const to = LAY.pickKey(ev.key, shown.indexOf(active), shown.length);
      if (to !== null) { ev.preventDefault(); active = shown[to]; mark(); return; }
      if (ev.key === "Enter" && active >= 0 && !ev.target.classList.contains("pick-opt")) { ev.preventDefault(); choose(active); return; }
      if (ev.key === "Escape") { ev.stopPropagation(); closeMenus(); btn.focus(); return; }
      if (ev.key === "Tab") { closeMenus(); return; }
      if (!search && ev.key.length === 1 && !ev.ctrlKey && !ev.metaKey && !ev.altKey) {
        const now = performance.now(); typed = (now - typedAt < 800 ? typed : "") + ev.key; typedAt = now;
        const hit = LAY.pickFilter(labels, typed); if (hit.length) { active = hit[0]; mark(); } }
    });
    btn.setAttribute("aria-expanded", "true");
    place(pop, btn);
    if (search) search.focus();
    mark();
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
  function closeMenus() { $$("body > .popover").forEach((p) => p.remove()); $$('.pick-btn[aria-expanded="true"]').forEach((b) => b.setAttribute("aria-expanded", "false")); }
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
        if (b.off) { x.disabled = true; x.classList.add("off"); x.title = b.why || ""; }
        x.addEventListener("click", async () => { for (const p of plots) { const cc = allControls(p).find((y) => y.title === c.title); if (cc) { const j = cc.buttons.findIndex((y) => String(y.label) === String(b.label)); if (j >= 0) await runButton(p, cc, j); } }
          $$("button", seg).forEach((y) => y.classList.toggle("on", y === x));
          // a surface shown or hidden changes which Color choices apply: the menu drawn again
          if (c.surface) openStyle(card, btn); });
        seg.appendChild(x); });
      g.appendChild(seg); pop.appendChild(g);
    }
    if (!seen.size) { const p = document.createElement("p"); p.className = "note"; p.textContent = plots.length ? "This figure has no style choices." : noFigure(card, "no style to choose"); pop.appendChild(p); }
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
  function setRead(r) { prefs.read = r; savePrefs(); root.dataset.read = r ? "read" : "dash"; body.classList.toggle("read", r); unfoldNotes(r); markTop(); numberFigures(); afterLayout(); foldAll($(".topbar")); rethemeAll(); }
  /** The lines a long note folds (meg_qc.report.notes.note_box: "3 more lines"): open in Read mode and in print, where
      nothing is a click away, folded again in Dashboard. */
  function unfoldNotes(open) { for (const d of $$("details.nl-more")) d.open = open; }
  window.addEventListener("beforeprint", () => unfoldNotes(true));
  window.addEventListener("afterprint", () => unfoldNotes(prefs.read));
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
    state.usesRec = uses.includes("rec");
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
    if (!t.closest(".popover") && !t.closest("[data-style]") && !t.closest("[data-download]") && !t.closest("[data-card-menu]") && !t.closest("[data-layout-menu]") && !t.closest(".pick-btn")) closeMenus();
    const pb = t.closest(".pick-btn");
    if (pb) { const open = pb.getAttribute("aria-expanded") === "true"; closeMenus(); if (!open) openPick(pb.closest(".pick")); return; }
    const ps = t.closest(".pick-step");
    if (ps) { stepPick(ps.closest(".pick"), +ps.dataset.step); return; }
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
    const fv = t.closest(".vbar button[data-figvalue]");
    if (fv) { const card = fv.closest(".card"); card.dataset.figvalue = fv.dataset.figvalue; mem.card[card.dataset.card + "|value"] = fv.dataset.figvalue; saveMem();
      applyView(card); layoutPage(card.closest(".page")); drawShown(); return; }
    if (t.closest("[data-style]")) { openStyle(t.closest(".card"), t.closest("[data-style]")); return; }
    if (t.closest("[data-download]")) { openDownload(t.closest(".card"), t.closest("[data-download]")); return; }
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
    if (ev.key === "Escape") { closeMenus(); $$(".plot.zoom-on").forEach((el) => setZoom(el, false)); if (!$("#large").hidden) closeLarge(); if (!$("#drawer").hidden) closeDrawer(); }
    // on a pick: the down arrow opens its list, the left and right arrows step to the previous and the next choice
    const pb = ev.target.closest && ev.target.closest(".pick-btn");
    if (pb && ev.key === "ArrowDown") { ev.preventDefault(); if (pb.getAttribute("aria-expanded") !== "true") openPick(pb.closest(".pick")); return; }
    if (pb && (ev.key === "ArrowLeft" || ev.key === "ArrowRight")) { ev.preventDefault(); stepPick(pb.closest(".pick"), ev.key === "ArrowLeft" ? -1 : 1); return; }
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
  // a resize draws every figure again: a hover label left from before would stand where its point no longer is
  window.addEventListener("resize", () => { clearTimeout(resizeT); resizeT = setTimeout(() => {
    for (const el of live.keys()) forgetHover(el);
    layoutPage($(".page.active")); foldAll(); }, 120); });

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
    // its own viewer's row: a multi-dataset report holds one viewer per dataset (each in its .set-host)
    const row = $$(".set-row", btn.closest(".set-host") || document).find((r) => { const k = $(".set-key", r); return k && k.textContent === "output_format"; });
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
  body.classList.toggle("read", prefs.read); body.classList.toggle("qc-off", !prefs.qc); unfoldNotes(prefs.read);
  for (const card of $$(".card")) { if (mem.card[card.dataset.card] && $(`.vbar button[data-view="${CSS.escape(mem.card[card.dataset.card])}"]`, card)) card.dataset.view = mem.card[card.dataset.card];
    const value = mem.card[card.dataset.card + "|value"];
    if (value !== undefined && $(`.vbar button[data-figvalue="${CSS.escape(value)}"]`, card)) card.dataset.figvalue = value;
    if (card.dataset.view) applyView(card); }
  qcViews();
  if (window.innerWidth < 900) body.classList.add("menu-collapsed");
  markTop();
  route();
  // the top bar's rows: a pick where they do not fit (again once the typefaces are in; a resize folds every row)
  foldAll($(".topbar"));
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => foldAll($(".topbar")));
  window.__api = { setMode, setRead, setQC, setGrids, setPalette, preset, live, specOf, allControls, runButton, prefs, mem, state, applySwitches,
    openDrawer, closeDrawer, openLarge, closeLarge, layoutPage, drawShown, foldAll, heightOf, route, effectiveType, resetCamera, applySurface,
    chooseChannel, showFit, saveImage, imageName, pngImage, svgImage, setZoom, queue: () => queue };
})();
