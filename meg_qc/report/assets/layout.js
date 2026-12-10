/* MEEGqc report: the layout's rules (no DOM). Every figure declares the smallest and the preferred size it can be
   drawn at (from what it holds: two color bars, a legend, a 3-D scene); a card is never narrower than what its
   figures need side by side: it takes more columns of the 12-column grid, a whole row, or its figures stack. A
   figure's height is its card's, never measured from the figure. A row of buttons that does not fit its panel
   wraps, and becomes one dropdown (a pick) when it would take more lines than its place allows or holds more
   choices than buttons can show; the pick's list is searched and stepped through by the rules here. A hover label
   is moved back inside its card. Tested in Node (tests/js). */
(function (root) {
  "use strict";
  const M = root.MEEGQC = root.MEEGQC || {};
  const L = M.layout = {};

  /** The grid's columns, the spans a card can take and what the width words mean. */
  L.COLUMNS = 12;
  L.SPANS = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
  L.WIDTH = { third: 4, half: 6, twothirds: 8, full: 12 };
  /** A card's padding and border (left and right together), and the gap between figures side by side. */
  L.CARD_PAD = 34;
  L.FIG_GAP = 14;

  /** The width of a card spanning ``span`` columns of a grid ``gridW`` wide with ``gap`` between columns. */
  L.spanWidth = function spanWidth(span, gridW, gap) {
    const col = (gridW - (L.COLUMNS - 1) * gap) / L.COLUMNS;
    return span * col + (span - 1) * gap;
  };
  /** What a card needs to hold ``mins`` (its figures' smallest widths) side by side. */
  L.needSide = function needSide(mins) {
    return mins.reduce((a, b) => a + b, 0) + L.FIG_GAP * Math.max(0, mins.length - 1) + L.CARD_PAD;
  };
  /** What a card needs with its figures stacked: the widest one. */
  L.needStacked = function needStacked(mins) { return (mins.length ? Math.max(...mins) : 0) + L.CARD_PAD; };

  /** The span a card takes: at least ``want`` (the layout's choice), and enough columns for ``mins`` side by side
      when a span allows it, else for them stacked (``stack`` true); a whole row at most. */
  L.cardSpan = function cardSpan(want, mins, gridW, gap) {
    want = Math.max(1, Math.min(L.COLUMNS, want | 0));
    const side = L.needSide(mins), stacked = L.needStacked(mins);
    for (const span of L.SPANS) if (span >= want && L.spanWidth(span, gridW, gap) >= side) return { span, stack: false };
    for (const span of L.SPANS) if (span >= want && L.spanWidth(span, gridW, gap) >= stacked) return { span, stack: mins.length > 1 };
    return { span: L.COLUMNS, stack: mins.length > 1 };
  };
  /** The span nearest a dragged width (``px``), never below what the card needs stacked. */
  L.snapSpan = function snapSpan(px, mins, gridW, gap) {
    let best = L.COLUMNS, err = Infinity;
    for (const span of L.SPANS) {
      const w = L.spanWidth(span, gridW, gap);
      if (w < L.needStacked(mins)) continue;
      const e = Math.abs(w - px);
      if (e < err) { err = e; best = span; }
    }
    return best;
  };
  /** A figure's height: the user's (snapped to 10 px), else its preferred; never below its smallest. */
  L.height = function height(pref, min, user) {
    const h = Number.isFinite(user) && user > 0 ? Math.round(user / 10) * 10 : pref;
    return Math.max(min, Math.min(2400, h));
  };
  /** The preset's width for a card: Dashboard keeps the built one, Read takes a whole row, Compare half. */
  L.presetSpan = function presetSpan(preset, built, hasFigure) {
    if (preset === "read") return 12;
    if (preset === "compare" && hasFigure) return 6;
    return built;
  };

  /** The cards of a grid (``placed``: {span} in their order) packed into rows of 12 columns as the grid places
      them, each row's columns left over given out to its cards, the narrowest first, so a card alone in its row
      or a row that wraps short fills the row (the spans are changed in place). */
  L.fillRows = function fillRows(placed) {
    let row = [], used = 0;
    const fill = () => {
      let left = L.COLUMNS - used;
      while (left > 0 && row.length) {
        const p = row.slice().sort((a, b) => a.span - b.span)[0];
        p.span++; left--;
      }
    };
    for (const p of placed) {
      if (used + p.span > L.COLUMNS) { fill(); row = []; used = 0; }
      row.push(p); used += p.span;
    }
    fill();
    return placed;
  };
  /** More choices than this are never a row of buttons: they are one pick, whatever the room (a dataset's 60 runs,
      a multi-dataset report's hundreds of datasets). */
  L.MAX_BUTTONS = 12;
  /** A pick with this many choices or more has a search field; with fewer, typing jumps to a choice. */
  L.SEARCH_FROM = 9;
  /** True when a row of ``count`` buttons should be one pick: more than L.MAX_BUTTONS of them, a button wider than
      its panel, or the row wrapped into more than ``lines`` lines (one in the top bar, two in a card). */
  L.asPick = function asPick(count, rowHeight, lineHeight, widest, available, lines) {
    return count > L.MAX_BUTTONS || widest > available + 0.5 || rowHeight > (lines + 0.2) * lineHeight;
  };
  const sameNumber = (label, word) => /^[0-9]+$/.test(word) && label.split(/[^0-9]+/).some((n) => n !== "" && +n === +word);
  /** The choices (their places in ``labels``) whose label holds every word of ``query``, case aside, best first:
      the label itself (a number matching its value: "5" is "05"), then labels that start with it, then a label
      with a word that starts with it, then the rest, each in its own order. An empty query keeps them all. */
  L.pickFilter = function pickFilter(labels, query) {
    const words = String(query || "").toLowerCase().split(/\s+/).filter(Boolean), q = words.join(" ");
    const rank = (label) => {
      const l = String(label).toLowerCase();
      if (!words.every((w) => l.includes(w) || sameNumber(l, w))) return -1;
      if (!q || l === q || (words.length === 1 && /^[0-9]+$/.test(l) && sameNumber(l, q))) return 0;
      if (l.startsWith(q)) return 1;
      return l.split(/[^a-z0-9]+/).some((part) => part.startsWith(q) || sameNumber(part, q)) ? 2 : 3;
    };
    const out = [];
    labels.forEach((label, i) => { const r = rank(label); if (r >= 0) out.push([r, i]); });
    return out.sort((a, b) => a[0] - b[0] || a[1] - b[1]).map((x) => x[1]);
  };
  /** The choice a step (``dir`` +1 the next, -1 the previous) from ``cur`` lands on, past those not ``avail``able;
      -1 when there is none that way (the ends do not wrap). */
  L.pickStep = function pickStep(avail, cur, dir) {
    for (let i = cur + dir; i >= 0 && i < avail.length; i += dir) if (avail[i]) return i;
    return -1;
  };
  /** Where a key moves the highlight in a pick's list of ``n`` (``pos`` its place, -1 for none): the arrows by one,
      Page Up and Page Down by eight, Home and End to the ends; null for any other key. */
  L.pickKey = function pickKey(key, pos, n) {
    const to = { ArrowDown: pos + 1, ArrowUp: pos - 1, PageDown: pos + 8, PageUp: pos - 8, Home: 0, End: n - 1 }[key];
    return to === undefined || !n ? null : Math.max(0, Math.min(n - 1, to));
  };
  /** How much room an axis title (a box [left, top, right, bottom]) lacks between its tick labels' facing edge
      (``edge``: their left for a vertical title, their bottom for a horizontal one) and the figure's edge, with
      ``gap`` to the labels and 2 px to the figure; 0 when it has it. */
  L.titleRoomLack = function titleRoomLack(title, edge, fig, vertical, gap) {
    const size = vertical ? title[2] - title[0] : title[3] - title[1];
    const room = vertical ? edge - fig[0] : fig[3] - edge;
    return Math.max(0, size + gap + 2 - room);
  };
  /** How far to move an axis title that meets its tick labels or leaves the figure so it lies ``gap`` from the
      labels (beside them for a vertical title, under them for a horizontal one) and inside the figure: along x for a
      vertical title, along y for a horizontal one; 0 for a title already clear (left where plotly put it). */
  L.titleShift = function titleShift(title, edge, fig, vertical, gap) {
    if (vertical) {
      if (title[2] <= edge - gap + 0.5 && title[0] >= fig[0] + 1.5) return 0;
      let d = edge - gap - title[2];                  // its right side gap from the labels' left
      if (title[0] + d < fig[0] + 2) d = fig[0] + 2 - title[0];
      return d;
    }
    if (title[1] >= edge + gap - 0.5 && title[3] <= fig[3] - 1.5) return 0;
    let d = edge + gap - title[1];                    // its top gap under the labels' bottom
    if (title[3] + d > fig[3] - 2) d = fig[3] - 2 - title[3];
    return d;
  };
  /** How far to move a box [left, top, right, bottom] so it lies inside ``panel`` (the same form) with ``pad`` to
      spare: [dx, dy]; a box larger than the panel's room is centered in it. */
  L.inside = function inside(box, panel, pad) {
    const along = (lo, hi, plo, phi) => {
      const room = phi - plo - 2 * pad, size = hi - lo;
      if (size > room) return plo + pad + (room - size) / 2 - lo;
      if (lo < plo + pad) return plo + pad - lo;
      return hi > phi - pad ? phi - pad - hi : 0;
    };
    return [along(box[0], box[2], panel[0], panel[2]), along(box[1], box[3], panel[1], panel[3])];
  };
  /** The elements whose box crosses their panel's edge (the check the tests run on every page): ``boxes`` are
      [left, top, right, bottom] with their panel's in ``panel``; a tolerance of half a pixel. */
  L.outside = function outside(boxes, panel) {
    const out = [];
    boxes.forEach((b, i) => { if (b[0] < panel[0] - 0.5 || b[2] > panel[2] + 0.5 || b[1] < panel[1] - 0.5 || b[3] > panel[3] + 0.5) out.push(i); });
    return out;
  };

  /** The camera's nearest distance (its units) at which every point of ``outline`` (an EEG head's convex hull in the
      camera's units around what it looks at, x y z after each other) falls within ``fill`` of a figure ``aspect``
      (width over height) wide and high, plotly's field of view ``fov`` being the vertical one, seen from ``eye``'s
      height and turned to every side about the vertical axis (every ``step`` degrees: the turntable): a point
      ``lateral`` from the view's middle and ``depth`` nearer the camera needs depth + lateral / (fill times the
      tangent of the half view). The head fills its card at every size and stays whole when turned
      (meg_qc.report.figures.scene3d.fit_distance). */
  L.fitDistance = function fitDistance(outline, eye, fov, fill, aspect, step) {
    const el = Math.asin(Math.max(-1, Math.min(1, eye[2] / Math.hypot(eye[0], eye[1], eye[2]))));
    const ky = fill * Math.tan(fov / 2), kx = ky * aspect, ce = Math.cos(el), se = Math.sin(el);
    let need = 0;
    for (let deg = 0; deg < 360; deg += step) {
      const az = deg * Math.PI / 180, ca = Math.cos(az), sa = Math.sin(az);
      // toward the camera, the view's right (level) and its up (toward x right)
      const t = [ce * ca, ce * sa, se], r = [-sa, ca, 0], u = [t[1] * r[2] - t[2] * r[1], t[2] * r[0] - t[0] * r[2], t[0] * r[1] - t[1] * r[0]];
      for (let k = 0; k + 2 < outline.length; k += 3) {
        const x = outline[k], y = outline[k + 1], z = outline[k + 2], depth = x * t[0] + y * t[1] + z * t[2];
        need = Math.max(need, depth + Math.abs(x * r[0] + y * r[1]) / kx, depth + Math.abs(x * u[0] + y * u[1] + z * u[2]) / ky);
      }
    }
    return need;
  };
  /** Which traces of a 3-D map show (meg_qc.report.figures.surface.surface_visible, by the spec's ``surface`` roles):
      its Color choice (0: the measure on the surface, the sensors plain; 1: on the sensors, the surface plain; 2: on
      both, the sensors rimmed) and whether the surface is shown (hidden: the sensors alone carry the measure). */
  L.surfaceVisible = function surfaceVisible(color, shown) {
    const [field, colored] = shown ? [[true, false], [false, true], [true, true]][color] : [false, true];
    return { surface_field: shown && field, surface_plain: shown && !field, sensors_plain: !colored, sensors_colored: colored,
      rims: shown && field && colored, surface_fade: shown && field };
  };
  /** Points of a 3-D map's scene on the screen, as plotly's perspective camera shows them: ``points`` (data, m, x y z
      after each other) in the camera's units around ``mid`` (``unit``), seen from ``camera`` (eye, center, up, the
      camera's units) with the vertical field of view ``fov`` in a scene ``aspect`` (width over height) wide: per point
      [x, y] from -1 to 1 across the scene (y up) and its distance along the view (nearer first), and whether it is in
      front of the camera. */
  L.project = function project(points, mid, unit, camera, fov, aspect) {
    const e = camera.eye, c = camera.center || { x: 0, y: 0, z: 0 }, up = camera.up || { x: 0, y: 0, z: 1 };
    const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const unitv = (a) => { const n = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / n, a[1] / n, a[2] / n]; };
    const eye = [e.x, e.y, e.z], f = unitv(sub([c.x, c.y, c.z], eye)), r = unitv(cross(f, [up.x, up.y, up.z])), u = cross(r, f);
    const k = 1 / Math.tan(fov / 2), out = [];
    for (let i = 0; i + 2 < points.length; i += 3) {
      const d = sub([(points[i] - mid[0]) / unit, (points[i + 1] - mid[1]) / unit, (points[i + 2] - mid[2]) / unit], eye);
      const z = dot(d, f);
      out.push({ x: k * dot(d, r) / (z * aspect), y: k * dot(d, u) / z, depth: z, front: z > 0 });
    }
    return out;
  };
  /** Labels laid out without overlap: each label's box (``boxes``: [left, top, right, bottom], in the order to try:
      nearest first) kept when it lies inside ``area`` and meets no box kept before; the kept ones' indexes. */
  L.placeLabels = function placeLabels(boxes, area) {
    return L.placeAround(boxes.map((b) => (b ? [b] : null)), area, []).map(([i]) => i);
  };
  const meets = (b, t) => b[0] < t[2] && b[2] > t[0] && b[1] < t[3] && b[3] > t[1];
  /** Labels laid out without overlap and clear of marks: each label's places to try (``choices``: per label, its
      boxes [left, top, right, bottom] in the order to try; the labels nearest first), the first that lies inside
      ``area`` and meets neither a label kept before nor an ``obstacle`` (a QC mark: a mark never covers a name); a
      label with no such place is left out. The kept labels as [index, its box]. */
  L.placeAround = function placeAround(choices, area, obstacles) {
    const kept = [], taken = [];
    choices.forEach((boxes, i) => {
      const b = (boxes || []).find((x) => x && x[0] >= area[0] && x[1] >= area[1] && x[2] <= area[2] && x[3] <= area[3]
        && !taken.some((t) => meets(x, t)) && !obstacles.some((t) => meets(x, t)));
      if (b) { taken.push(b); kept.push([i, b]); }
    });
    return kept;
  };
  /** The places to try for a name of size ``w`` x ``h`` beside the point (``x``, ``y``) it names: just under it (where it
      goes when nothing is near), then under, right of, left of and above a mark of reach ``reach`` drawn there. */
  L.nameChoices = function nameChoices(x, y, w, h, reach) {
    const r = reach + 1;
    return [[x - w / 2, y + 4, x + w / 2, y + 4 + h], [x - w / 2, y + r, x + w / 2, y + r + h],
      [x + r, y - h / 2, x + r + w, y + h / 2], [x - r - w, y - h / 2, x - r, y + h / 2],
      [x - w / 2, y - r - h, x + w / 2, y - r]];
  };
  /** Where a threshold's label goes beside its line at ``x`` (the label ``w`` wide, ``gap`` from the line) so it stays
      inside the plot [``lo``, ``hi``]: on the side it ``prefers`` ("left": the label right of the line, plotly's left
      anchor; "right": left of it), else the other side; a label wider than either side is centered on the line and
      moved inside. [anchor, xshift] as plotly's annotation takes them. */
  L.labelSide = function labelSide(x, w, lo, hi, prefers, gap) {
    const fits = { left: x + gap + w <= hi, right: x - gap - w >= lo };
    for (const side of [prefers, prefers === "left" ? "right" : "left"]) if (fits[side]) return [side, side === "left" ? gap : -gap];
    const left = Math.min(Math.max(x - w / 2, lo), hi - w);
    return ["center", left + w / 2 - x];
  };
  /** Rows for labels at the foot of a plot so none meets another: each box (its [left, right] in the order given) on
      the first row whose labels it meets none of; the row of each. */
  L.labelRows = function labelRows(spans) {
    const rows = [];
    return spans.map(([a, b]) => {
      let row = rows.findIndex((taken) => !taken.some(([c, d]) => a < d && b > c));
      if (row < 0) { rows.push([]); row = rows.length - 1; }
      rows[row].push([a, b]);
      return row;
    });
  };
  /** Fewer level tick labels (the multi-dataset report's numeric axes): the next step after ``dtick`` that plotly
      would also choose (1, 2, 5 times a power of ten), and how many ticks a step puts in [``lo``, ``hi``] from
      ``tick0``. */
  L.nextStep = function nextStep(dtick) {
    const e = Math.pow(10, Math.floor(Math.log10(dtick) + 1e-9)), m = dtick / e;
    return (m < 1.999 ? 2 : m < 4.999 ? 5 : 10) * e;
  };
  L.tickCount = function tickCount(lo, hi, tick0, dtick) {
    const a = Math.min(lo, hi), b = Math.max(lo, hi), eps = 1e-9 * dtick;
    return Math.max(0, Math.floor((b - tick0 + eps) / dtick) - Math.ceil((a - tick0 - eps) / dtick) + 1);
  };
  /** Whether a figure and a box beside it both fit a width ``avail``: the figure at no less than ``figMin``, the box at
      its own width ``other``, ``gap`` between (a channel table beside its spectrum). */
  L.sideBySide = function sideBySide(avail, figMin, other, gap) { return avail >= figMin + other + gap; };
  /** The reader's turn and zoom (G3), kept by every redraw that rebuilds a figure (a theme, a reading mode, a
      palette, a rebuilt view): ``layout`` gets plotly's ``uirevision`` (what the reader changed by hand stays) and the
      cameras and axis ranges the reader left (``view``, from :func:`L.viewChange`). */
  L.keepView = function keepView(layout, view) {
    layout.uirevision = "reader";
    if (!view) return layout;
    for (const [k, v] of Object.entries(view)) {
      if (/^scene\d*$/.test(k)) { if (layout[k]) layout[k] = Object.assign({}, layout[k], { camera: JSON.parse(JSON.stringify(v)) }); }
      else layout[k] = Object.assign({}, layout[k], { range: v.slice(), autorange: false });
    }
    return layout;
  };
  /** What a reader's change of a figure (``change``: plotly's relayout event) leaves in ``view``: a scene's camera as
      the figure now holds it (``layout``), an axis' range, or an axis given back to its own range. */
  L.viewChange = function viewChange(view, layout, change) {
    for (const k of Object.keys(change || {})) {
      const sc = /^(scene\d*)(\.camera|$)/.exec(k);
      if (sc && layout[sc[1]] && layout[sc[1]].camera) view[sc[1]] = JSON.parse(JSON.stringify(layout[sc[1]].camera));
      const ax = /^([xy]axis\d*)\.(range|autorange)/.exec(k);
      if (ax && ax[2] === "autorange") delete view[ax[1]];
      else if (ax && layout[ax[1]] && Array.isArray(layout[ax[1]].range)) view[ax[1]] = layout[ax[1]].range.slice();
    }
    return view;
  };
  /** Asks gathered into steps: ``ask(x)`` puts x in the next step and returns that step's promise; every x asked
      before the step runs is given to ``run`` together, once (asked again meanwhile, still once); one asked while a
      step runs goes to a new one. ``chain(fn)`` appends a step to its queue and returns its promise (the page's
      draw queue: a figure's resizes, all asked by one window resize, done in one step). */
  L.gather = function gather(chain, run) {
    const asked = new Set();
    let step = null;
    return function ask(x) {
      asked.add(x);
      if (!step) step = chain(() => { step = null; const xs = [...asked]; asked.clear(); return run(xs); });
      return step;
    };
  };

  if (typeof module !== "undefined" && module.exports) module.exports = M;
})(typeof window !== "undefined" ? window : globalThis);
