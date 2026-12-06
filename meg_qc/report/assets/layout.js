/* MEEGqc report: the layout's rules (no DOM). Every figure declares the smallest and the preferred size it can be
   drawn at (from what it holds: two color bars, a legend, a 3-D scene); a card is never narrower than what its
   figures need side by side: it takes more columns of the 12-column grid, a whole row, or its figures stack. A
   figure's height is its card's, never measured from the figure. A row of buttons that does not fit its panel
   wraps, and folds into a menu when it would take more than two lines. Tested in Node (tests/js). */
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

  /** True when a row of buttons should fold into a menu: it is wider than its panel even wrapped, or wrapped into
      more than two lines. */
  L.shouldFold = function shouldFold(rowHeight, lineHeight, widest, available) {
    return widest > available + 0.5 || rowHeight > 2.2 * lineHeight;
  };
  /** The elements whose box crosses their panel's edge (the check the tests run on every page): ``boxes`` are
      [left, top, right, bottom] with their panel's in ``panel``; a tolerance of half a pixel. */
  L.outside = function outside(boxes, panel) {
    const out = [];
    boxes.forEach((b, i) => { if (b[0] < panel[0] - 0.5 || b[2] > panel[2] + 0.5 || b[1] < panel[1] - 0.5 || b[3] > panel[3] + 0.5) out.push(i); });
    return out;
  };

  if (typeof module !== "undefined" && module.exports) module.exports = M;
})(typeof window !== "undefined" ? window : globalThis);
