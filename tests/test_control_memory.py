"""M3.2a: a figure drawn again keeps the choices of its controls, and its
buttons are marked as it shows them (3.1i's defect (a)).

The dataset-level pages let the figures of a tab that is left go (Plotly.purge)
and draw them again from their cached payload when the tab is opened again.
plotly.js's restyle, relayout and update write into that payload's traces and
layout, so the figure drawn again shows the reader's last choices; but its
buttons were marked from the payload's ``active`` button, as the page first
had them. Now every figure remembers, per control, the button last run on it
(its own or the Plot settings panel's), and marks that one when its controls
are drawn again; the panel gives a figure drawn again its choice only when
the figure did not run that control since the choice was made.

Run here in Node with the page's own scripts (the controls' row, the forms of
the channel x epoch maps, the runner of a control, the drawing and letting go
of a tab's figures, and the Plot settings panel), a stand-in for the DOM and
for plotly.js (restyle, relayout and update write into the traces and the
layout they were given, as plotly.js does; purge lets them go): for figures
of every kind of control, each non-default button clicked, the tab left and
opened again, the figure's state and its marked buttons are those right after
the click.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import pytest

from meg_qc.plotting import lazy_figures as lf
from meg_qc.plotting import meg_qc_plots, meg_qc_multi_dataset_plots
from meg_qc.plotting.meg_qc_dataset_plots import plot_heatmap_sorted_channels_windows
from meg_qc.plotting.report_options import ReportOptions
from meg_qc.plotting.report_page import (
    CONTROL_FORMS_JS,
    CONTROL_ROW_JS,
    CONTROLS_AND_SUMMARY_BARS_JS,
    CONTROLS_PANEL_JS,
    EXTERNAL_CONTROLS_JS,
    LAZY_RENDER_JS,
    PLOTLY_CONTROL_ACTION_JS,
    PLOTLY_CONTROL_RUN_JS,
    ROW_LABELS_JS,
)
from meg_qc.plotting.universal_plots import plot_3d_topomap_std_ptp_csv  # noqa: F401 (a figure kind of the pages)

_NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(_NODE is None, reason="needs Node.js to run the page's script")

#: A stand-in for the DOM the scripts use: elements with class lists, children,
#: click listeners and class selectors; a figure's wrap holding its controls'
#: panel; a document that makes elements and finds the figures.
_DOM = r"""
class ClassList {
  constructor(el) { this.el = el; }
  _all() { return String(this.el.className || '').split(/\s+/).filter(Boolean); }
  add(c) { const a = this._all(); if (!a.includes(c)) { a.push(c); } this.el.className = a.join(' '); }
  remove(c) { this.el.className = this._all().filter((x) => x !== c).join(' '); }
  contains(c) { return this._all().includes(c); }
  toggle(c, on) { if (on === undefined ? !this.contains(c) : on) { this.add(c); } else { this.remove(c); } }
}
class Node {
  constructor(tag) { this.tagName = tag; this.children = []; this.className = ''; this.textContent = '';
                     this.dataset = {}; this.listeners = []; this.classList = new ClassList(this); this.parent = null; }
  appendChild(c) { c.parent = this; this.children.push(c); return c; }
  set innerHTML(v) { this.children = []; }
  get innerHTML() { return ''; }
  addEventListener(type, fn) { if (type === 'click') { this.listeners.push(fn); } }
  click() { this.listeners.forEach((fn) => fn()); }
  _walk(out) { this.children.forEach((c) => { out.push(c); c._walk(out); }); return out; }
  querySelectorAll(sel) {
    const m = sel.match(/^\.([\w-]+)(?:\[data-(\w+)="([^"]*)"\])?$/);
    return this._walk([]).filter((n) => n.classList.contains(m[1]) && (!m[2] || n.dataset[m[2]] === m[3]));
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  closest(sel) { let n = this.parent; while (n) { if (n.classList.contains(sel.replace(/^\./, ''))) { return n; } n = n.parent; } return null; }
  get offsetParent() { return this.parent; }
}
const document = {
  createElement: (tag) => new Node(tag),
  querySelector: () => null,
  querySelectorAll: () => [],
  getElementById: () => null,
};
const localStorage = {getItem: () => STORED, setItem: () => undefined};
function setNested(obj, key, value) {
  const parts = key.split('.');
  let o = obj;
  parts.slice(0, -1).forEach((p) => { if (typeof o[p] !== 'object' || o[p] === null) { o[p] = {}; } o = o[p]; });
  o[parts[parts.length - 1]] = value;
}
const Plotly = {
  calls: 0,
  newPlot(gd, data, layout) { gd.data = data; gd.layout = layout; gd._drawn = true; return Promise.resolve(gd); },
  restyle(gd, update, traces) { this.calls += 1; applyData(gd, update, traces); },
  relayout(gd, upd) { this.calls += 1; Object.keys(upd || {}).forEach((k) => setNested(gd.layout, k, upd[k])); },
  update(gd, update, layout, traces) { applyData(gd, update, traces); this.relayout(gd, layout); },
  purge(gd) { delete gd.data; delete gd.layout; delete gd._drawn; },
  addFrames() { return Promise.resolve(); },
};
function applyData(gd, update, traces) {
  if (!gd.data) { throw new Error('not drawn'); }
  const indices = Array.isArray(traces) ? traces : gd.data.map((_, i) => i);
  Object.keys(update || {}).forEach((key) => {
    const values = update[key];
    indices.forEach((t, k) => {
      const value = Array.isArray(values) ? values[k % values.length] : values;
      if (value === undefined) { return; }
      if (value === null) { delete gd.data[t][key]; return; }
      setNested(gd.data[t], key, value);
    });
  });
}
"""

#: The page's script pieces under test, then a harness: draw a figure from its
#: payload (as LAZY_RENDER_JS does), let it go (LAZY_TEARDOWN_JS), click a
#: button under it, and read its state and its marked buttons.
_HARNESS = r"""
const lazyPayloadCache = {};
function getPayloadFromScript(id) { return lazyPayloadCache[id]; }
function figureOf(payloadText, kind) {
  const tab = new Node('div'); tab.className = 'tab-content active';
  const wrap = tab.appendChild(new Node('div')); wrap.className = 'lazy-plot-wrap';
  const el = wrap.appendChild(new Node('div')); el.className = 'js-lazy-plot';
  el.dataset.payloadId = 'p' + Object.keys(lazyPayloadCache).length;
  wrap.appendChild(new Node('div')).className = 'plot-controls';
  lazyPayloadCache[el.dataset.payloadId] = withRowLabels(JSON.parse(payloadText));
  lazyPayloadCache[el.dataset.payloadId].kind = kind;
  return {tab, el};
}
async function drawn(fig) { await renderLazyInScope(fig.tab); await new Promise((r) => setTimeout(r, 0)); }
function leave(fig) { teardownLazyInScope(fig.tab); }
function rows(fig) {
  const panel = fig.el.parent.querySelector('.plot-controls');
  return panel.querySelectorAll('.plot-control-group').map((g) => [g.querySelector('.plot-control-title').textContent,
    g.querySelectorAll('.plot-control-btn').map((b) => b.textContent),
    g.querySelectorAll('.plot-control-btn').findIndex((b) => b.classList.contains('active'))]);
}
function clickButton(fig, groupIndex, buttonIndex) {
  const panel = fig.el.parent.querySelector('.plot-controls');
  panel.querySelectorAll('.plot-control-group')[groupIndex].querySelectorAll('.plot-control-btn')[buttonIndex].click();
}
function state(fig) { return JSON.stringify({data: fig.el.data, layout: fig.el.layout}); }
"""


def _payload(fig: go.Figure, **kwargs) -> str:
    lf.start_page(options=ReportOptions())
    lf.figure_to_div(fig, **kwargs)
    (text,) = lf.LAZY_PLOT_PAYLOADS.values()
    return text


def _figures() -> dict:
    """Payloads of figures with every kind of control the pages have: a
    line figure (line thickness, dot size, axis label size: restyle and
    relayout), a 3-D topography (cap: restyle; color map) and a channel x
    epoch map (variants: restyle with args2; channel order: skip buttons, an
    update through the map's forms; profile summaries: restyle)."""
    line = go.Figure([go.Scatter(x=[0, 1, 2], y=[1, 3, 2], mode="lines+markers", name=f"ch{k}")
                      for k in range(3)])
    line.update_layout(title="lines")
    names = [f"MEG{n:04d}" for n in (11, 7, 23, 5, 31)]
    rng = np.random.default_rng(3)
    variants = {v: rng.uniform(1, 5, (5, 4)) for v in ("Median", "Mean", "Upper tail")}
    heat = plot_heatmap_sorted_channels_windows(variants, title="STD map", color_title="STD (fT)",
                                                channel_names=names)
    cap = go.Figure(go.Scatter3d(x=[0, 1, 0, 1], y=[0, 0, 1, 1], z=[1, 1, 1, 2], mode="markers",
                                 marker=dict(color=[1, 2, 3, 4])))
    from meg_qc.plotting.universal_plots import _add_colormap_menu_3d, _add_solid_cap_toggle_to_3d_figure
    _add_solid_cap_toggle_to_3d_figure(cap, [0, 1, 0, 1], [0, 0, 1, 1], [1, 1, 1, 2])
    _add_colormap_menu_3d(cap, 0)
    return {"Line": _payload(line), "Heatmap": _payload(heat), "Topography 3D": _payload(cap)}


def _run(body: str, payloads: dict, stored: str = "null") -> object:
    script = "\n".join((_DOM.replace("STORED", json.dumps(stored) if stored != "null" else "null"),
                        ROW_LABELS_JS, PLOTLY_CONTROL_ACTION_JS, EXTERNAL_CONTROLS_JS, LAZY_RENDER_JS,
                        meg_qc_plots._PLOT_SETTINGS_JS, _HARNESS,
                        f"const PAYLOADS = {json.dumps(payloads)};",
                        "(async () => {", body, "})().catch((e) => { console.error(e.stack); process.exit(3); });"))
    done = subprocess.run([_NODE, "-e", script], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout)


def test_a_figure_drawn_again_shows_and_marks_every_button_last_clicked():
    """Every control of every figure: each button other than the one marked
    when drawn is clicked (one control at a time, from the figure as drawn),
    the tab is left and opened again; the figure's state is the one right
    after the click and its rows mark the button clicked. Before 3.2a the
    rows marked the payload's active button."""
    out = _run("""
      const results = [];
      for (const [kind, text] of Object.entries(PAYLOADS)) {
        const groups = JSON.parse(text).controls;
        for (let g = 0; g < groups.length; g++) {
          for (let b = 0; b < groups[g].buttons.length; b++) {
            const fig = figureOf(text, kind);
            await drawn(fig);
            const first = rows(fig)[g][2];
            if (b === first) { continue; }
            clickButton(fig, g, b);
            const afterClick = state(fig);
            const marksAfterClick = rows(fig).map((r) => r[2]);
            leave(fig);
            await drawn(fig);
            results.push({kind, g, b, first, sameState: state(fig) === afterClick,
                          marks: rows(fig).map((r) => r[2]), marksAfterClick,
                          changed: afterClick !== JSON.stringify({data: JSON.parse(text).figure.data})});
          }
        }
      }
      console.log(JSON.stringify(results));
    """, _figures())
    kinds = {r["kind"] for r in out}
    assert kinds == {"Line", "Heatmap", "Topography 3D"}, kinds
    assert len(out) >= 15
    for r in out:
        assert r["sameState"], r
        assert r["marks"] == r["marksAfterClick"], r
        assert r["marks"][r["g"]] == r["b"], r


def test_a_map_drawn_again_keeps_its_variant_and_order_and_marks_both():
    """A channel x epoch map: "Heat: Mean" then "Channels: Natural order",
    the tab left and opened again: the map shows the mean in the natural
    order, as before it was left, and both buttons are marked."""
    out = _run("""
      const text = PAYLOADS['Heatmap'];
      const fig = figureOf(text, 'Heatmap');
      await drawn(fig);
      const titles = rows(fig).map((r) => r[0]);
      const heat = titles.indexOf('Heat summary variant'), order = titles.indexOf('Channel order');
      clickButton(fig, heat, 1);
      clickButton(fig, order, 1);
      const shown = state(fig);
      leave(fig);
      await drawn(fig);
      const back = state(fig) === shown;
      const marks = rows(fig).map((r) => r[2]);
      console.log(JSON.stringify({back, heat: marks[heat], order: marks[order], titles}));
    """, {"Heatmap": _figures()["Heatmap"]})
    assert out["back"] and out["heat"] == 1 and out["order"] == 1, out


def test_the_plot_settings_panel_and_the_figure_s_own_buttons_follow_one_memory():
    """A choice of the panel (made while the figure is drawn, while it is let
    go, or saved on an earlier visit) and the figure's own later click: the
    figure drawn again shows the later of the two and marks it."""
    out = _run("""
      const text = PAYLOADS['Line'];
      const title = JSON.parse(text).controls[0].title;
      const labels = JSON.parse(text).controls[0].buttons.map((b) => b.label.trim());
      const res = {};
      // 1. the panel's choice while drawn, then the figure's own click: the click is kept.
      let fig = figureOf(text, 'Line'); await drawn(fig);
      __psSetChoice('Line', title, labels[1]);
      res.panelMarked = rows(fig)[0][2];
      clickButton(fig, 0, 2);
      let after = state(fig);
      leave(fig); await drawn(fig);
      res.ownKept = [state(fig) === after, rows(fig)[0][2]];
      // 2. the figure's own click, then the panel's choice: the choice is kept.
      clickButton(fig, 0, 3);
      __psSetChoice('Line', title, labels[4]);
      after = state(fig);
      leave(fig); await drawn(fig);
      res.panelKept = [state(fig) === after, rows(fig)[0][2]];
      // 3. the panel's choice while the figure is let go: given when drawn again.
      leave(fig);
      __psSetChoice('Line', title, labels[5]);
      await drawn(fig);
      res.givenWhenDrawn = rows(fig)[0][2];
      console.log(JSON.stringify(res));
    """, {"Line": _figures()["Line"]})
    assert out["panelMarked"] == 1, out
    assert out["ownKept"] == [True, 2], out
    assert out["panelKept"] == [True, 4], out
    assert out["givenWhenDrawn"] == 5, out


def test_a_choice_saved_on_an_earlier_visit_is_given_once_and_a_later_click_kept():
    figures = _figures()
    title = json.loads(figures["Line"])["controls"][0]["title"]
    labels = [b["label"].strip() for b in json.loads(figures["Line"])["controls"][0]["buttons"]]
    out = _run("""
      __psLoad();
      const fig = figureOf(PAYLOADS['Line'], 'Line'); await drawn(fig);
      const given = rows(fig)[0][2];
      clickButton(fig, 0, 1);
      const after = state(fig);
      leave(fig); await drawn(fig);
      console.log(JSON.stringify({given, kept: state(fig) === after, mark: rows(fig)[0][2]}));
    """, {"Line": figures["Line"]}, stored=json.dumps({"Line": {title: labels[3]}}))
    assert out == {"given": 3, "kept": True, "mark": 1}, out


def test_a_control_run_on_a_figure_not_drawn_does_nothing():
    out = _run("""
      const fig = figureOf(PAYLOADS['Line'], 'Line'); await drawn(fig);
      leave(fig);
      const before = Plotly.calls;
      runPlotlyControlAction(fig.el, JSON.parse(PAYLOADS['Line']).controls[0].buttons[1]);
      console.log(JSON.stringify({calls: Plotly.calls - before, remembered: fig.el.__ran || null}));
    """, {"Line": _figures()["Line"]})
    assert out == {"calls": 0, "remembered": None}, out


def test_every_page_kind_runs_its_controls_through_the_memory():
    """The pieces carrying the memory are in what every page draws and runs
    its controls with: the subject report's own renderExternalControls, the
    dataset QA page's, the dataset QC and multi-dataset QA pages' (with the
    summary bars), and the multi-dataset page's own runner."""
    assert "plotEl.__controls = groups;" in CONTROLS_PANEL_JS
    assert "shownButton(plotEl, groups.indexOf(group), group)" in CONTROL_ROW_JS
    assert PLOTLY_CONTROL_RUN_JS.lstrip().startswith("if (!plotEl.data) {")
    assert "rememberRun(plotEl, control);" in PLOTLY_CONTROL_RUN_JS
    for name in ("rememberRun", "shownButton", "ranSince", "nextControlRun"):
        assert f"function {name}(" in CONTROL_FORMS_JS
    assert CONTROL_FORMS_JS in PLOTLY_CONTROL_ACTION_JS
    assert CONTROLS_PANEL_JS in EXTERNAL_CONTROLS_JS and CONTROL_ROW_JS in EXTERNAL_CONTROLS_JS
    assert EXTERNAL_CONTROLS_JS in CONTROLS_AND_SUMMARY_BARS_JS
    subject = Path(meg_qc_plots.__file__).read_text(encoding="utf-8")
    assert "{CONTROLS_PANEL_JS}" in subject and "{CONTROL_ROW_JS}" in subject and "{PLOTLY_CONTROL_ACTION_JS}" in subject
    multi = Path(meg_qc_multi_dataset_plots.__file__).read_text(encoding="utf-8")
    assert "{CONTROL_FORMS_JS}" in multi and "{PLOTLY_CONTROL_RUN_JS}" in multi
    assert "ranSince(entry.plotEl, i, __psMadeAt(entry.kind, title))" in meg_qc_plots._PLOT_SETTINGS_JS
