"""The styles, scripts and markup the report pages share, each written once.

Every MEEGqc report is one self-contained HTML page: its own styles and its
own script, written into the page, and the installed plotly's plotly.js
(:func:`meg_qc.plotting.plotly_bundle.plotly_js_html`), so that a page draws
its figures without a network connection and with the plotly.js its figures
were made for. The subject, dataset QA, dataset QC and
multi-dataset reports were written one from another and then drifted apart in
small ways (a comment, the order of two rules, one condition), so a page is
made of the pieces below where the pages agree, and of its own lines where
they do not: each report's page builder writes its page from them, and every
page is byte for byte what it was before they were shared.

A piece is the exact text a page holds there, one line of the page per line
(no line ending at its end: the page's own line break follows it); a piece
that holds others is joined from them with line breaks, and the pieces that
hold a page's own values (its tab buttons, its Settings styles, a group of
sub-tabs) are functions of them. A page's large parts (its tabs' panels, its
figures' payloads) are written by the page itself, never passed through a
piece: that would copy most of the page once more. Braces are the page's own
(single), unlike in the pages' f-strings. "Pages:" names the pages a piece is part of; the multi-dataset QC report's page
is the dataset QC page.
"""

import html


def subtabs_html(group_id: str, tabs, *, level: int = 1) -> str:
    """A group of sub-tabs: a row of buttons, then the panels they open
    (``tabs``: (label, panel HTML) pairs, the first open). ``level`` (1 and
    more) styles the group by its depth in the page. The labels are written
    as text (escaped), so a label holding ``<`` or ``&`` is shown as it is."""
    if not tabs:
        return "<p>No content available.</p>"
    buttons = []
    contents = []
    for idx, (label, panel_html) in enumerate(tabs):
        panel_id = f"{group_id}-panel-{idx}"
        active = " active" if idx == 0 else ""
        shown = html.escape(label)
        buttons.append(
            f"<button class='subtab-btn{active}' data-tab-group='{group_id}' data-target='{panel_id}'>{shown}</button>"
        )
        contents.append(
            f"<div id='{panel_id}' class='subtab-content{active}' data-tab-group='{group_id}'>{panel_html}</div>"
        )
    level = max(1, int(level))
    return f"<div class='subtab-group level-{level}'><div class='subtab-row'>{''.join(buttons)}</div>{''.join(contents)}</div>"


#: Styles of a figure's control buttons. Pages: dataset QA, dataset QC, multi-dataset QA.
CONTROL_BUTTON_CSS = """\
    .plot-control-btn {
      border: 1px solid #78a9df;
      border-radius: 7px;
      background: #eaf3ff;
      color: #1f3f61;
      font-size: 12px;
      font-weight: 600;
      padding: 4px 10px;
      cursor: pointer;
    }
    .plot-control-btn.active {
      background: #d3e8ff;
      border-color: #4f90d8;
      color: #0f3256;
      box-shadow: inset 0 0 0 1px rgba(79,144,216,0.2);
    }"""


#: Styles of the top tabs' buttons. Pages: dataset QA, dataset QC, multi-dataset QA.
TAB_BUTTON_CSS = """\
    .tab-btn {
      border: 1px solid #99bbe5;
      border-radius: 10px;
      background: #e7f1ff;
      padding: 8px 14px;
      cursor: pointer;
      font-size: 14px;
      color: #1f3b63;
      font-weight: 600;
    }"""


#: Styles of the sub-tabs' buttons. Pages: dataset QA, dataset QC, multi-dataset QA.
SUBTAB_BUTTON_CSS = """\
    .subtab-btn {
      border: 1px solid #9fc2e8;
      border-radius: 9px;
      background: #eaf3ff;
      padding: 6px 10px;
      cursor: pointer;
      font-size: 13px;
      color: #1f3f61;
      font-weight: 600;
    }"""


#: Styles of the report tools' buttons. Pages: dataset QA, dataset QC, multi-dataset QA.
TOOL_BUTTON_CSS = """\
    .tool-btn {
      border: 1px solid #7da9dd;
      border-radius: 9px;
      background: #dbeafe;
      padding: 7px 12px;
      font-size: 13px;
      color: #143a63;
      font-weight: 700;
      cursor: pointer;
    }"""


#: Styles of the loading screen. Pages: dataset QA, dataset QC, multi-dataset QA.
#: The screen covers the whole window while the page's script draws the
#: first figures, its spinner turning; it blurs nothing behind it (no
#: ``backdrop-filter``): a browser that composites in software (no GPU
#: acceleration: a virtual machine, a remote desktop, headless Chrome) blurs
#: the whole window again for every frame of the spinner, about 86 ms a
#: frame, and every WebGL figure the script draws meanwhile waits behind
#: those frames: MOUS's dataset QA page drew its first figures 47 s late
#: (M3.1g). Under a screen 95 % opaque the blur barely showed: the page behind
#: shows through at 5 %, sharp now, no pixel more than 10 of 255 apart.
LOADING_SCREEN_CSS = """\
    .loading-overlay {
      position: fixed;
      inset: 0;
      background: rgba(241, 245, 249, 0.95);
      z-index: 9999;
      display: flex;
      align-items: center;
      justify-content: center;
      transition: opacity 220ms ease;
    }"""


#: Styles of the loading screen's card and spinner. Pages: subject, dataset QA, dataset QC, multi-dataset QA.
LOADING_CARD_CSS = """\
    .loading-card {
      min-width: 280px;
      max-width: 420px;
      padding: 18px 20px;
      border-radius: 14px;
      border: 1px solid #93c5fd;
      background: #ffffff;
      box-shadow: 0 12px 28px rgba(15, 23, 42, 0.14);
      text-align: center;
    }
    .loading-spinner {
      width: 34px;
      height: 34px;
      margin: 0 auto 10px;
      border: 4px solid #bfdbfe;
      border-top-color: #1d4ed8;
      border-radius: 50%;
      animation: spin 0.9s linear infinite;
    }"""


#: Styles of the loading screen once hidden, and of its card. Pages: subject, dataset QA, multi-dataset QA.
LOADING_HIDDEN_CSS = "\n".join((
    """\
    .loading-overlay.hidden {
      opacity: 0;
      pointer-events: none;
    }""",
    LOADING_CARD_CSS,
))


#: Styles of figures, their controls, tabs and sub-tabs, the report tools and the loading screen. Pages: dataset QA, multi-dataset QA.
FIGURE_TAB_LOADING_CSS = "\n".join((
    """\
    .fig {
      border-top: 1px solid #e7eef8;
      margin-top: 10px;
      padding-top: 10px;
      overflow: visible;
    }
    .fig-title {
      font-size: 16px;
      font-weight: 700;
      color: #1a3a5c;
      text-align: center;
      padding: 10px 8px 2px;
      line-height: 1.3;
    }
    .fig .js-plotly-plot {
      width: 100% !important;
    }
    .lazy-plot-wrap {
      width: 100%;
    }
    .plot-controls {
      margin-top: 10px;
      padding: 10px 12px 12px;
      border: 1px solid #c7dbf2;
      border-radius: 10px;
      background: #f4f9ff;
      display: none;
    }
    .plot-controls.active {
      display: block;
    }
    .plot-control-group {
      margin-bottom: 10px;
    }
    .plot-control-group:last-child {
      margin-bottom: 0;
    }
    .plot-control-title {
      font-size: 12px;
      font-weight: 700;
      color: #21486f;
      margin-bottom: 6px;
      letter-spacing: 0.1px;
    }
    .plot-control-row {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      align-items: center;
    }""",
    CONTROL_BUTTON_CSS,
    """\
    .fig-note {
      margin: 6px 2px 14px;
      font-size: 13px;
      line-height: 1.45;
      color: #2a425f;
    }
    .tab-row {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 12px;
    }""",
    TAB_BUTTON_CSS,
    """\
    .tab-btn.active {
      background: #1d4ed8;
      border-color: #1d4ed8;
      color: #ffffff;
      font-weight: 700;
    }
    .tab-content {
      display: none;
      margin-top: 8px;
    }
    .tab-content.active {
      display: block;
    }
    .subtab-row {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin: 8px 0 10px;
    }
    .subtab-group {
      border: 1px solid #d8e6f7;
      border-radius: 12px;
      padding: 10px 10px 8px;
      margin-top: 10px;
    }
    .subtab-group.level-1 {
      background: #dbeafe;
      border-color: #7fb0ea;
    }
    .subtab-group.level-2 {
      background: #ecf5ff;
      border-color: #a8c8ee;
    }
    .subtab-group.level-3 {
      background: #f5f9ff;
      border-color: #c1d8f2;
    }
    .subtab-group.level-4 {
      background: #ffffff;
      border-color: #d9e6f7;
    }
    .subtab-group.level-1 > .subtab-row .subtab-btn {
      background: #cfe3ff;
      border-color: #79a9e4;
      font-weight: 600;
    }
    .subtab-group.level-2 > .subtab-row .subtab-btn {
      background: #e2efff;
      border-color: #9fc2e8;
    }
    .subtab-group.level-3 > .subtab-row .subtab-btn {
      background: #edf5ff;
      border-color: #b2cfea;
    }""",
    SUBTAB_BUTTON_CSS,
    """\
    .subtab-btn.active {
      background: #cfe3ff;
      border-color: #79a9e4;
      color: #16a34a;
      font-weight: 700;
    }
    .subtab-content {
      display: none;
    }
    .subtab-content.active {
      display: block;
    }
    .fig-switch {
      display: inline-flex;
      gap: 6px;
      margin: 6px 0 10px;
    }
    .fig-switch-btn {
      border: 1px solid #9fc2e8;
      border-radius: 8px;
      background: #eaf3ff;
      padding: 5px 10px;
      font-size: 12px;
      color: #1f3f61;
      cursor: pointer;
    }
    .fig-switch-btn.active {
      background: #d9ebff;
      border-color: #8db5dd;
      color: #16a34a;
      font-weight: 600;
    }
    .report-tools {
      display: flex;
      gap: 8px;
      margin-top: 8px;
      flex-wrap: wrap;
    }""",
    TOOL_BUTTON_CSS,
    """\
    .tool-btn.active {
      background: #1d4ed8;
      border-color: #1d4ed8;
      color: #ffffff;
    }
    .fig-view {
      display: none;
    }
    .fig-view.active {
      display: block;
    }""",
    LOADING_SCREEN_CSS,
    LOADING_HIDDEN_CSS,
    """\
    .loading-title {
      font-weight: 700;
      color: #1e3a5f;
      margin-bottom: 4px;
    }
    .loading-subtitle {
      color: #334e68;
      font-size: 13px;
    }
    @keyframes spin {
      to { transform: rotate(360deg); }
    }""",
))


#: Script finding the panel under a figure that holds its controls (and
#: keeping the figure's controls, whose buttons it remembers as they run:
#: :data:`CONTROL_FORMS_JS`). Pages: subject, dataset QA, dataset QC, multi-dataset QA.
CONTROLS_PANEL_JS = """\
        const wrap = plotEl ? plotEl.closest('.lazy-plot-wrap') : null;
        const panel = wrap ? wrap.querySelector('.plot-controls') : null;
        if (!panel) {
          return;
        }
        panel.innerHTML = '';
        const groups = Array.isArray(controls) ? controls : [];
        plotEl.__controls = groups;
        rememberForms(plotEl, groups);
        if (groups.length === 0) {
          panel.classList.remove('active');
          return;
        }
        panel.classList.add('active');"""


#: Script drawing a control's row of buttons under a figure (an unnamed
#: button named by its number), in ``renderExternalControls``, the button
#: the figure shows marked (the one last run on it, else the payload's
#: active one: :data:`CONTROL_FORMS_JS`). Pages: subject, dataset QA, dataset QC,
#: multi-dataset QA.
CONTROL_ROW_JS = """\
          const row = document.createElement('div');
          row.className = 'plot-control-row';
          const activeIdx = shownButton(plotEl, groups.indexOf(group), group);
          buttons.forEach((btn, idx) => {
            const bEl = document.createElement('button');
            bEl.type = 'button';
            bEl.className = 'plot-control-btn' + (idx === activeIdx ? ' active' : '');
            bEl.textContent = String((btn && btn.label) || String(idx + 1));
            bEl.addEventListener('click', () => {
              Array.from(row.querySelectorAll('.plot-control-btn')).forEach((x) => x.classList.remove('active'));
              bEl.classList.add('active');
              runPlotlyControlAction(plotEl, btn || {});
            });
            row.appendChild(bEl);
          });
          gEl.appendChild(row);
          panel.appendChild(gEl);"""


#: Script drawing a figure's controls as buttons under it, and the summary grids' plots. Pages: dataset QA, dataset QC, multi-dataset QA.
EXTERNAL_CONTROLS_JS = "\n".join((
    """\

      function renderExternalControls(plotEl, controls, kind) {""",
    CONTROLS_PANEL_JS,
    """\
        groups.forEach((group) => {
          const title = String((group && group.title) || 'Control');
          const buttons = Array.isArray(group && group.buttons) ? group.buttons : [];
          if (buttons.length === 0) {
            return;
          }
          const gEl = document.createElement('div');
          gEl.className = 'plot-control-group';

          const tEl = document.createElement('div');
          tEl.className = 'plot-control-title';
          tEl.textContent = title;
          gEl.appendChild(tEl);
""",
    CONTROL_ROW_JS,
    """\
        });
        if (typeof __psRegisterPlot === 'function') { __psRegisterPlot(plotEl, groups, kind); }
      }

      const summaryStyleState = {};
      const summaryDotMap = {1: 3.0, 2: 4.0, 3: 5.5, 4: 7.0, 5: 8.5, 6: 10.0, 7: 12.0, 8: 14.0};
      const summaryDispMap = {1: 0.00, 2: 0.02, 3: 0.04, 4: 0.06, 5: 0.08, 6: 0.10, 7: 0.12, 8: 0.14, 9: 0.16, 10: 0.18, 11: 0.20, 12: 0.22};

      function getSummaryGrids(groupId) {
        if (!groupId) return [];
        return Array.from(document.querySelectorAll(`.summary-dist-grid[data-summary-group="${groupId}"]`));
      }

      function getSummaryPlots(groupId) {
        const grids = getSummaryGrids(groupId);
        if (grids.length === 0) return [];
        const plots = [];
        grids.forEach((grid) => {
          plots.push(...Array.from(grid.querySelectorAll('.js-plotly-plot')));
        });
        return plots;
      }

      function applySummaryLineLevel(plotEl, level) {
        const lw = Number(level);
        const lineWidth = (plotEl.data || []).map((tr) => {
          const t = String((tr && tr.type) || '');
          return (t === 'scatter' || t === 'scattergl' || t === 'violin' || t === 'box') ? lw : null;
        });
        const markerLineWidth = (plotEl.data || []).map((tr) => {
          const t = String((tr && tr.type) || '');
          const mode = String((tr && tr.mode) || '');
          if (t === 'histogram') return Math.max(0.5, lw * 0.6);
          if ((t === 'scatter' || t === 'scattergl') && mode.includes('markers')) return Math.max(0.25, lw * 0.2);
          return null;
        });
        try {
          Plotly.restyle(plotEl, {'line.width': lineWidth, 'marker.line.width': markerLineWidth});
        } catch (err) {}
      }

      function applySummaryDotLevel(plotEl, level) {
        const size = Number(summaryDotMap[level] || 8.0);
        const markerSize = (plotEl.data || []).map((tr) => {
          const t = String((tr && tr.type) || '');
          const mode = String((tr && tr.mode) || '');
          return ((t === 'scatter' || t === 'scattergl') && mode.includes('markers')) ? size : null;
        });
        try {
          Plotly.restyle(plotEl, {'marker.size': markerSize});
        } catch (err) {}
      }

      function _summaryScatterIdx(plotEl) {
        const out = [];
        (plotEl.data || []).forEach((tr, idx) => {
          const t = String((tr && tr.type) || '');
          const mode = String((tr && tr.mode) || '');
          if ((t === 'scatter' || t === 'scattergl') && mode.includes('markers')) out.push(idx);
        });
        return out;
      }

      function applySummaryDotVisibility(plotEl, visibleLevel) {
        const visible = Number(visibleLevel) > 0;
        const traceVisible = (plotEl.data || []).map((tr) => {
          const t = String((tr && tr.type) || '');
          const mode = String((tr && tr.mode) || '');
          return ((t === 'scatter' || t === 'scattergl') && mode.includes('markers')) ? visible : null;
        });
        try {
          Plotly.restyle(plotEl, {'visible': traceVisible});
        } catch (err) {}
      }

      function applySummaryDisplacement(plotEl, level) {
        const shift = Number(summaryDispMap[level] ?? 0.0);
        if (!plotEl.__summaryBaseX) plotEl.__summaryBaseX = {};
        if (!plotEl.__summaryEverDisplaced) plotEl.__summaryEverDisplaced = false;
        const idxs = _summaryScatterIdx(plotEl);
        const xUpdate = [];
        const traceIdx = [];
        idxs.forEach((i) => {
          if (!plotEl.__summaryBaseX.hasOwnProperty(i)) {
            // Read the DECODED x. Plotly leaves gd.data[i].x as the raw
            // {dtype,bdata} base64 typed-array spec (Array.from() of which is
            // empty -> the dots would vanish); the decoded array is in _fullData.
            const fdX = (plotEl._fullData && plotEl._fullData[i]) ? plotEl._fullData[i].x : null;
            const rawX = (fdX != null) ? fdX : (plotEl.data[i] && plotEl.data[i].x);
            const base = (rawX != null) ? Array.from(rawX) : [];
            plotEl.__summaryBaseX[i] = base;
          }
          const base = plotEl.__summaryBaseX[i] || [];
          xUpdate.push(base.map((v) => Number(v) + shift));
          traceIdx.push(i);
        });
        if (traceIdx.length === 0) return;
        if (shift === 0.0 && !plotEl.__summaryEverDisplaced) return;
        plotEl.__summaryEverDisplaced = true;
        try {
          Plotly.restyle(plotEl, {'x': xUpdate}, traceIdx);
        } catch (err) {}
      }

      function applySummaryAxisLevel(plotEl, level) {
        const tickMap = {1: 9, 2: 10, 3: 12, 4: 14, 5: 16, 6: 18, 7: 20, 8: 22};
        const tick = Number(tickMap[level] || 14);
        const title = tick + 2;
        const layout = plotEl.layout || {};
        const axisKeys = Object.keys(layout).filter((k) => k.startsWith('xaxis') || k.startsWith('yaxis'));
        const upd = {};
        if (axisKeys.length === 0) {
          upd['xaxis.tickfont.size'] = tick;
          upd['xaxis.title.font.size'] = title;
          upd['yaxis.tickfont.size'] = tick;
          upd['yaxis.title.font.size'] = title;
        } else {
          axisKeys.forEach((k) => {
            upd[`${k}.tickfont.size`] = tick;
            upd[`${k}.title.font.size`] = title;
          });
        }
        try {
          Plotly.relayout(plotEl, upd);
        } catch (err) {}
      }
""",
))


#: Script applying a summary grid's shared levels to its figures. Pages: dataset QA, dataset QC, multi-dataset QA.
SUMMARY_STATE_JS = """\
        const state = summaryStyleState[groupId] || {line: 4, dot: 4, axis: 4, dotvis: 1, disp: 1};
        const grids = getSummaryGrids(groupId);
        const run = () => {
          const plots = getSummaryPlots(groupId);
          plots.forEach((plotEl) => {
            applySummaryLineLevel(plotEl, state.line);
            applySummaryDotLevel(plotEl, state.dot);
            applySummaryDotVisibility(plotEl, state.dotvis);
            applySummaryDisplacement(plotEl, state.disp);
            applySummaryAxisLevel(plotEl, state.axis);
          });
        };
        if (grids.length > 0) {
          Promise.all(grids.map((grid) => renderLazyInScope(grid))).then(run);
        } else {
          run();
        }"""


#: Script of a summary bar's level buttons. Pages: dataset QA, dataset QC, multi-dataset QA.
SUMMARY_BUTTON_JS = """\
              const kind = String(btn.dataset.summaryKind || '');
              const level = Number(btn.dataset.level || 4);
              if (!(kind in summaryStyleState[groupId])) return;
              summaryStyleState[groupId][kind] = level;
              const row = btn.parentElement;
              if (row) {
                Array.from(row.querySelectorAll('.plot-control-btn')).forEach((b) => b.classList.remove('active'));
              }
              btn.classList.add('active');"""


#: Script of the figure controls and of the summary grids' shared bars. Pages: dataset QC, multi-dataset QA.
CONTROLS_AND_SUMMARY_BARS_JS = "\n".join((
    EXTERNAL_CONTROLS_JS,
    """\
      function applySummaryState(groupId) {""",
    SUMMARY_STATE_JS,
    """\
      }

      function bindSummarySharedControls(scopeRoot) {
        const scope = scopeRoot || document;
        const panels = Array.from(scope.querySelectorAll('.summary-shared-controls'));
        panels.forEach((panel) => {
          if (panel.dataset.bound === '1') return;
          panel.dataset.bound = '1';
          const groupId = panel.dataset.summaryGroup;
          if (!groupId) return;
          if (!summaryStyleState[groupId]) {
            summaryStyleState[groupId] = {line: 4, dot: 4, axis: 4, dotvis: 1, disp: 1};
          }
          Array.from(panel.querySelectorAll('.plot-control-btn[data-summary-kind]')).forEach((btn) => {
            btn.addEventListener('click', () => {""",
    SUMMARY_BUTTON_JS,
    """\
              applySummaryState(groupId);
            });
          });
          applySummaryState(groupId);
          if (typeof __psRegisterSharedBar === 'function') { __psRegisterSharedBar(panel); }
        });
      }
""",
))


#: Script letting the figures of a tab that is left go. Pages: dataset QA, dataset QC, multi-dataset QA.
LAZY_TEARDOWN_JS = """\

      function teardownLazyInScope(scopeRoot) {
        if (typeof Plotly === 'undefined') return;
        const scope = scopeRoot || document;
        const placeholders = Array.from(scope.querySelectorAll('.js-lazy-plot[data-rendered="1"]'));
        placeholders.forEach((el) => {
          try {
            Plotly.purge(el);
          } catch (err) {
            // no-op
          }
          el.innerHTML = '';
          delete el.dataset.rendered;
          const wrap = el.closest('.lazy-plot-wrap');
          const panel = wrap ? wrap.querySelector('.plot-controls') : null;
          if (panel) {
            panel.innerHTML = '';
            panel.classList.remove('active');
          }
        });
      }
"""


#: Script drawing the figures of a tab when it is shown, and letting them go when it is left. Pages: dataset QA, multi-dataset QA.
LAZY_RENDER_JS = "\n".join((
    """\
      function renderLazyInScope(scopeRoot) {
        if (typeof Plotly === 'undefined') {
          return Promise.resolve();
        }
        const scope = scopeRoot || document;
        const placeholders = Array.from(scope.querySelectorAll('.js-lazy-plot'));
        const renderPromises = [];
        placeholders.forEach((el) => {
          if (el.dataset.rendered === '1') {
            return;
          }
          if (el.offsetParent === null) {
            return;
          }
          const payloadId = el.dataset.payloadId;
          const payload = getPayloadFromScript(payloadId);
          if (!payload || !payload.figure) {
            return;
          }
          try {
            const renderResult = Plotly.newPlot(el, payload.figure.data || [], payload.figure.layout || {}, payload.config || {responsive: true, displaylogo: false});
            const postRender = (renderResult && typeof renderResult.then === 'function')
              ? renderResult
              : Promise.resolve(renderResult);
            const withFrames = postRender.then(() => {
              const frames = (payload.figure && payload.figure.frames) ? payload.figure.frames : [];
              if (frames && frames.length > 0 && typeof Plotly.addFrames === 'function') {
                return Plotly.addFrames(el, frames).catch(() => undefined);
              }
              return undefined;
            }).then(() => {
              renderExternalControls(el, payload.controls || [], payload.kind || 'Other');
            });
            el.dataset.rendered = '1';
            renderPromises.push(withFrames.catch(() => undefined));
          } catch (err) {
            // no-op
          }
        });
        return renderPromises.length > 0 ? Promise.all(renderPromises).then(() => undefined) : Promise.resolve();
      }""",
    LAZY_TEARDOWN_JS,
))


#: Script of the button that hides and shows the figures' grids. Pages: dataset QA, multi-dataset QA.
GRID_TOGGLE_JS = """\
      function applyGridToPlot(plotEl, show) {
        if (typeof Plotly === 'undefined' || !plotEl) {
          return;
        }
        const layout = plotEl.layout || {};
        const axisKeys = Object.keys(layout).filter((k) => k.startsWith('xaxis') || k.startsWith('yaxis'));
        const relayoutUpdate = {};
        if (axisKeys.length === 0) {
          relayoutUpdate['xaxis.showgrid'] = show;
          relayoutUpdate['yaxis.showgrid'] = show;
        } else {
          axisKeys.forEach((k) => {
            relayoutUpdate[`${k}.showgrid`] = show;
          });
        }
        try {
          Plotly.relayout(plotEl, relayoutUpdate);
        } catch (err) {
          // no-op
        }
      }

      function applyGridState(show, scopeRoot) {
        const scope = scopeRoot || document;
        const plots = Array.from(scope.querySelectorAll('.js-plotly-plot'));
        plots.forEach((plotEl) => applyGridToPlot(plotEl, show));
      }

      function updateGridButtonState() {
        if (!gridToggleBtn) return;
        gridToggleBtn.textContent = gridsVisible ? 'Hide grids' : 'Show grids';
        gridToggleBtn.classList.toggle('active', gridsVisible);
      }

      function resizePlots(targetId) {
        if (typeof Plotly === 'undefined') {
          return Promise.resolve();
        }
        const root = document.getElementById(targetId);
        if (!root) {
          return Promise.resolve();
        }
        return renderLazyInScope(root).then(() => {
          const plots = Array.from(root.querySelectorAll('.js-plotly-plot'));
          plots.forEach((plotEl) => {
            try {
              Plotly.Plots.resize(plotEl);
            } catch (err) {
              // no-op
            }
          });
          if (!gridsVisible) {
            applyGridState(false, root);
          }
          bindSummarySharedControls(root);
        });
      }"""


#: Styles of the summary grids and their shared bars. Pages: dataset QA, dataset QC, multi-dataset QA.
SUMMARY_GRID_CSS = """\
    .summary-category-block {
      margin-top: 10px;
    }
    .summary-category-block h3 {
      margin: 0 0 8px;
      font-size: 18px;
      color: #1f3f63;
    }
    .summary-dist-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(300px, 1fr));
      gap: 12px;
      margin-top: 6px;
    }
    .summary-dist-card {
      border: 1px solid #d9e7f8;
      border-radius: 10px;
      padding: 8px;
      background: #fbfdff;
      min-width: 0;
    }
    .summary-card-meta {
      font-size: 12px;
      font-weight: 700;
      color: #244466;
      background: #eef6ff;
      border: 1px solid #d3e6fb;
      border-radius: 7px;
      padding: 5px 8px;
      margin-bottom: 6px;
    }
    .summary-shared-controls {
      margin-top: 10px;
      padding: 10px 12px 12px;
      border: 1px solid #c7dbf2;
      border-radius: 10px;
      background: #f4f9ff;
    }
    .summary-shared-note {
      margin: 8px 2px 12px;
      font-size: 13px;
      line-height: 1.45;
      color: #2a425f;
    }"""


#: The first page styles (body, headings, sections). Pages: dataset QA, multi-dataset QA.
PAGE_CSS = """\
  <style>
    body {
      font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
      margin: 0;
      color: #1a1a1a;
      background: linear-gradient(135deg, #f6fbff, #edf6ff 45%, #f9fcff);
      transition: background 0.25s ease, color 0.25s ease;
    }
    main {
      max-width: 1360px;
      margin: 0 auto;
      padding: 28px 24px 56px;
    }
    h1, h2, h3, h4 { margin: 0 0 10px; }
    h1 { font-size: 30px; letter-spacing: 0.2px; }
    h2 { margin-top: 24px; font-size: 22px; }
    h3 { margin-top: 12px; font-size: 18px; }
    h4 { margin-top: 14px; font-size: 15px; color: #284b63; }
    .report-header {
      display: flex;
      gap: 14px;
      align-items: flex-start;
      justify-content: space-between;
      flex-wrap: wrap;
    }
    section {
      background: rgba(255, 255, 255, 0.90);
      border: 1px solid #dce9f7;
      border-radius: 14px;
      padding: 16px 16px 10px;
      margin-top: 16px;
      box-shadow: 0 6px 24px rgba(5, 45, 79, 0.06);
    }
    .metric-block {
      border-top: 1px solid #e7eef8;
      margin-top: 14px;
      padding-top: 12px;
    }"""


#: Styles of preformatted text and tables. Pages: dataset QA, multi-dataset QA.
TABLE_CSS = """\
    pre {
      white-space: pre-wrap;
      background: #f4f8fd;
      border: 1px solid #d8e4f3;
      border-radius: 8px;
      padding: 10px;
      font-size: 12px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      margin-top: 8px;
      font-size: 13px;
    }
    th, td {
      border: 1px solid #d5e3f3;
      padding: 7px 8px;
      text-align: left;
      vertical-align: top;
    }
    th { background: #eef5fd; }"""


#: Script switching a figure between its raw and normalized views. Pages: dataset QA, multi-dataset QA.
FIGURE_VARIANT_JS = """\
      function activateFigVariant(toggleId, targetId) {
        const root = document.querySelector(`.fig-switch[data-fig-toggle="${toggleId}"]`);
        if (!root) return;
        const btns = Array.from(root.querySelectorAll('.fig-switch-btn'));
        btns.forEach(b => b.classList.toggle('active', b.dataset.target === targetId));
        const raw = document.getElementById(`${toggleId}-raw`);
        const norm = document.getElementById(`${toggleId}-norm`);
        if (raw) raw.classList.toggle('active', `${toggleId}-raw` === targetId);
        if (norm) norm.classList.toggle('active', `${toggleId}-norm` === targetId);
        const activeView = document.getElementById(targetId);
        if (activeView) {
          renderLazyInScope(activeView);
        }
        const activeTop = tabs.find(t => t.classList.contains('active'));
        if (activeTop) {
          window.requestAnimationFrame(() => resizePlots(activeTop.id));
        }
      }"""


#: Script giving a channel x epoch map the combination of its two controls
#: (meg_qc.plotting.meg_qc_dataset_plots, M3.1i): a "Heat" button holds its
#: variant in both channel orders, sorted in its args (none for the variant
#: the map is drawn with: the map's own data, kept here when it is drawn,
#: rememberForms) and natural in its args2; a "Channels" button is a skip
#: button holding its order (0 sorted, 1 natural) and the axis title it
#: names. The map keeps the variant and the order it shows, so each button
#: gives its choice with the other's (controlInForm: what a button runs).
#: Every figure remembers, per control, the button last run on it, its own
#: or the Plot settings panel's (rememberRun, numbered by controlRuns): a
#: figure drawn again after its tab was left shows what it showed (its data
#: is the payload its controls changed), and its buttons are marked as it
#: shows them (shownButton); ranSince tells the panel whether a figure ran a
#: control after the panel's choice was made. A control run on a figure that
#: is not drawn does nothing (PLOTLY_CONTROL_RUN_JS).
#: Pages: subject, dataset QA, dataset QC, multi-dataset QA.
CONTROL_FORMS_JS = """\

      var controlRuns = 0;

      function nextControlRun() {
        controlRuns += 1;
        return controlRuns;
      }

      function rememberRun(plotEl, control) {
        (plotEl.__controls || []).forEach((group, index) => {
          const button = ((group && group.buttons) || []).indexOf(control);
          if (button >= 0) {
            (plotEl.__ran || (plotEl.__ran = {}))[index] = {button: button, run: nextControlRun()};
          }
        });
      }

      function shownButton(plotEl, index, group) {
        const ran = (plotEl.__ran || {})[index];
        if (ran) {
          return ran.button;
        }
        return Number.isFinite(Number(group.active)) ? Number(group.active) : 0;
      }

      function ranSince(plotEl, index, run) {
        const ran = (plotEl.__ran || {})[index];
        return Boolean(ran) && ran.run > run;
      }

      function rememberForms(plotEl, groups) {
        if (!plotEl || plotEl.__forms) {
          return;
        }
        const group = groups.find((g) => g && Array.isArray(g.buttons)
          && g.buttons.some((b) => b && Array.isArray(b.args2)));
        if (!group) {
          return;
        }
        const shown = group.buttons[Number(group.active) || 0];
        const update = shown.args2[0] || {};
        const traces = shown.args2[1];
        const own = {};
        Object.keys(update).forEach((key) => {
          own[key] = traces.map((i) => ((plotEl.data || [])[i] || {})[key]);
        });
        plotEl.__forms = {button: shown, order: 0, own: [own, traces]};
      }

      function controlInForm(plotEl, control) {
        const forms = plotEl.__forms;
        const choosesOrder = control.method === 'skip' && Array.isArray(control.args);
        if (!forms || !(choosesOrder || Array.isArray(control.args2))) {
          return control;
        }
        if (choosesOrder) {
          forms.order = Number(control.args[0]) || 0;
        } else {
          forms.button = control;
        }
        const button = forms.button;
        const first = (button.args || []).length ? button.args : forms.own;
        const [update, traces] = forms.order === 1 ? button.args2 : first;
        return choosesOrder
          ? {method: 'update', args: [update, control.args[1] || {}, traces]}
          : {method: 'restyle', args: [update, traces]};
      }"""


#: Script running a control button's Plotly method (a channel x epoch map's
#: buttons through controlInForm, :data:`CONTROL_FORMS_JS`; a skip button
#: runs nothing), on a figure that is drawn, remembering it as the button
#: the figure shows. Pages: subject, dataset QA, dataset QC, multi-dataset QA.
PLOTLY_CONTROL_RUN_JS = """\
        if (!plotEl.data) {
          return;
        }
        rememberRun(plotEl, control);
        control = controlInForm(plotEl, control);
        const method = String(control.method || 'restyle').toLowerCase();
        const args = Array.isArray(control.args) ? control.args : [];
        try {
          if (method === 'skip') {
            return;
          } else if (method === 'relayout') {
            Plotly.relayout(plotEl, ...(args || []));
          } else if (method === 'update') {
            Plotly.update(plotEl, ...(args || []));
          } else {
            Plotly.restyle(plotEl, ...(args || []));
          }
        } catch (err) {
          // no-op
        }"""


#: Script running one control button on its figure. Pages: subject, dataset QA, dataset QC.
PLOTLY_CONTROL_ACTION_JS = "\n".join((
    CONTROL_FORMS_JS,
    """\

      function runPlotlyControlAction(plotEl, control) {
        if (!plotEl || !control || typeof Plotly === 'undefined') {
          return;
        }""",
    PLOTLY_CONTROL_RUN_JS,
    """\
      }""",
))


#: Script switching the panels of a sub-tab group. Pages: dataset QA, dataset QC, multi-dataset QA.
SUBTAB_SWITCH_JS = """\
        const subButtons = Array.from(document.querySelectorAll(`.subtab-btn[data-tab-group="${groupId}"]`));
        const subPanels = Array.from(document.querySelectorAll(`.subtab-content[data-tab-group="${groupId}"]`));
        const prevPanel = subPanels.find((p) => p.classList.contains('active'));
        if (prevPanel && prevPanel.id !== targetId) {
          teardownLazyInScope(prevPanel);
        }
        subPanels.forEach(p => p.classList.toggle('active', p.id === targetId));
        subButtons.forEach(b => b.classList.toggle('active', b.dataset.target === targetId));
        const activePanel = document.getElementById(targetId);"""


#: Script activating a sub-tab. Pages: dataset QA, multi-dataset QA.
SUBTAB_JS = "\n".join((
    """\
      function activateSubtab(groupId, targetId) {""",
    SUBTAB_SWITCH_JS,
    """\
        if (activePanel) {
          renderLazyInScope(activePanel);
        }
        const activeTop = tabs.find(t => t.classList.contains('active'));
        if (activeTop) {
          window.requestAnimationFrame(() => resizePlots(activeTop.id));
        }
      }""",
))


#: Script activating the first sub-tab of every group when the page opens. Pages: dataset QA, multi-dataset QA.
SUBTAB_START_JS = """\
      const subButtonsAll = Array.from(document.querySelectorAll('.subtab-btn'));
      const seenGroups = new Set();
      subButtonsAll.forEach(btn => {
        const groupId = btn.dataset.tabGroup;
        if (!groupId) {
          return;
        }
        btn.addEventListener('click', () => activateSubtab(groupId, btn.dataset.target));
        seenGroups.add(groupId);
      });
      seenGroups.forEach(groupId => {
        const firstBtn = document.querySelector(`.subtab-btn[data-tab-group="${groupId}"]`);
        if (firstBtn) {
          activateSubtab(groupId, firstBtn.dataset.target);
        }
      });
      bindSummarySharedControls(document);"""


#: The loading screen, and the start of the page's header. Pages: dataset QA, multi-dataset QA.
LOADING_SCREEN_HTML = """\
  <div id="report-loading-overlay" class="loading-overlay">
    <div class="loading-card">
      <div class="loading-spinner"></div>
      <div class="loading-title">Loading QA report</div>
      <div class="loading-subtitle">Rendering visible figures...</div>
    </div>
  </div>
  <main>
    <section>
      <div class="report-header">
        <div>"""


#: Script redrawing figures when the window changes size, and when the page opens. Pages: dataset QA, multi-dataset QA.
RESIZE_AND_OPEN_JS = """\
      window.addEventListener('resize', () => {
        const active = tabs.find(t => t.classList.contains('active'));
        if (active) {
          resizePlots(active.id);
        }
      });
      window.requestAnimationFrame(() => {
        const active = tabs.find(t => t.classList.contains('active'));
        const renderPromise = active ? resizePlots(active.id) : Promise.resolve();
        renderPromise.then(() => {
          window.setTimeout(hideLoadingOverlay, 120);
        }).catch(() => {
          hideLoadingOverlay();
        });
      });"""


#: Script hiding the loading screen. Pages: dataset QA, multi-dataset QA.
HIDE_LOADING_JS = """\

      function hideLoadingOverlay() {
        if (!loadingOverlay || loadingOverlay.dataset.hidden === '1') {
          return;
        }
        loadingOverlay.dataset.hidden = '1';
        loadingOverlay.classList.add('hidden');
        window.setTimeout(() => {
          if (loadingOverlay && loadingOverlay.parentNode) {
            loadingOverlay.parentNode.removeChild(loadingOverlay);
          }
        }, 260);
      }"""


#: Script activating a top tab. Pages: dataset QA, multi-dataset QA.
TAB_ACTIVATE_JS = """\
      function activate(targetId) {
        const activePrev = tabs.find(t => t.classList.contains('active'));
        if (activePrev && activePrev.id !== targetId) {
          teardownLazyInScope(activePrev);
        }
        tabs.forEach(t => t.classList.toggle('active', t.id === targetId));
        buttons.forEach(b => b.classList.toggle('active', b.dataset.target === targetId));
        window.requestAnimationFrame(() => {
          resizePlots(targetId).then(() => {
            window.setTimeout(() => resizePlots(targetId), 120);
          });
        });
      }"""


#: The start of every page, before its title. Pages: subject, dataset QA, dataset QC, multi-dataset QA.
HTML_HEAD_START = """\
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />"""


#: The report tools (the grids button). Pages: dataset QA, dataset QC, multi-dataset QA.
REPORT_TOOLS_HTML = """\
      <div class="report-tools">
        <button id="grid-toggle-btn" class="tool-btn active" type="button">Hide grids</button>
      </div>"""


def tab_row_html(tab_buttons: str) -> str:
    """The row of the page's top tab buttons. Pages: subject, dataset QA,
    dataset QC, multi-dataset QA. (The tabs' panels and the figures' payloads
    are written into the page by the page itself: passed through here they
    would be copied once more, and they are most of a page's size.)"""
    return f"""\
      <div class="tab-row">
        {tab_buttons}
      </div>"""


#: The end of the page's body, after its tabs' panels. Pages: subject, dataset QA, dataset QC, multi-dataset QA.
BODY_END_HTML = """\
    </section>
  </main>"""


#: withPlotTemplate up to its last line (:data:`PLOT_TEMPLATE_JS`).
_TEMPLATE_PUT_BACK_JS = """\
      function withPlotTemplate(payload) {
        const layout = payload && payload.figure ? payload.figure.layout : null;
        if (layout && typeof layout.template === 'string') {
          const templateEl = document.getElementById(layout.template);
          if (templateEl && templateEl.textContent) {
            layout.template = JSON.parse(templateEl.textContent);
          } else {
            delete layout.template;
          }
        }"""

#: Script putting back into a figure's traces and the data updates of its
#: controls (their args and args2) the channel names its payload holds once (rowLabels,
#: meg_qc.plotting.row_labels): a customdata that names a list of them
#: ({"rowLabels": <its index>}) gets a copy of it, and one that also gives its
#: columns ({"rowLabels": i, "columns": n}) its rows, each name repeated n
#: times, so every hover and every control gives what it gave.
ROW_LABELS_JS = """\
      function withRowLabels(payload) {
        const lists = payload ? payload.rowLabels : null;
        if (!Array.isArray(lists)) {
          return payload;
        }
        const putBack = (value) => {
          if (!value || typeof value !== 'object' || Array.isArray(value) || typeof value.rowLabels !== 'number') {
            return value;
          }
          const names = lists[value.rowLabels];
          if (typeof value.columns !== 'number') {
            return names.slice();
          }
          return names.map((name) => new Array(value.columns).fill(name));
        };
        ((payload.figure && payload.figure.data) || []).forEach((trace) => {
          if (trace && 'customdata' in trace) {
            trace.customdata = putBack(trace.customdata);
          }
        });
        (payload.controls || []).forEach((control) => {
          ((control && control.buttons) || []).forEach((button) => {
            const method = button ? button.method : null;
            [button && button.args, button && button.args2].forEach((args) => {
              const update = (method === 'restyle' || method === 'update') && Array.isArray(args) ? args[0] : null;
              if (update && typeof update === 'object' && Array.isArray(update.customdata)) {
                update.customdata = update.customdata.map(putBack);
              }
            });
          });
        });
        delete payload.rowLabels;
        return payload;
      }"""

#: Script putting a figure's plot template back into it: a page holds each
#: template once, in a script element of its own (class plot-template), and a
#: payload names it in its layout's template (meg_qc.plotting.lazy_figures).
#: A payload whose template is not named is drawn as it is. Its channel names
#: stored once are put back too (:data:`ROW_LABELS_JS`).
PLOT_TEMPLATE_JS = "\n".join((_TEMPLATE_PUT_BACK_JS, """\
        return withRowLabels(payload);
      }"""))

#: Script putting back into a figure's traces the arrays its payload holds
#: once (the report option values_once, meg_qc.plotting.shared_values): a
#: property that names one ({"sharedArray": <its index>}) gets a copy of it
#: of its own, so every trace is drawn from the values it had.
SHARED_ARRAYS_JS = """\
      function withSharedArrays(payload) {
        const shared = payload ? payload.sharedArrays : null;
        if (!Array.isArray(shared)) {
          return payload;
        }
        const putBack = (holder) => {
          Object.keys(holder).forEach((key) => {
            const value = holder[key];
            if (!value || typeof value !== 'object' || Array.isArray(value)) {
              return;
            }
            const names = Object.keys(value);
            if (names.length === 1 && names[0] === 'sharedArray') {
              holder[key] = JSON.parse(JSON.stringify(shared[value.sharedArray]));
            } else {
              putBack(value);
            }
          });
        };
        ((payload.figure && payload.figure.data) || []).forEach(putBack);
        delete payload.sharedArrays;
        return payload;
      }"""

#: The first line of the page's script.
_SCRIPT_OPEN_JS = """\
  <script>
    (function() {"""

#: The start of the page's script, after the figures' payloads, with the
#: script putting a figure's template and channel names back (every page
#: reads its payloads through it). Pages: subject, dataset QA, dataset QC,
#: multi-dataset QA.
SCRIPT_START_JS = "\n".join((_SCRIPT_OPEN_JS, ROW_LABELS_JS, PLOT_TEMPLATE_JS))

#: The start of the script of a page whose payloads store shared arrays once:
#: withPlotTemplate also puts them back (:data:`SHARED_ARRAYS_JS`).
SCRIPT_START_VALUES_ONCE_JS = "\n".join((_SCRIPT_OPEN_JS, ROW_LABELS_JS, SHARED_ARRAYS_JS, _TEMPLATE_PUT_BACK_JS, """\
        return withSharedArrays(withRowLabels(payload));
      }"""))


def script_start_js(values_once: bool = False) -> str:
    """The start of a page's script: :data:`SCRIPT_START_VALUES_ONCE_JS` for
    a page whose payloads store shared arrays once (the report option
    ``values_once``), else :data:`SCRIPT_START_JS`. Pages: subject, dataset
    QA, dataset QC, multi-dataset QA."""
    return SCRIPT_START_VALUES_ONCE_JS if values_once else SCRIPT_START_JS


def styles_end_and_loading_html(settings_css: str, plot_settings_css: str, plot_settings_html: str) -> str:
    """The last styles of a dataset QA page (figures, tabs and the loading
    screen, then the Settings tab's ``settings_css`` and the Plot settings
    panel's ``plot_settings_css``), the start of its body with the Plot
    settings panel (``plot_settings_html``), and its loading screen. Pages:
    dataset QA, multi-dataset QA."""
    return "\n".join((
        FIGURE_TAB_LOADING_CSS,
        settings_css,
        plot_settings_css,
        "  </style>",
        "</head>",
        "<body>",
        f"  {plot_settings_html}",
        LOADING_SCREEN_HTML,
    ))


#: The page script's first names: the tabs, the grids button, the loading screen, the figures already read.
#: Pages: dataset QA, dataset QC, multi-dataset QA.
PAGE_SCRIPT_VARIABLES_JS = """\
      const buttons = Array.from(document.querySelectorAll('.tab-btn'));
      const tabs = Array.from(document.querySelectorAll('.tab-content'));
      const gridToggleBtn = document.getElementById('grid-toggle-btn');
      const loadingOverlay = document.getElementById('report-loading-overlay');
      const lazyPayloadCache = {};
      let gridsVisible = true;"""
