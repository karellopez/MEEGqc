"""What the dataset-level report pages share with each other (M3.3).

The subject report is built by :mod:`meg_qc.report` (the report package:
:func:`meg_qc.report.build.make_subject_reports`). What stays here serves the
dataset QA and QC and the multi-dataset QA and QC pages until their own steps
replace them: the settings snapshot an analysis's reports show
(:func:`latest_settings_snapshot`) and the "Plot settings" panel of those
pages (its style, markup and script).
"""
from typing import Optional

from meg_qc.outputs import Found, Inventory, newest_first, select


def latest_settings_snapshot(inventory: Inventory) -> Optional[Found]:
    """The settings copy the analysis's calculation saved last: the one whose
    name carries the latest date and time (decision D10: a copied folder
    changes the files' modification times, not their names). None when the
    analysis holds none."""
    snapshots = newest_first(select(inventory, "used_settings"))
    return snapshots[0] if snapshots else None


# ===========================================================================
# "Plot settings" master panel (issue #136): set a display control once and
# apply it to every plot in the report that shares that control. These are
# PLAIN strings (not f-strings) so their braces are literal; they are injected
# into the report f-strings via {_PLOT_SETTINGS_CSS/HTML/JS} placeholders. The
# JS reuses the existing per-figure primitive runPlotlyControlAction and hooks
# renderExternalControls via __psRegisterPlot; what it lists of the figures is
# read from the page's element of class plot-settings
# (meg_qc.plotting.settings_panel), never from their payloads.
# Controls are deduplicated by their title (the value infer_updatemenu_title
# assigns), so a control common to many plots appears once and drives them all.
# ===========================================================================
_PLOT_SETTINGS_CSS = """
    .ps-open-btn { position: fixed; top: 12px; right: 14px; z-index: 1200;
      padding: 7px 12px; border-radius: 8px; border: 1px solid rgba(0,0,0,0.15);
      background: #2b6cb0; color: #fff; font-size: 13px; font-weight: 600;
      cursor: pointer; box-shadow: 0 2px 6px rgba(0,0,0,0.18); }
    .ps-open-btn:hover { background: #2c5282; }
    .ps-overlay { position: fixed; inset: 0; background: rgba(0,0,0,0.35);
      display: none; z-index: 1300; }
    .ps-overlay.open { display: block; }
    .ps-dialog { position: absolute; top: 0; right: 0; height: 100%; width: 340px;
      max-width: 90vw; background: #fff; box-shadow: -4px 0 18px rgba(0,0,0,0.2);
      padding: 16px 18px; overflow-y: auto; box-sizing: border-box; }
    .ps-head { display: flex; align-items: center; justify-content: space-between;
      margin-bottom: 4px; }
    .ps-head-title { font-size: 16px; font-weight: 700; }
    .ps-close { border: none; background: transparent; font-size: 22px; line-height: 1;
      cursor: pointer; color: #444; }
    .ps-note { font-size: 12px; color: #666; margin: 2px 0 12px; }
    .ps-scope-wrap { display: flex; align-items: center; gap: 8px; margin: 4px 0 14px;
      padding-bottom: 12px; border-bottom: 1px solid rgba(0,0,0,0.1); }
    .ps-scope-label { font-size: 12px; font-weight: 600; color: #333; }
    .ps-scope { flex: 1; padding: 5px 8px; border-radius: 6px; border: 1px solid rgba(0,0,0,0.2);
      background: #fff; font-size: 13px; }
    .ps-group { margin-bottom: 14px; }
    .ps-title { font-size: 12px; font-weight: 600; color: #333; margin-bottom: 2px; }
    .ps-hint { font-size: 11px; color: #8a94a0; font-style: italic; margin-bottom: 5px; }
    .ps-row { display: flex; flex-wrap: wrap; gap: 6px; }
    .ps-btn { padding: 5px 10px; border-radius: 6px; border: 1px solid rgba(0,0,0,0.15);
      background: #f4f6f8; font-size: 12px; cursor: pointer; }
    .ps-btn:hover { background: #e9edf1; }
    .ps-btn.active { background: #2b6cb0; color: #fff; border-color: #2b6cb0; }
    .ps-empty { font-size: 13px; color: #777; }
"""

_PLOT_SETTINGS_HTML = """
  <button id="plot-settings-btn" type="button" class="ps-open-btn"
          title="Adjust display options for all plots at once">Plot settings</button>
  <div id="plot-settings-overlay" class="ps-overlay">
    <div class="ps-dialog" role="dialog" aria-label="Plot settings">
      <div class="ps-head">
        <span class="ps-head-title">Plot settings</span>
        <button id="plot-settings-close" type="button" class="ps-close" aria-label="Close">&times;</button>
      </div>
      <p class="ps-note">Set a display option once and apply it to many plots. Choose a scope, then pick a value: "All plots" sets the option on every plot type that has it; a specific plot type changes only those. Under "All plots" each option notes which plot types it belongs to. Choices are remembered.</p>
      <div id="plot-settings-body" class="ps-body"></div>
    </div>
  </div>
"""

_PLOT_SETTINGS_JS = """
      // ---- Plot settings master panel: General (all plots) + per-plot-kind ----
      var __psRegistry = [];   // [{plotEl, groups, kind}]
      var __psMaster = {};     // plot kind -> {control title -> chosen label}
      var __psScope = '*';     // scope selected in the panel ('*' = All plots / general)
      var __psMade = {};       // plot kind -> {control title -> the control run at which the choice was made}
      var __PS_STORAGE_KEY = 'meegqc-plot-settings';

      function __psSave() {
        // Persist choices in the browser so reopening the report keeps them.
        // localStorage can be disabled for local files in some browsers; never
        // let that break the report.
        try { localStorage.setItem(__PS_STORAGE_KEY, JSON.stringify(__psMaster)); } catch (e) {}
      }
      function __psLoad() {
        try {
          var raw = localStorage.getItem(__PS_STORAGE_KEY);
          if (raw) { var obj = JSON.parse(raw); if (obj && typeof obj === 'object') __psMaster = obj; }
        } catch (e) {}
        // Older reports stored a separate '*' (general) bucket; the general scope
        // now writes straight into each kind's bucket, so drop any stale one.
        if (__psMaster && __psMaster['*']) { delete __psMaster['*']; }
      }

      // A button's label without the spaces some figures pad it with to widen
      // the button ("   3   "), so a choice made on one plot finds the same
      // button on every other.
      function __psLabel(x) { return String(x || '').trim(); }
      function __psFindButton(group, label) {
        var btns = (group && Array.isArray(group.buttons)) ? group.buttons : [];
        for (var i = 0; i < btns.length; i++) {
          if (__psLabel(btns[i] && btns[i].label) === __psLabel(label)) return btns[i];
        }
        return null;
      }
      function __psSyncPerPlot(plotEl, title, label) {
        var wrap = plotEl ? plotEl.closest('.lazy-plot-wrap') : null;
        var panel = wrap ? wrap.querySelector('.plot-controls') : null;
        if (!panel) return;
        Array.prototype.forEach.call(panel.querySelectorAll('.plot-control-group'), function(gEl) {
          var t = gEl.querySelector('.plot-control-title');
          if (!t || t.textContent !== title) return;
          Array.prototype.forEach.call(gEl.querySelectorAll('.plot-control-btn'), function(b) {
            if (__psLabel(b.textContent) === __psLabel(label)) b.classList.add('active'); else b.classList.remove('active');
          });
        });
      }
      // Effective label for a control on a plot of a given kind. Choices live in
      // per-kind buckets; the general scope writes the SAME value into every kind
      // that has the control (see __psSetChoice), so general and per-kind always
      // agree instead of masking each other.
      function __psEffective(kind, title) {
        var byKind = __psMaster[kind];
        return (byKind && byKind[title] !== undefined) ? byKind[title] : undefined;
      }
      // When the choice for a control was made: a control run (ranSince),
      // 0 for a choice saved on an earlier visit.
      function __psMadeAt(kind, title) {
        return (__psMade[kind] && __psMade[kind][title]) || 0;
      }
      // A figure is given the choice unless it ran that control since the
      // choice was made (its reader's own later choice, which a figure drawn
      // again keeps).
      function __psApplyEntryTitle(entry, title) {
        var label = __psEffective(entry.kind, title);
        if (label === undefined) return;
        var groups = entry.groups || [];
        for (var i = 0; i < groups.length; i++) {
          if (String((groups[i] && groups[i].title) || '') !== title) continue;
          var btn = __psFindButton(groups[i], label);
          if (btn && entry.apply) { entry.apply(title, label); }
          else if (btn && !ranSince(entry.plotEl, i, __psMadeAt(entry.kind, title))) {
            runPlotlyControlAction(entry.plotEl, btn); __psSyncPerPlot(entry.plotEl, title, label);
          }
          return;
        }
      }
      function __psApplyEntryAll(entry) {
        (entry.groups || []).forEach(function(g) { __psApplyEntryTitle(entry, String((g && g.title) || '')); });
      }
      function __psRegisterPlot(plotEl, groups, kind) {
        var entry = { plotEl: plotEl, groups: Array.isArray(groups) ? groups : [], kind: kind || 'Other' };
        __psRegistry.push(entry);
        __psApplyEntryAll(entry);
      }
      // A summary grid (the small strip plots of the summary distributions) is
      // set by ONE shared bar, not a bar per plot. The bar takes part in the
      // Plot settings as a figure does: its controls are among the panel's
      // options, under its plot kind, and a choice made in the panel (or saved
      // from an earlier visit) presses the bar's matching button, which
      // restyles every plot of the grid.
      function __psBarControls(bar) {
        var groups = [];
        Array.prototype.forEach.call(bar.querySelectorAll('.plot-control-group'), function(gEl) {
          var t = gEl.querySelector('.plot-control-title');
          var buttons = Array.prototype.map.call(gEl.querySelectorAll('.plot-control-btn'), function(b) {
            return { label: __psLabel(b.textContent) };
          });
          if (t && buttons.length) groups.push({ title: String(t.textContent || ''), buttons: buttons });
        });
        return groups;
      }
      function __psSharedBars() {
        return Array.prototype.map.call(document.querySelectorAll('.summary-shared-controls'), function(bar) {
          return { kind: bar.dataset.kind || 'Distribution', controls: __psBarControls(bar) };
        });
      }
      // Everything that can be set: the figures' controls and the shared bars.
      function __psSources() { return __psFigureControls().concat(__psSharedBars()); }
      function __psRegisterSharedBar(bar) {
        if (!bar || bar.dataset.psRegistered === '1') return;
        bar.dataset.psRegistered = '1';
        var entry = {
          plotEl: bar, groups: __psBarControls(bar), kind: bar.dataset.kind || 'Distribution',
          apply: function(title, label) {
            Array.prototype.forEach.call(bar.querySelectorAll('.plot-control-group'), function(gEl) {
              var t = gEl.querySelector('.plot-control-title');
              if (!t || t.textContent !== title) return;
              Array.prototype.forEach.call(gEl.querySelectorAll('.plot-control-btn'), function(b) {
                if (__psLabel(b.textContent) === __psLabel(label) && !b.classList.contains('active')) b.click();
              });
            });
          }
        };
        __psRegistry.push(entry);
        __psApplyEntryAll(entry);
      }
      // Which plot kinds expose a control with a given title (read from what
      // the page lists of every figure, so it covers plots that have not lazily
      // rendered yet). Used to
      // fan the general scope out to every relevant kind and to annotate titles.
      function __psTitleKinds() {
        var map = {};
        __psSources().forEach(function(p) {
          var kind = p.kind || 'Other';
          (Array.isArray(p.controls) ? p.controls : []).forEach(function(g) {
            var t = String((g && g.title) || 'Control');
            (map[t] || (map[t] = {}))[kind] = 1;
          });
        });
        var out = {};
        Object.keys(map).forEach(function(t) { out[t] = Object.keys(map[t]).sort(); });
        return out;
      }
      function __psSetChoice(scope, title, label) {
        var made = nextControlRun();
        if (scope === '*') {
          // General = one shared value applied to EVERY plot kind that has this
          // control, so it is never masked by a per-kind choice and the two
          // views stay in sync.
          (__psTitleKinds()[title] || []).forEach(function(k) {
            (__psMaster[k] || (__psMaster[k] = {}))[title] = label;
            (__psMade[k] || (__psMade[k] = {}))[title] = made;
          });
        } else {
          (__psMaster[scope] || (__psMaster[scope] = {}))[title] = label;
          (__psMade[scope] || (__psMade[scope] = {}))[title] = made;
        }
        __psSave();
        __psRegistry.forEach(function(entry) { __psApplyEntryTitle(entry, title); });
      }
      // A button is active in the general scope only when every kind that has the
      // control agrees on the label; in a per-kind scope when that kind holds it.
      function __psIsActive(scope, title, label) {
        if (scope === '*') {
          var kinds = __psTitleKinds()[title] || [];
          return kinds.length > 0 && kinds.every(function(k) {
            return __psMaster[k] && __psMaster[k][title] === label;
          });
        }
        return !!(__psMaster[scope] && __psMaster[scope][title] === label);
      }
      // What the panel lists of each figure of the page with controls (its kind,
      // its controls' titles and buttons' labels), in the page's order: read
      // from the page's element of class plot-settings, written once when the
      // page was built, never from the figures' payloads, so opening the panel
      // parses none of them.
      var __psListed = null;
      function __psFigureControls() {
        if (__psListed === null) {
          var listedEl = document.querySelector("script.plot-settings[type='application/json']");
          try { __psListed = listedEl ? JSON.parse(listedEl.textContent) : {}; } catch (e) { __psListed = {}; }
        }
        var entries = Array.isArray(__psListed.entries) ? __psListed.entries : [];
        var of = (__psListed.of && typeof __psListed.of === 'object') ? __psListed.of : {};
        var out = [];
        Array.prototype.forEach.call(document.querySelectorAll('.js-lazy-plot'), function(el) {
          var id = el.dataset.payloadId;
          if (id && Object.prototype.hasOwnProperty.call(of, id) && entries[of[id]]) out.push(entries[of[id]]);
        });
        return out;
      }
      // Every figure kind that carries at least one adjustable control becomes a
      // scope in the panel (a per-kind choice overrides the general one).
      function __psKinds() {
        var seen = {}; var order = [];
        __psSources().forEach(function(p) {
          var groups = Array.isArray(p.controls) ? p.controls : [];
          var k = p.kind || 'Other';
          if (groups.length && !seen[k]) { seen[k] = 1; order.push(k); }
        });
        return order;
      }
      function __psCollectUnique(scope) {
        var byTitle = {}; var order = [];
        __psSources().forEach(function(p) {
          var kind = p.kind || 'Other';
          if (scope !== '*' && kind !== scope) return;
          (Array.isArray(p.controls) ? p.controls : []).forEach(function(g) {
            var title = String((g && g.title) || 'Control');
            if (!byTitle[title]) { byTitle[title] = []; order.push(title); }
            var seen = byTitle[title];
            (Array.isArray(g.buttons) ? g.buttons : []).forEach(function(b) {
              var lab = __psLabel(b && b.label);
              if (lab && seen.indexOf(lab) === -1) seen.push(lab);
            });
          });
        });
        return order.map(function(t) { return { title: t, labels: byTitle[t] }; });
      }
      function __psRenderControls() {
        var cont = document.getElementById('ps-controls');
        if (!cont) return;
        cont.innerHTML = '';
        var unique = __psCollectUnique(__psScope);
        if (unique.length === 0) { cont.innerHTML = "<p class='ps-empty'>No adjustable options for this selection.</p>"; return; }
        var titleKinds = (__psScope === '*') ? __psTitleKinds() : null;
        unique.forEach(function(ctrl) {
          var g = document.createElement('div'); g.className = 'ps-group';
          var t = document.createElement('div'); t.className = 'ps-title'; t.textContent = ctrl.title; g.appendChild(t);
          // In the general scope, name the plot type(s) each control belongs to
          // (e.g. "3D cap display" is only in Topography 3D) so the merged list
          // is understandable.
          if (titleKinds) {
            var kinds = titleKinds[ctrl.title] || [];
            if (kinds.length) {
              var h = document.createElement('div'); h.className = 'ps-hint';
              h.textContent = (kinds.length === 1 ? 'Only in ' : 'In ') + kinds.join(', ');
              g.appendChild(h);
            }
          }
          var row = document.createElement('div'); row.className = 'ps-row';
          ctrl.labels.forEach(function(label) {
            var b = document.createElement('button'); b.type = 'button';
            b.className = 'ps-btn' + (__psIsActive(__psScope, ctrl.title, label) ? ' active' : '');
            b.textContent = label;
            b.addEventListener('click', function() {
              __psSetChoice(__psScope, ctrl.title, label);
              Array.prototype.forEach.call(row.querySelectorAll('.ps-btn'), function(x) { x.classList.remove('active'); });
              b.classList.add('active');
            });
            row.appendChild(b);
          });
          g.appendChild(row); cont.appendChild(g);
        });
      }
      function __psBuildPanel() {
        var body = document.getElementById('plot-settings-body');
        if (!body) return;
        body.innerHTML = '';
        var wrap = document.createElement('div'); wrap.className = 'ps-scope-wrap';
        var lbl = document.createElement('label'); lbl.className = 'ps-scope-label'; lbl.setAttribute('for', 'ps-scope');
        lbl.textContent = 'Apply to';
        var sel = document.createElement('select'); sel.className = 'ps-scope'; sel.id = 'ps-scope';
        var optAll = document.createElement('option'); optAll.value = '*'; optAll.textContent = 'All plots (general)';
        sel.appendChild(optAll);
        __psKinds().forEach(function(k) {
          var o = document.createElement('option'); o.value = k; o.textContent = k; sel.appendChild(o);
        });
        sel.value = __psScope;
        sel.addEventListener('change', function() { __psScope = sel.value; __psRenderControls(); });
        wrap.appendChild(lbl); wrap.appendChild(sel); body.appendChild(wrap);
        var cont = document.createElement('div'); cont.id = 'ps-controls'; body.appendChild(cont);
        __psRenderControls();
      }
      function __psToggle(open) {
        var overlay = document.getElementById('plot-settings-overlay');
        if (!overlay) return;
        var show = (open === undefined) ? !overlay.classList.contains('open') : open;
        if (show) __psBuildPanel();
        overlay.classList.toggle('open', show);
      }
      (function() {
        __psLoad();   // restore saved choices before plots register/render
        var btn = document.getElementById('plot-settings-btn');
        if (btn) btn.addEventListener('click', function() { __psToggle(); });
        var close = document.getElementById('plot-settings-close');
        if (close) close.addEventListener('click', function() { __psToggle(false); });
        var overlay = document.getElementById('plot-settings-overlay');
        if (overlay) overlay.addEventListener('click', function(e) { if (e.target === overlay) __psToggle(false); });
      })();
"""
