"""The dataset report's figures of many recordings (M3.3).

* :func:`distribution`: values by task, as data the page draws (``t``: "dist",
  :file:`assets/kinds.js`): one or more value sets (a statistic, a flag, a part of
  the GQI) of each task's recordings, channels or epochs, drawn as a box, a
  violin, a histogram, a density or a cumulative distribution, the raw values or
  each group normalized (its median and interquartile range, as
  :func:`meg_qc.summaries.robust_normalize`), all computed by the page; one dot
  per recording over the box and the violin, in its group's color (its hover
  names it), "All tasks" pooled by the page when the dataset has two tasks or
  more.
* :func:`fingerprint`: one point per recording, its central value against its
  upper tail, a color and a symbol per task (the legend's).
* :func:`recording_map`: every recording (or subject) by every measure, each
  column a robust z score, the value in the hover.
* :func:`epoch_profiles`: the epoch profiles (median and the middle 50 and 90 %
  of the channels in each epoch) of the recordings that stand out.
* :func:`across_tasks`: one line per subject through its value in each task, and
  the median of the subjects.
* :func:`band_profile`: a profile over recordings (a spectrum over frequency, a
  muscle score over seconds): the median and the bands of the middle 50 and 90 %.
* :func:`power_loglog`: the spectrum profile as power in log-log axes, with the
  line of the recordings' median aperiodic fit of each task.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from meg_qc.report.figures.common import arr, axis, num, spec
from meg_qc.summaries import robust_normalize

#: The forms of a distribution, in the order of its buttons.
FORMS = (("box", "Box"), ("violin", "Violin"), ("histogram", "Histogram"), ("density", "Density"),
         ("cumulative", "Cumulative"))
SIZE_DIST = ((380, 380), (620, 440))
#: The fewest values a group needs for a figure to open as a violin: drawn from fewer, a density (the violin's
#: outline) shows the smoothing kernel's bell more than how the values spread (two recordings drew two bumps or one
#: smooth hill, whatever they were), so a figure with a smaller group opens as a box with its dots; the violin stays
#: one button away.
MIN_DENSITY = 10


def task_color(index: int) -> str:
    return f"@p:series.{index % 8}"


def distribution(sets: Sequence[dict], tasks: Sequence[str], *, title_x: str = "Task", pooled: bool = True,
                 set_title: str = "Value", help: Optional[str] = None, size=SIZE_DIST,
                 form: str = "box", kind: str = "Distribution", colors: Optional[Dict[str, str]] = None,
                 pooled_label: str = "All tasks", across: bool = False) -> Optional[dict]:
    """Values by task (see the module's text). ``sets``: [{"label", "axis" (the value axis' title),
    "groups": {task: values}, "dots": {task: (values, recording labels)}}]; a set without a finite value
    is left out. ``pooled``: a group of every value (``pooled_label``) the page adds when there are two groups or
    more. ``colors``: a group's color by its label (each task its own by default: the multi-dataset report gives the
    groups of one dataset its color). ``across``: with more than :data:`UPRIGHT_GROUPS` groups, boxes and violins lie
    in rows (the multi-dataset report's datasets). A violin is opened as a box when a group holds fewer than
    :data:`MIN_DENSITY` values."""
    out_sets = _value_sets(sets, tasks, colors)
    if not out_sets:
        return None
    s = spec([], {"margin": {"l": 10, "r": 10, "t": 10, "b": 10}, "showlegend": True, "hovermode": "closest",
                  "legend": {"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom", "bgcolor": "rgba(0,0,0,0)"}},
             kind=kind, size=size, help=help)
    labels = {g["label"] for st in out_sets for g in st["groups"]}
    s.update({"t": "dist", "sets": out_sets, "set_title": set_title, "title_x": title_x,
              "pooled": bool(pooled and len(labels) > 1), "form": _opening(form, sets, tasks)})
    if pooled_label != "All tasks":
        s["pooled_label"] = pooled_label
    if across:
        _lie_across(s, len(labels) + int(s["pooled"]))
    return s


def _value_sets(sets: Sequence[dict], tasks: Sequence[str], colors: Optional[Dict[str, str]]) -> List[dict]:
    """The value sets with a finite value, each with its groups (:func:`_group`)."""
    out = []
    for st in sets:
        groups = [g for g in (_group(st, i, task, colors) for i, task in enumerate(tasks)) if g is not None]
        if groups:
            out.append({"label": st["label"], "axis": st["axis"], "groups": groups})
    return out


def _lie_across(s: dict, n: int) -> None:
    """With more than :data:`UPRIGHT_GROUPS` groups (datasets, and their tasks), each box or violin lies in a row of
    its own, named on the left, the figure as tall as its rows need."""
    if n > UPRIGHT_GROUPS:
        s["across"] = True
        for size in ("pref", "min"):
            s["size"][size][1] = max(s["size"][size][1], ROW_HEIGHT * n + 120)


#: The most groups a figure that can lay them across stands upright: with more, a dataset's name (long, written
#: slanted) would be dropped from the axis of a third-width card, so the boxes lie in rows, each named on the left.
UPRIGHT_GROUPS = 6
#: The height of a group's row when they lie across (px).
ROW_HEIGHT = 30


def _opening(form: str, sets: Sequence[dict], tasks: Sequence[str]) -> str:
    """The form a distribution opens in: ``form``, a box for a violin when a task's group (with a value) holds
    fewer than :data:`MIN_DENSITY` values."""
    counts = [int(np.isfinite(np.asarray(st["groups"].get(task, []), dtype=float)).sum()) for st in sets for task in tasks]
    return "box" if form == "violin" and min([n for n in counts if n] or [0]) < MIN_DENSITY else form


def _group(st: dict, i: int, task: str, colors: Optional[Dict[str, str]] = None) -> Optional[dict]:
    """One task's group of a value set: its values and color, and its dots (each recording's value and label,
    drawn in the group's color) when the set has them; None without a finite value."""
    values = np.asarray(st["groups"].get(task, []), dtype=float)
    if not np.isfinite(values).any():
        return None
    group = {"label": task, "values": arr(values), "color": (colors or {}).get(task) or task_color(i)}
    dots = (st.get("dots") or {}).get(task)
    if dots is not None and len(dots[0]):
        y, labels = dots
        group["dots"] = {"y": arr(np.asarray(y, dtype=float)), "text": list(labels)}
    return group


#: The marker of each task's points in a fingerprint, in the tasks' order.
SYMBOLS = ("circle", "diamond", "square", "triangle-up", "cross", "x", "star", "hexagon")


def fingerprint(points: Sequence[Tuple[float, float, str, str]], tasks: Sequence[str], x_title: str,
                y_title: str, *, help: Optional[str] = None, legend_title: str = "Task") -> Optional[dict]:
    """One point per recording: (x, y, task, label); a color and a symbol per task (or per dataset, ``legend_title``
    saying which), which the legend names; with more groups than a legend holds (``LEGEND_GROUPS``), no legend: the
    hover names each point's group."""
    pts = [p for p in points if np.isfinite(p[0]) and np.isfinite(p[1])]
    if not pts:
        return None
    data = []
    for i, task in enumerate(tasks):
        mine = [p for p in pts if p[2] == task]
        if mine:
            data.append(_task_points(mine, i, task, x_title, y_title))
    shown = 1 < len(data) <= LEGEND_GROUPS
    return spec(data, {"xaxis": axis(x_title), "yaxis": axis(y_title), "margin": {"l": 10, "r": 10, "t": 10, "b": 10},
                       "showlegend": shown, "hovermode": "closest",
                       "legend": {"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom",
                                  "title": {"text": legend_title}, "bgcolor": "rgba(0,0,0,0)"}},
                kind="Scatter", size=((360, 340), (620, 420)), help=help)


#: The most groups a figure names in its legend (the page's K.LEGEND_GROUPS for a distribution).
LEGEND_GROUPS = 6


def _task_points(mine, i: int, task: str, x_title: str, y_title: str) -> dict:
    """One task's points of a fingerprint: its color and symbol (the legend's), its label in the hover."""
    return {"type": "scatter", "x": arr([p[0] for p in mine]), "y": arr([p[1] for p in mine]),
            "mode": "markers", "name": task, "legendgroup": task,
            "marker": {"size": 10, "symbol": SYMBOLS[i % len(SYMBOLS)], "color": task_color(i), "opacity": 0.85,
                       "line": {"width": 1, "color": "@u:fg/0.55"}},
            "customdata": [p[3] for p in mine],
            "hovertemplate": f"%{{customdata}}<br>{x_title}: %{{x:,.4~r}}<br>{y_title}: %{{y:,.4~r}}<extra></extra>"}


def recording_map(rows: Sequence[str], columns: Sequence[str], values: np.ndarray, units: Sequence[str], *,
                  help: Optional[str] = None) -> Optional[dict]:
    """Every row (a recording or a subject) by every column (a measure): each column's robust z score in color,
    the value and its unit in the hover; None when nothing is finite."""
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).any():
        return None
    z = np.full(values.shape, np.nan)
    for j in range(values.shape[1]):
        col = values[:, j]
        if np.isfinite(col).any():
            z[:, j] = robust_normalize(col)
    text = [[f"{rows[i]}<br>{columns[j]}: {num(values[i, j])}{(' ' + units[j]) if units[j] else ''}<br>"
             f"robust z {num(z[i, j], 2)}" if np.isfinite(values[i, j]) else f"{rows[i]}<br>{columns[j]}: no value"
             for j in range(values.shape[1])] for i in range(values.shape[0])]
    lim = float(np.nanmax(np.abs(z))) if np.isfinite(z).any() else 1.0
    lim = max(2.0, min(lim, 6.0))
    data = [{"type": "heatmap", "z": arr(z, "f4"), "x": [wrapped(c, COLUMN_LINE, " ") for c in columns], "y": list(rows),
             "text": text,
             "hovertemplate": "%{text}<extra></extra>", "colorscale": "@cs:topo", "zmid": 0, "zmin": -lim, "zmax": lim,
             "xgap": 1, "ygap": 1, "colorbar": {"title": {"text": "robust z", "side": "top"}, "thickness": 12,
                                                  "outlinewidth": 0, "len": 0.8}}]
    height = max(320, 140 + 22 * len(rows))
    return spec(data, {"xaxis": {"automargin": True, "tickangle": -30, "side": "top"},
                       "yaxis": {"automargin": True, "autorange": "reversed"},
                       "margin": {"l": 10, "r": 10, "t": 10, "b": 10}},
                kind="Heatmap", size=((420, 320), (900, min(height, 1400))), help=help)


def epoch_profiles(panels: Sequence[Tuple[str, Dict[str, np.ndarray]]], unit: str, measure: str, *,
                   help: Optional[str] = None) -> Optional[dict]:
    """Small multiples: each panel (a recording) its epochs' median over the channels and the bands of the middle
    50 and 90 % of the channels, on one value axis per row, shared."""
    panels = [p for p in panels if len(p[1].get("q50", []))]
    if not panels:
        return None
    n = len(panels)
    cols = 2 if n > 1 else 1
    rows = (n + cols - 1) // cols
    layout = {"margin": {"l": 10, "r": 10, "t": 10, "b": 10}, "showlegend": True, "hovermode": "closest",
              "legend": {"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom", "bgcolor": "rgba(0,0,0,0)"},
              "annotations": []}
    data = []
    gap_x, gap_y = 0.08, 0.12 / max(1, rows - 1) if rows > 1 else 0.0
    height = (1.0 - gap_y * (rows - 1)) / rows
    for k, (label, prof) in enumerate(panels):
        r, c = divmod(k, cols)
        ax = "" if k == 0 else str(k + 1)
        x0 = c * (1.0 / cols + gap_x / 2)
        x1 = x0 + 1.0 / cols - gap_x / 2 * (cols - 1)
        y1 = 1.0 - r * (height + gap_y)
        layout[f"xaxis{ax}"] = {"domain": [x0, min(1.0, x1)], "anchor": f"y{ax}", "automargin": True,
                                "title": {"text": "Epoch" if r == rows - 1 else ""}}
        layout[f"yaxis{ax}"] = {"domain": [max(0.0, y1 - height), y1], "anchor": f"x{ax}", "automargin": True,
                                "title": {"text": f"{measure} ({unit})" if c == 0 else ""}}
        layout["annotations"].append({"xref": f"x{ax} domain", "yref": f"y{ax} domain", "x": 0.01, "y": 0.99,
                                      "xanchor": "left", "yanchor": "top", "text": wrapped(label), "align": "left",
                                      "showarrow": False,
                                      "font": {"size": 11}, "bgcolor": "@u:surface/0.85", "borderpad": 2})
        data += _profile_traces(np.arange(len(prof["q50"])), prof, unit, f"x{ax}", f"y{ax}", k == 0, "Epoch")
    height_px = 150 + 210 * rows
    return spec(data, layout, kind="Line / profile", size=((520, 360), (1100, height_px)), help=help)


#: The longest line of a panel's label (characters): a recording's name broken at its commas, so the label stays
#: inside its panel at the narrowest width (1024 px, two panels side by side).
LABEL_LINE = 28


#: The longest line of a recording map's column label (characters): a measure's name broken between its words, so
#: the slanted labels above the map stay inside the figure.
COLUMN_LINE = 22


def wrapped(label: str, width: int = LABEL_LINE, sep: str = ", ") -> str:
    """``label`` in lines of at most ``width`` characters: each of its lines (``<br>``) broken after its commas (or
    between its words, ``sep=" "``); a part longer than a line keeps a line of its own."""
    lines = []
    for segment in label.split("<br>"):
        line = ""
        for part in segment.split(sep):
            if line and len(line) + len(sep) + len(part) > width:
                lines.append(line + sep.rstrip())
                line = part
            else:
                line = f"{line}{sep}{part}" if line else part
        lines.append(line)
    return "<br>".join(lines)


def _profile_traces(x, prof: Dict[str, np.ndarray], unit: str, xa: str, ya: str, legend: bool, xword: str) -> List[dict]:
    """The bands of the middle 90 and 50 % and the median of a profile over ``x``."""
    xs = arr(np.asarray(x, dtype=float))
    out = []
    for lo, hi, token, name in (("q05", "q95", "@p:band90", "Middle 90 %"), ("q25", "q75", "@p:band50", "Middle 50 %")):
        out.append({"type": "scatter", "x": xs, "y": arr(prof[hi]), "mode": "lines", "line": {"width": 0},
                    "hoverinfo": "skip", "showlegend": False, "legendgroup": name, "xaxis": xa, "yaxis": ya})
        out.append({"type": "scatter", "x": xs, "y": arr(prof[lo]), "mode": "lines", "line": {"width": 0},
                    "fill": "tonexty", "fillcolor": token, "name": name, "legendgroup": name, "showlegend": legend,
                    "hoverinfo": "skip", "xaxis": xa, "yaxis": ya})
    out.append({"type": "scatter", "x": xs, "y": arr(prof["q50"]), "mode": "lines", "name": "Median",
                "legendgroup": "median", "showlegend": legend, "line": {"width": 2, "color": "@p:line.median"},
                "hovertemplate": f"{xword} %{{x}}<br>median %{{y:,.4~r}} {unit}<extra></extra>", "xaxis": xa, "yaxis": ya})
    return out


def across_tasks(measures: Sequence[dict], tasks: Sequence[str], *, help: Optional[str] = None) -> Optional[dict]:
    """One line per subject through its value in each task, the subjects' median bold; a Measure switch.
    ``measures``: [{"label", "unit", "by_subject": {subject: {task: value}}}]."""
    measures = [m for m in measures if _has_value(m)]
    if not measures or len(tasks) < 2:
        return None
    data, groups = [], []
    for mi, m in enumerate(measures):
        start = len(data)
        data += _measure_lines(m, tasks, mi == 0)
        groups.append((m, list(range(start, len(data)))))
    n = len(data)
    buttons = [{"label": m["label"], "method": "update",
                "args": [{"visible": [i in idx for i in range(n)]}, {"yaxis.title.text": _titled(m)}]}
               for m, idx in groups]
    first = groups[0][0]
    s = spec(data, {"xaxis": axis("Task", type="category"), "yaxis": axis(first["label"] + (f" ({first['unit']})"
                                                                                           if first["unit"] else "")),
                    "margin": {"l": 10, "r": 10, "t": 10, "b": 10}, "showlegend": True, "hovermode": "closest",
                    "legend": {"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom", "bgcolor": "rgba(0,0,0,0)"}},
             kind="Line / profile", size=((380, 360), (720, 420)), help=help)
    s["controls"] = [{"title": "Quality metric", "group": "view", "active": 0, "buttons": buttons}]
    return s


def _has_value(m: dict) -> bool:
    """True when some subject has a finite value of the measure in some task."""
    return any(np.isfinite(list(v.values())).any() for v in m["by_subject"].values() if v)


def _titled(m: dict) -> str:
    """A measure's label with its unit, as the value axis' title."""
    return f"{m['label']}" + (f" ({m['unit']})" if m["unit"] else "")


def _measure_lines(m: dict, tasks: Sequence[str], visible: bool) -> list:
    """A measure's lines: one per subject through its value in each task, then the subjects' median bold."""
    data = []
    for subject, by_task in m["by_subject"].items():
        y = [by_task.get(t, np.nan) for t in tasks]
        if np.isfinite(y).sum() < 1:
            continue
        data.append({"type": "scatter", "x": list(tasks), "y": arr(y), "mode": "lines+markers",
                     "name": f"sub-{subject}", "visible": visible, "showlegend": False,
                     "line": {"width": 1, "color": "@u:fg2/0.35"}, "marker": {"size": 5, "color": "@u:fg2/0.5"},
                     "hovertemplate": f"sub-{subject}<br>%{{x}}: %{{y:,.4~r}} {m['unit']}<extra></extra>"})
    med = [_subjects_median(m, t) for t in tasks]
    data.append({"type": "scatter", "x": list(tasks), "y": arr(med), "mode": "lines+markers",
                 "name": "Median of the subjects", "visible": visible, "showlegend": True,
                 "line": {"width": 3, "color": "@p:line.median"}, "marker": {"size": 8, "color": "@p:line.median"},
                 "hovertemplate": f"median %{{x}}: %{{y:,.4~r}} {m['unit']}<extra></extra>"})
    return data


def _subjects_median(m: dict, task: str) -> float:
    """The median of the subjects' values of a measure in one task (NaN when none has one)."""
    values = [v.get(task, np.nan) for v in m["by_subject"].values()]
    return np.nanmedian(values) if any(np.isfinite(x) for x in values) else np.nan


def band_profile(bands: Dict[str, Dict[str, np.ndarray]], tasks: Sequence[str], x_title: str, y_title: str, unit: str,
                 *, help: Optional[str] = None, kind: str = "Line / profile") -> Optional[dict]:
    """Each task's profile over recordings (``bands``: task -> {"x", "q05".."q95"}): its median line and the bands
    of the middle 50 and 90 %, a task a legend entry (one shown at a time by the page's task switch is the card's
    key; here every task of the card's key)."""
    data = []
    for i, task in enumerate(tasks):
        prof = bands.get(task)
        if prof is None or not len(prof["x"]):
            continue
        tr = _profile_traces(prof["x"], prof, unit, "x", "y", i == 0, x_title)
        tr[-1]["line"]["color"] = task_color(i)
        tr[-1]["name"] = f"Median ({task})" if len(tasks) > 1 else "Median"
        data += tr
    if not data:
        return None
    return spec(data, {"xaxis": axis(x_title), "yaxis": axis(y_title, exponentformat="power"),
                       "margin": {"l": 10, "r": 10, "t": 10, "b": 10}, "showlegend": True, "hovermode": "closest",
                       "legend": {"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom", "bgcolor": "rgba(0,0,0,0)"}},
                kind=kind, size=((420, 340), (900, 420)), help=help)


def power_loglog(prof: Dict[str, np.ndarray], fit: Optional[Tuple[float, float, float, float, int]], unit: str,
                 shift: float, *, help: Optional[str] = None) -> Optional[dict]:
    """A task's spectrum profile as power in log-log axes (the squares of the amplitude profile's quantiles) and
    the line of its recordings' median aperiodic fit (``fit``: median exponent, median offset in SI, low and high
    frequency, recordings), the fit's range shaded."""
    from meg_qc.report.figures.aperiodic import _hz_ticks, power_unit

    f = np.asarray(prof["x"], dtype=float)
    ok = f > 0
    if not ok.any():
        return None
    power = {k: np.asarray(prof[k], dtype=float)[ok] ** 2 for k in ("q05", "q25", "q50", "q75", "q95")}
    power["x"] = f[ok]
    punit = power_unit(unit)
    data = _profile_traces(power["x"], power, punit, "x", "y", True, "Hz")
    data[-1]["name"] = "Median power over the recordings"
    lo = hi = None
    if fit is not None and all(np.isfinite(fit[:4])):
        exp, off, lo, hi, n = fit
        xf = np.geomspace(lo, hi, 60)
        data.append({"type": "scatter", "x": arr(xf), "y": arr(10 ** (off + shift - exp * np.log10(xf))),
                     "mode": "lines", "line": {"width": 3, "dash": "dash", "color": "@p:line.fit"},
                     "name": f"Median fit of {n} recordings: exponent {num(exp)}",
                     "hovertemplate": f"fit: %{{y:,.3~r}} {punit} at %{{x:.2f}} Hz<extra></extra>"})
    low = min(float(power["x"][0]), lo or float(power["x"][0]))
    s = spec(data, {"xaxis": axis("Frequency (Hz)", type="log", **_hz_ticks(low, float(power["x"][-1]))),
                    "yaxis": axis(f"Power spectral density ({punit})", type="log", exponentformat="power", dtick=1),
                    "margin": {"l": 10, "r": 10, "t": 30, "b": 10}, "showlegend": True, "hovermode": "closest",
                    "legend": {"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom", "bgcolor": "rgba(0,0,0,0)"}},
             kind="Line / spectrum", size=((420, 380), (900, 460)), help=help)
    if lo is not None:
        s["layout"]["shapes"] = [{"type": "rect", "xref": "x", "x0": float(lo), "x1": float(hi), "yref": "paper",
                                  "y0": 0, "y1": 1, "fillcolor": "@p:line.fit/0.09", "line": {"width": 0},
                                  "layer": "below"}]
    return s


__all__ = ["COLUMN_LINE", "FORMS", "LABEL_LINE", "MIN_DENSITY", "across_tasks", "band_profile", "distribution", "epoch_profiles", "fingerprint",
           "power_loglog", "recording_map", "task_color", "wrapped"]
