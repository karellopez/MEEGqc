"""A recording's drift: its distribution over the channels and its slow part over time (M3.3c2o; measured since
3.3c2n by :mod:`meg_qc.calculation.metrics.drift_meg_qc`).

* :func:`distribution`: every channel's drift size (the standard deviation of its slow part) as a dot by brain area
  over the box of the channels, as the STD's distribution; with QC on, the calculation's threshold (the type's mean
  plus ``[Drift] drift_lvl`` standard deviations) as a dashed line and the drifting channels ringed.
* :func:`traces`: each channel's slow part over the recording, as the calculation kept it (four points per period of
  ``[Drift] freq_max``), centered on its own mean (an EEG channel's offset is thousands of microvolts, its wander
  tens: drawn as recorded, the offsets hid the drift), one thin line per channel by brain area (a click on an area
  hides or shows it) and the channels' median bold; with QC on, the drifting channels drawn again in the flag's
  color, wider.
* :func:`numbers_rows`: the drift's values, what the threshold flags and the settings, as rows.

Its map on the head is every map's (:func:`meg_qc.report.figures.maps.map_views`, the drift size as the value).
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from meg_qc.report.figures.amplitude import INSIDE, _jitter, channel_dots
from meg_qc.report.figures.common import (add_annotation, add_shape, add_trace, arr, axis, hover_line, num, qc_marks,
                                          spec)
from meg_qc.report.figures.spectra import _area_lines
from meg_qc.report.measures import Drift

#: How faint a channel's slow part is drawn (its color's alpha): the median and the drifting channels stand out.
TRACE_ALPHA = 0.35


def distribution(d: Drift, areas: dict, system: str, *, help: Optional[str] = None) -> Optional[dict]:
    """Every channel's drift size by brain area (see the module's text); None without a finite one."""
    ok = np.isfinite(d.size)
    if not ok.any():
        return None
    names = [n for n, k in zip(d.names, ok) if k]
    values = d.size[ok]
    s = channel_dots(names, values, areas, system, d.ch_type, "drift", d.unit,
                     f"Drift size: standard deviation of the slow part ({d.unit})", help=help)
    _threshold_line(s, d)
    at = dict(zip(names, values))
    flagged = [n for n in d.drifting if n in at]
    if flagged:
        qc_marks(s, [at[n] for n in flagged], [_jitter(n) for n in flagged], symbol="circle-open",
                 color="@p:flag.high", size=12, name=f"drifting ({len(flagged)})",
                 text=[f"{n}: drifting" for n in flagged])
    return s


def _threshold_line(s: dict, d: Drift) -> None:
    """The calculation's threshold as a dashed line with its value at the foot of the plot (QC; none when not
    stored)."""
    if not np.isfinite(d.threshold):
        return
    add_shape(s, {"type": "line", "xref": "x", "x0": d.threshold, "x1": d.threshold, "yref": "paper", "y0": 0,
                  "y1": 1, "line": {"color": "@p:flag.high", "width": 1.6, "dash": "dash"}}, qc=True)
    add_annotation(s, {"xref": "x", "x": d.threshold, "yref": "paper", "y": 0.02, "yanchor": "bottom",
                       "xanchor": "left", "xshift": 4, "text": f"drifting above {num(d.threshold)} {d.unit}",
                       "showarrow": False, "font": {"size": 11, "color": "@p:flag.high"},
                       "bgcolor": "@u:surface/0.8", **INSIDE, "prefers": "left"}, qc=True)


def traces(d: Drift, areas: dict, system: str, *, dtype: str = "f8", help: Optional[str] = None) -> Optional[dict]:
    """Each channel's slow part over the recording (see the module's text); None without one."""
    if not d.traces.size or not np.isfinite(d.traces).any():
        return None
    unit = d.unit
    with np.errstate(all="ignore"):
        centered = d.traces - np.nanmean(d.traces, axis=1, keepdims=True)

    def line(i, name, area, first):
        word = hover_line(name, d.ch_type, area, "drift", d.size[i], unit, system)
        return {"type": "scatter", "x": {"$ref": "drift_times"}, "y": arr(centered[i], dtype), "mode": "lines",
                "line": {"width": 1, "color": f"@p:area.{area}/{TRACE_ALPHA}"}, "name": name, "legendgroup": area,
                "showlegend": first, "meta": name,
                "hovertemplate": f"{word}<br>%{{x:,.1f}} s: %{{y:,.3~r}} {unit}<extra></extra>"}

    data = _area_lines(d.names, areas, line)
    with np.errstate(all="ignore"):
        median = np.nanmedian(centered, axis=0)
    data.append({"type": "scatter", "x": {"$ref": "drift_times"}, "y": arr(median, dtype), "mode": "lines",
                 "line": {"width": 2.4, "color": "@u:fg"}, "name": "Median of the channels",
                 "hovertemplate": f"Median of the channels<br>%{{x:,.1f}} s: %{{y:,.3~r}} {unit}<extra></extra>"})
    s = spec(data, {"xaxis": axis("Time from the start of the analyzed recording (s)"),
                    "yaxis": axis(f"Slow part below {num(d.settings.get('freq_max'))} Hz, each channel centered on "
                                  f"its mean ({unit})"),
                    "margin": {"l": 10, "r": 10, "t": 10, "b": 10}, "showlegend": True,
                    "legend": {"groupclick": "togglegroup", "bgcolor": "rgba(0,0,0,0)", "tracegroupgap": 4},
                    "hovermode": "closest"},
             kind="Line / spectrum", size=((480, 380), (980, 480)), help=help, shared={"drift_times": arr(d.times)})
    _drifting_lines(s, d, centered, dtype)
    return s


def _drifting_lines(s: dict, d: Drift, centered: np.ndarray, dtype: str) -> None:
    """The drifting channels drawn again over the others, wider, in the flag's color (QC: hidden with QC off)."""
    rows = {n: i for i, n in enumerate(d.names)}
    first = True
    for name in d.drifting:
        if name not in rows:
            continue
        add_trace(s, {"type": "scatter", "x": {"$ref": "drift_times"}, "y": arr(centered[rows[name]], dtype),
                      "mode": "lines", "line": {"width": 2, "color": "@p:flag.high"}, "legendgroup": "drifting",
                      "name": f"drifting ({len(d.drifting)})", "showlegend": first,
                      "hovertemplate": f"{name}: drifting<br>%{{x:,.1f}} s: %{{y:,.3~r}} {d.unit}<extra></extra>"},
                  qc=True)
        first = False


def numbers_rows(d: Drift) -> List[List[str]]:
    """The drift of one channel type as (label, value) rows: the channels, the drift size's median, mean and standard
    deviation, the range and trend's medians, the threshold and the drifting channels, and the settings."""
    v = d.size[np.isfinite(d.size)]
    n = len(d.names)
    rows = [["Channels", f"{n}"]]
    if v.size:
        rows += [["Drift size: median of the channels", f"{num(float(np.median(v)))} {d.unit}"],
                 ["Drift size: mean and standard deviation", f"{num(float(np.mean(v)))} and {num(float(np.std(v)))} "
                                                              f"{d.unit}"],
                 ["Drift size: lowest to highest", f"{num(float(np.min(v)))} to {num(float(np.max(v)))} {d.unit}"],
                 ["Range of the slow part: median", f"{num(float(np.nanmedian(d.range)))} {d.unit}"],
                 ["Trend: median", f"{num(float(np.nanmedian(d.trend)))} {d.unit} per minute"]]
    if np.isfinite(d.threshold):
        rows.append(["Drifting above (mean + drift_lvl x standard deviation)",
                     f"{num(d.threshold)} {d.unit} (drift_lvl {num(d.drift_lvl)})"])
    share = 100.0 * len(d.drifting) / n if n else 0.0
    rows.append(["Drifting channels", f"{len(d.drifting)} ({share:.1f} %)" + (f": {', '.join(d.drifting)}"
                                                                              if d.drifting else "")])
    return rows


def settings_rows(d: Drift) -> List[List[str]]:
    """How the drift was measured, as rows: the slow part's cutoff, the blocks, the high-pass the other measures
    read and the points kept."""
    st = d.settings
    high = st.get("high_pass")
    return [["Slow part", f"below {num(st.get('freq_max'))} Hz ([Drift] freq_max), from each channel's mean over "
                          f"{num(st.get('block_seconds'))} s blocks, zero phase"],
            ["High-pass the other quality metrics read", f"{num(high)} Hz ([Filtering] l_freq)" if high else
             "none ([Filtering] l_freq 0, or filtering off)"],
            ["Slow part kept", f"every {num(st.get('trace_step_seconds'))} s ({st.get('trace_points', 'n/a')} "
                               "points)"]]


__all__ = ["TRACE_ALPHA", "distribution", "numbers_rows", "settings_rows", "traces"]
