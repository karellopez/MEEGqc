"""The spectra: every channel's amplitude spectrum and where the amplitude is (M3.3).

* :func:`spectra`: the amplitude spectral density of every channel (one line per
  channel, colored and grouped by brain area, a click on an area hides or shows
  it; today's X and Y axis scale buttons); with QC on, each noise frequency the
  calculation found marked with its share of the average spectrum.
* :func:`shares`: the share of the average spectrum in the noise peaks and the
  rest, and in each frequency band: today's pies, with a bar of the same values
  as a second view; the area under the spectrum in its unit (the spectrum's unit
  times Hz: fT·√Hz, fT/cm·√Hz, µV·√Hz).
* the aperiodic slope: :mod:`meg_qc.report.figures.aperiodic`.
"""
from __future__ import annotations

import zlib
from typing import List, Optional, Tuple

import numpy as np

from meg_qc.report.figures.common import (add_annotation, add_shape, arr, axis, hover_line, num, percent, spec)
from meg_qc.report.measures import Spectra


def _order(names: List[str]) -> List[int]:
    """Channels in an order that mixes the areas (the same on every build), so no area's lines all lie on top."""
    return sorted(range(len(names)), key=lambda i: zlib.crc32(names[i].encode("utf-8")))


def spectra(sp: Spectra, areas: dict, system: str, *, dtype: str = "f8", help: Optional[str] = None) -> Optional[dict]:
    if sp.asd.size == 0:
        return None
    unit = f"{sp.unit}/√Hz"

    def line(i, name, area, first):
        return {"type": "scatter", "x": {"$ref": "freqs"}, "y": arr(sp.asd[i], dtype), "mode": "lines",
                "line": {"width": 1.1, "color": f"@p:area.{area}"}, "name": name, "legendgroup": area,
                "showlegend": first, "hovertemplate": (f"{hover_line(name, sp.ch_type, area, '', None, '', system).split(':')[0]}"
                                                       f"<br>%{{x}} Hz: %{{y:,.3~r}} {unit}<extra></extra>")}

    data = _area_lines(sp.names, areas, line)
    s = spec(data, {"xaxis": axis("Frequency (Hz)"), "yaxis": axis(f"Amplitude spectral density ({unit})",
                                                                     exponentformat="power"),
                    "margin": {"l": 10, "r": 10, "t": 30, "b": 10}, "showlegend": True,
                    "legend": {"groupclick": "togglegroup", "bgcolor": "rgba(0,0,0,0)", "tracegroupgap": 4},
                    "hovermode": "closest"},
             kind="Line / spectrum", size=((480, 380), (980, 500)), help=help, shared={"freqs": arr(sp.freqs)})
    s["controls"] = [
        {"title": "X axis scale", "group": "view", "active": 0, "buttons": [
            {"label": "X linear", "method": "relayout", "args": [{"xaxis.type": "linear"}]},
            {"label": "X log", "method": "relayout", "args": [{"xaxis.type": "log"}]}]},
        {"title": "Y axis scale", "group": "view", "active": 0, "buttons": [
            {"label": "Y linear", "method": "relayout", "args": [{"yaxis.type": "linear"}]},
            {"label": "Y log", "method": "relayout", "args": [{"yaxis.type": "log"}]}]},
    ]
    if sp.noise is not None and len(sp.noise):
        _noise_marks(s, sp.noise)
    return s


def _area_lines(names: List[str], areas: dict, line) -> List[dict]:
    """A line per channel (``line(i, name, area, first)``), in an order that mixes the areas; an area's first
    line is its legend entry, named by the area."""
    data = []
    seen = set()
    for i in _order(names):
        name = names[i]
        area = areas.get(name, "") or "Extra"
        first = area not in seen
        seen.add(area)
        tr = line(i, name, area, first)
        if first:
            tr["name"] = area
        data.append(tr)
    return data


def _noise_marks(s: dict, noise) -> None:
    """A dotted line and a label (frequency and share) at each noise peak (QC); the X scale buttons move the labels
    (on a log axis plotly places an annotation by the log10 of its value)."""
    placed = []
    for _i, row in noise.sort_values("frequency").iterrows():
        f = float(row["frequency"])
        add_shape(s, {"type": "line", "xref": "x", "x0": f, "x1": f, "yref": "paper", "y0": 0, "y1": 1,
                      "line": {"color": "@p:flag.noisy", "width": 1.4, "dash": "dot"}}, qc=True)
        # the page sets the labels apart in rows as many as they need (page.js declutter)
        placed.append((add_annotation(s, {"xref": "x", "x": f, "yref": "paper", "y": 1.0, "yanchor": "bottom",
                                          "xanchor": "center", "showarrow": False,
                                          "text": f"{f:g} Hz: {percent(100 * float(row['share']))}",
                                          "font": {"size": 11, "color": "@p:flag.noisy"}}, qc=True), f))
    s["layout"]["margin"]["t"] = 46
    for button in s["controls"][0]["buttons"]:
        log = button["args"][0]["xaxis.type"] == "log"
        for index, f in placed:
            button["args"][0][f"annotations[{index}].x"] = float(np.log10(f)) if log and f > 0 else f


def shares(sp: Spectra, which: str, *, help: Optional[str] = None) -> Optional[Tuple[dict, dict]]:
    """(pie, bar) of the noise peaks and the rest (``which`` "noise") or of the frequency bands ("bands")."""
    area_unit = f"{sp.unit}·√Hz"
    parts = _noise_parts(sp.noise) if which == "noise" else _band_parts(sp.waves)
    if parts is None:
        return None
    labels, absolute, relative, colors, title = parts
    texts = [f"{lab}: {num(a)} {area_unit}" for lab, a in zip(labels, absolute)]
    pct = [100.0 * r for r in relative]
    pie = spec([{"type": "pie", "labels": texts, "values": pct, "sort": False, "direction": "clockwise",
                 "marker": {"colors": colors, "line": {"color": "@u:surface", "width": 1.5}}, "hole": 0.38,
                 "textinfo": "percent", "textposition": "inside", "insidetextorientation": "horizontal",
                 "hovertemplate": "%{label}<br>%{percent}<extra></extra>", "name": title}],
               {"margin": {"l": 10, "r": 10, "t": 10, "b": 10}, "showlegend": True,
                # a share too small for its slice shows none (the hover and the bar view give it)
                "uniformtext": {"minsize": 9, "mode": "hide"},
                "legend": {"orientation": "h", "x": 0, "y": -0.05, "yanchor": "top", "bgcolor": "rgba(0,0,0,0)"}},
               kind="Pie", size=((300, 380), (440, 440)), help=help)
    bar = spec([{"type": "bar", "orientation": "h", "y": labels, "x": pct, "marker": {"color": colors},
                 "customdata": texts, "text": [f"{p:.1f} %" for p in pct], "textposition": "auto",
                 "hovertemplate": "%{customdata}<br>%{x:.2f} %<extra></extra>", "name": title}],
               {"xaxis": axis("Share of the area under the average amplitude spectrum (%)", rangemode="tozero"),
                "yaxis": {"automargin": True, "autorange": "reversed"}, "margin": {"l": 10, "r": 10, "t": 10, "b": 10},
                "showlegend": False}, kind="Bar", size=((300, 260), (440, 320)), help=help)
    return pie, bar


def _noise_parts(noise):
    """The noise peaks and the main signal: labels, amplitudes, shares, colors and a title (None without peaks)."""
    if noise is None or noise.empty or not np.isfinite(noise["total"]).any():
        return None
    total = float(noise["total"].dropna().iloc[0])
    freqs = [float(f) for f in noise["frequency"]]
    labels, absolute, relative = [], [], []
    if freqs != [0.0]:
        labels = [f"{f:g} Hz noise" for f in freqs]
        absolute = [float(a) for a in noise["amplitude"]]
        relative = [float(r) for r in noise["share"]]
    labels.append("Main signal")
    absolute.append(total - sum(absolute))
    relative.append(1.0 - sum(relative))
    colors = ["@p:flag.noisy"] * (len(labels) - 1) + ["@p:metric.PSD"]
    return labels, absolute, relative, colors, "Noise peaks and the rest of the average spectrum"


def _band_parts(w):
    """The frequency bands (and the other frequencies when they do not add up): labels, amplitudes, shares,
    colors and a title (None without bands)."""
    if not w or not w.get("relative"):
        return None
    labels, absolute, relative = list(w["bands"]), list(w["absolute"]), list(w["relative"])
    unknown = 1.0 - sum(relative)
    if unknown > 1e-9:
        labels.append("other frequencies")
        relative.append(unknown)
        absolute.append(w["total"] - sum(absolute))
    colors = [f"@p:series.{k}" for k in range(len(labels))]
    return labels, absolute, relative, colors, "Frequency bands of the average spectrum"


__all__ = ["shares", "spectra"]
