"""The spectra: every channel's amplitude spectrum, where the amplitude is, and the aperiodic slope (M3.3).

* :func:`spectra`: the amplitude spectral density of every channel (one line per
  channel, colored and grouped by brain area, a click on an area hides or shows
  it; today's X and Y axis scale buttons); with QC on, each noise frequency the
  calculation found marked with its share of the average spectrum.
* :func:`shares`: the share of the average spectrum in the noise peaks and the
  rest, and in each frequency band: today's pies, with a bar of the same values
  as a second view; the area under the spectrum in its unit (the spectrum's unit
  times Hz: fT·√Hz, fT/cm·√Hz, µV·√Hz).
* :func:`aperiodic_fit`: the power spectrum in log-log axes in Hz, as BIDS
  Manager draws it: every channel thin and faint (each a click away in the
  legend), the type's average power bold, the calculation's straight-line fit of
  it clearly visible over the fit range, which is shaded; a channel's own fit
  shown when its line is.
* :func:`aperiodic_distribution`: every channel's exponent by brain area over
  the box of the channels, R squared in the hover, the poor fits framed.
"""
from __future__ import annotations

import zlib
from typing import List, Optional, Tuple

import numpy as np

from meg_qc.report.figures.common import (add_annotation, add_shape, arr, axis, hover_line, num, percent, qc_marks,
                                          spec)
from meg_qc.report.palette import area_order
from meg_qc.report.measures import Aperiodic, Spectra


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
                                                       f"<br>%{{x}} Hz: %{{y:.3g}} {unit}<extra></extra>")}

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


def power_unit(unit: str) -> str:
    return f"{unit}²/Hz" if "/" not in unit else f"({unit})²/Hz"


def aperiodic_fit(ap: Aperiodic, sp: Optional[Spectra], areas: dict, system: str, *,
                  help: Optional[str] = None) -> Optional[dict]:
    """See the module's text. The power is the square of the stored amplitude spectrum (the channels' and their
    average); the fit lines are the calculation's (its own 0.25 Hz spectrum from the fit's low to its high
    frequency): log10 power = offset - exponent x log10 frequency."""
    g = ap.summary or {}
    exp, off = g.get("exponent"), g.get("offset")
    if sp is None or exp is None or off is None:
        return None
    positive = sp.freqs[sp.freqs > 0]
    lo, hi = max(ap.fit_low, float(positive[0]) if positive.size else 1.0), ap.fit_high
    band = (sp.freqs > 0) & (sp.freqs <= max(hi * 1.6, hi + 20))  # a log axis: no 0 Hz
    freqs = sp.freqs[band]
    power = (sp.asd[:, band] ** 2)
    unit = power_unit(sp.unit)
    exponent_of = dict(zip(ap.names, ap.exponent))
    offset_of = dict(zip(ap.names, ap.offset))
    r2_of = dict(zip(ap.names, ap.r_squared))
    # SI to the display unit: the stored offset is log10 of power in SI (T²/Hz, (T/m)²/Hz, V²/Hz)
    from meg_qc.summaries import amplitude_scale_unit

    factor = amplitude_scale_unit(sp.ch_type, system)[0]
    shift = 2 * np.log10(factor)
    xf = np.geomspace(lo, hi, 60)

    def line(i, name, area, first):
        e, r2 = exponent_of.get(name, np.nan), r2_of.get(name, np.nan)
        return {"type": "scatter", "x": {"$ref": "fit_freqs"}, "y": arr(power[i], "f4"), "mode": "lines",
                "line": {"width": 0.8, "color": f"@p:area.{area}"}, "opacity": 0.3, "name": name, "legendgroup": area,
                "showlegend": first,
                "hovertemplate": (f"{name} ({area}): exponent {num(e)}, R² {num(r2, 2)}<br>%{{x}} Hz: %{{y:.3g}} {unit}"
                                  "<extra></extra>")}

    data = _area_lines(sp.names, areas, line)
    mean_power = np.nanmean(power, axis=0)
    data.append({"type": "scatter", "x": {"$ref": "fit_freqs"}, "y": arr(mean_power), "mode": "lines",
                 "line": {"width": 3.2, "color": "@p:line.average"}, "name": "Average power of the channels",
                 "legendgroup": "fit",
                 "hovertemplate": f"average: %{{y:.3g}} {unit} at %{{x}} Hz<extra></extra>"})
    yf = 10 ** (off + shift - exp * np.log10(xf))
    data.append({"type": "scatter", "x": arr(xf), "y": arr(yf), "mode": "lines",
                 "line": {"width": 3.2, "color": "@p:line.fit", "dash": "dash"}, "legendgroup": "fit",
                 "name": f"Fit: exponent {num(exp)}, R² {num(g.get('r_squared'), 2)}",
                 "hovertemplate": f"fit: %{{y:.3g}} {unit} at %{{x:.2f}} Hz<extra></extra>"})
    s = spec(data, {"xaxis": axis("Frequency (Hz)", type="log"),
                    "yaxis": axis(f"Power spectral density ({unit})", type="log", exponentformat="power"),
                    "margin": {"l": 10, "r": 10, "t": 30, "b": 10}, "showlegend": True,
                    "legend": {"groupclick": "toggleitem", "bgcolor": "rgba(0,0,0,0)", "tracegroupgap": 4},
                    "hovermode": "closest"},
             kind="Line / spectrum", size=((480, 400), (980, 520)), help=help, shared={"fit_freqs": arr(freqs)})
    _fit_range(s, lo, hi, ap.block.get("line_frequencies_left_out") or [])
    # each channel's own fit, drawn when its line is shown (the legend's click)
    s["channel_fits"] = {"x": arr(xf), "fits": _channel_fits(sp.names, exponent_of, offset_of, shift)}
    s["controls"] = [{"title": "Channels", "group": "view", "active": 0, "buttons": [
        {"label": "Shown faint", "method": "restyle", "args": [{"visible": True}, list(range(len(sp.names)))]},
        {"label": "Average and fit only", "method": "restyle",
         "args": [{"visible": "legendonly"}, list(range(len(sp.names)))]}]}]
    return s


def _fit_range(s: dict, lo: float, hi: float, left_out) -> None:
    """The fit's range shaded and named, and each mains frequency the fit left out dotted (on a log axis plotly
    places a shape by its values and an annotation by the log10 of its value)."""
    add_shape(s, {"type": "rect", "xref": "x", "x0": float(lo), "x1": float(hi), "yref": "paper",
                  "y0": 0, "y1": 1, "fillcolor": "@p:line.fit/0.09", "line": {"width": 0}, "layer": "below"})
    add_annotation(s, {"xref": "x", "x": float(np.log10(np.sqrt(lo * hi))), "yref": "paper", "y": 1.0,
                       "yanchor": "bottom", "text": f"fit range {num(lo)} to {num(hi)} Hz", "showarrow": False,
                       "font": {"size": 11, "color": "@p:line.fit"}})
    for f in left_out:
        add_shape(s, {"type": "line", "xref": "x", "x0": float(f), "x1": float(f), "yref": "paper",
                      "y0": 0, "y1": 1, "line": {"color": "@u:muted", "width": 1, "dash": "dot"}})


def _channel_fits(names, exponent_of: dict, offset_of: dict, shift: float) -> dict:
    """Each channel's fit (exponent, offset in the display unit), for the channels with a finite one."""
    fits = {}
    for name in names:
        e, o = exponent_of.get(name), offset_of.get(name)
        if e is not None and np.isfinite(e) and o is not None and np.isfinite(o):
            fits[name] = [float(e), float(o + shift)]
    return fits


def aperiodic_distribution(ap: Aperiodic, areas: dict, system: str, poor_r2: float, *,
                           help: Optional[str] = None) -> Optional[dict]:
    ok = np.isfinite(ap.exponent)
    if not ok.any():
        return None
    names = [n for n, k in zip(ap.names, ok) if k]
    e, r2 = ap.exponent[ok], ap.r_squared[ok]
    data = [{"type": "box", "x": arr(e), "y0": 0, "orientation": "h", "boxpoints": False, "width": 0.4,
             "line": {"width": 1, "color": "@u:fg2"}, "fillcolor": "@u:fg2/0.08", "showlegend": False,
             "name": "channels", "hovertemplate": "exponent %{x:.3g}<extra>channels</extra>"}]
    data += _exponent_dots(ap, names, e, r2, areas, system)
    s = spec(data, {"xaxis": axis("Aperiodic exponent"), "yaxis": {"visible": False, "range": [-0.5, 0.5],
                                                                    "fixedrange": True},
                    "margin": {"l": 10, "r": 10, "t": 10, "b": 10}, "showlegend": True,
                    "legend": {"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom", "groupclick": "togglegroup",
                               "bgcolor": "rgba(0,0,0,0)"}, "hovermode": "closest"},
             kind="Distribution", size=((360, 330), (620, 390)), help=help)
    _poor_fits(s, names, e, r2, poor_r2)
    return s


def _exponent_dots(ap: Aperiodic, names, e, r2, areas: dict, system: str) -> List[dict]:
    """The channels' exponents as dots, one trace per brain area (in the areas' order), each a legend entry."""
    from meg_qc.report.figures.amplitude import _jitter

    by_area = {}
    for n, v, q in zip(names, e, r2):
        by_area.setdefault(areas.get(n, "") or "Extra", []).append((n, v, q))
    data = []
    for area in area_order(list(by_area)):
        m = by_area[area]
        data.append({"type": "scatter", "x": arr([v for _n, v, _q in m]), "y": arr([_jitter(n) for n, _v, _q in m]),
                     "mode": "markers", "marker": {"size": 6, "color": f"@p:area.{area}",
                                                   "line": {"width": 0.5, "color": "@u:plot"}},
                     "name": area, "legendgroup": area,
                     "customdata": [hover_line(n, ap.ch_type, area, "exponent", v, "", system) + f", R² {num(q, 2)}"
                                    for n, v, q in m], "hovertemplate": "%{customdata}<extra></extra>"})
    return data


def _poor_fits(s: dict, names, e, r2, poor_r2: float) -> None:
    """The channels whose fit's R squared is below the setting, framed (QC)."""
    from meg_qc.report.figures.amplitude import _jitter

    poor = [(n, v) for n, v, q in zip(names, e, r2) if np.isfinite(q) and q < poor_r2]
    if poor:
        qc_marks(s, [v for _n, v in poor], [_jitter(n) for n, _v in poor], symbol="square-open",
                 color="@p:flag.poor_fit", size=12, name=f"poor fit, R² below {num(poor_r2)} ({len(poor)})",
                 text=[f"{n}: poor fit" for n, _v in poor])


def global_rows(ap: Aperiodic) -> List[List[str]]:
    g = ap.summary or {}
    b = ap.block or {}
    rows = [["Global exponent (fit of the average power spectrum)", num(g.get("exponent"))],
            ["Its R squared and offset (log10 power at 1 Hz, SI units)",
             f"{num(g.get('r_squared'), 2)} and {num(g.get('offset'))}"],
            ["Channels: median exponent and interquartile range",
             f"{num(g.get('exponent_median'))} ({num(g.get('exponent_q25'))} to {num(g.get('exponent_q75'))})"],
            ["Channels fitted, poor fits", f"{g.get('channels_fitted', 'n/a')} of {g.get('channels', 'n/a')}, "
                                           f"{g.get('poor_fits', 'n/a')} poor"],
            ["Method and range", f"{b.get('method') or ap.method}, {num(ap.fit_low)} to {num(ap.fit_high)} Hz, "
                                 f"{b.get('bins', 'n/a')} bins"]]
    lf = b.get("line_frequency")
    if lf is not None:
        left = ", ".join(f"{num(x)} Hz" for x in (b.get("line_frequencies_left_out") or [])) or "none in the range"
        rows.append(["Mains", f"{num(lf)} Hz ({b.get('line_frequency_from') or 'n/a'}); left out: {left}"])
    if b.get("note"):
        rows.append(["Note", str(b.get("note"))])
    return rows


__all__ = ["aperiodic_distribution", "aperiodic_fit", "global_rows", "power_unit", "shares", "spectra"]
