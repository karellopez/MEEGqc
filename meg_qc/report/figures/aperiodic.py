"""The aperiodic slope of a recording's power spectrum (M3.3; its axes and its notes since 3.3c2; BIDS Manager's
aperiodic tab since 3.3c2m: S1 to S3; the spectrum the line is fitted to since 3.3c4).

* :func:`aperiodic_fit`: the power spectrum each line was fitted to (the calculation stores it, the PSDAperiodic
  table's ``Power_Hz_<f>`` columns), in log-log axes in Hz, as BIDS Manager draws it: every channel thin and faint
  (each a click away in the legend), the type's average power (the mean of its channels' spectra) bold with the
  calculation's straight-line fit of it clearly visible, or (Show) the channels' geometric mean with the mean of
  their fits, as BIDS Manager fits it; the bins the fit left out marked on the average; the fit range named above
  the plot; beside it a table of every channel's exponent and R squared, sorted by a click on a header, a click on
  a row showing that channel's spectrum and fit (the page: page.js ``channelTable``). Its frequency axis is labeled
  plainly (0.5, 1, 2, 5, 10, 20, 40 Hz) and its note says which bins were left out and that a straight line cannot
  follow a spectrum that bends (:func:`fit_note`). The whole spectrum is the PSD page's spectra figure.
* :func:`aperiodic_distribution`: every channel's exponent by brain area over
  the box of the channels, R squared in the hover, the poor fits framed.
* :func:`global_rows`: the fit's numbers as rows.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from meg_qc.report.figures.common import (add_annotation, add_shape, arr, axis, hover_line, legend_below, num,
                                          qc_marks, spec)
from meg_qc.report.figures.spectra import _area_lines
from meg_qc.report.measures import Aperiodic
from meg_qc.report.palette import area_order


#: How faint a channel's line is (the color's alpha): the type's average and fit stand out over them.
CHANNEL_ALPHA = 0.3


def r_squared(value) -> str:
    """R squared to two decimals, as the channels' table beside the figure gives it (0.996 is "1.00", never "1")."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "n/a"
    return f"{v:.2f}" if np.isfinite(v) else "n/a"


def power_unit(unit: str) -> str:
    return f"{unit}²/Hz" if "/" not in unit else f"({unit})²/Hz"


def aperiodic_fit(ap: Aperiodic, areas: dict, scale: tuple, *, help: Optional[str] = None) -> Optional[dict]:
    """See the module's text. ``scale``: the type's display factor and unit (fT, fT/cm, µV: the stored SI values times
    the factor). Every line drawn is a stored value: the channels' spectra, their mean and geometric mean, and the
    fits: log10 power = offset - exponent x log10 frequency. The geometric mean's fit is the mean of the channels'
    fits (a straight line in log-log axes: the fit of the mean of log power, on the same bins, is the mean of the
    fits). None without the fitted spectra (outputs written before the calculation stored them) or a global fit."""
    g = ap.summary or {}
    exp, off = g.get("exponent"), g.get("offset")
    if ap.power is None or ap.freqs is None or not len(ap.freqs) or exp is None or off is None:
        return None
    lo, hi = float(ap.fit_low), float(ap.fit_high)
    factor, shown = scale
    freqs, power = ap.freqs, ap.power * factor ** 2
    unit = power_unit(shown)
    exponent_of, offset_of = dict(zip(ap.names, ap.exponent)), dict(zip(ap.names, ap.offset))
    r2_of = dict(zip(ap.names, ap.r_squared))
    shift = 2 * np.log10(factor)
    xf = np.geomspace(lo, hi, 60)

    def line(i, name, area, first):
        e, r2 = exponent_of.get(name, np.nan), r2_of.get(name, np.nan)
        # faint by its color's own alpha, never the trace's opacity: an opacity is a group the browser composites
        # line by line, 102 of them on every hover (R6)
        return {"type": "scatter", "x": {"$ref": "fit_freqs"}, "y": arr(power[i], "f4"), "mode": "lines",
                "line": {"width": 0.8, "color": f"@p:area.{area}/{CHANNEL_ALPHA}"}, "name": name, "legendgroup": area,
                "showlegend": first, "meta": name,
                "hovertemplate": (f"{name} ({area}): exponent {num(e)}, R² {r_squared(r2)}<br>%{{x}} Hz: %{{y:,.3~r}} {unit}"
                                  "<extra></extra>")}

    data = _area_lines(ap.names, areas, line)
    n = len(data)
    data += _summary_lines(power, xf, (exp, off + shift, g.get("r_squared")), _mean_fit(ap.names, exponent_of,
                                                                                       offset_of, shift), unit)
    left = _left_out(freqs, ap.block.get("bins_left_out_hz") or [])
    if left.any():
        data.append(_left_out_marks(freqs[left], np.nanmean(power, axis=0)[left], unit))
    s = spec(data, {"xaxis": axis("Frequency (Hz)", type="log", **_hz_ticks(min(lo, float(freqs[0])), float(freqs[-1]))),
                    "yaxis": axis(f"Power spectral density ({unit})", type="log", exponentformat="power", dtick=1),
                    "margin": {"l": 10, "r": 10, "t": 30, "b": 10}, "showlegend": True,
                    "legend": dict(legend_below(), groupclick="toggleitem", tracegroupgap=4),
                    "hovermode": "closest"},
             kind="Line / spectrum", size=((480, 460), (980, 600)), help=help, shared={"fit_freqs": arr(freqs)})
    _fit_range(s, lo, hi, ap.block.get("line_frequencies_left_out") or [])
    s["note"] = fit_note(ap, freqs)
    # each channel's own fit, drawn when its line is shown (the legend's click) or chosen in the table
    s["channel_fits"] = {"x": arr(xf), "fits": _channel_fits(ap.names, exponent_of, offset_of, shift)}
    s["channel_table"] = _channel_table(ap, ap.names, areas)
    s["controls"] = [
        {"title": "Show", "group": "view", "active": 0, "buttons": [
            {"label": "Average power", "method": "restyle", "args": [{"visible": [True, True, False, False]},
                                                                     [n, n + 1, n + 2, n + 3]]},
            {"label": "Geometric mean", "method": "restyle", "args": [{"visible": [False, False, True, True]},
                                                                      [n, n + 1, n + 2, n + 3]]}]},
        {"title": "Channels", "group": "view", "active": 0, "buttons": [
            {"label": "Shown faint", "method": "restyle", "args": [{"visible": True}, list(range(n))]},
            {"label": "Average and fit only", "method": "restyle", "args": [{"visible": "legendonly"}, list(range(n))]}]}]
    return s


def _left_out(freqs: np.ndarray, bins) -> np.ndarray:
    """Which of the spectrum's frequencies the fit left out (``bins``: the SimpleMetrics' ``bins_left_out_hz``)."""
    out = np.zeros(len(freqs), dtype=bool)
    for f in bins:
        try:
            out |= np.isclose(freqs, float(f))
        except (TypeError, ValueError):
            continue
    return out


def _left_out_marks(freqs: np.ndarray, power: np.ndarray, unit: str) -> dict:
    """The bins the fit left out, as open rings on the average power (with the average and its fit in the legend)."""
    return {"type": "scatter", "x": arr(freqs), "y": arr(power), "mode": "markers", "legendgroup": "fit",
            "name": f"Left out of the fit ({len(freqs)} bin{'s' if len(freqs) != 1 else ''})",
            "marker": {"symbol": "circle-open", "size": 8, "color": "@p:line.fit", "line": {"width": 1.6}},
            "hovertemplate": f"left out of the fit: %{{y:,.3~r}} {unit} at %{{x}} Hz<extra></extra>"}


def _summary_lines(power: np.ndarray, xf: np.ndarray, fit, mean_fit, unit: str) -> List[dict]:
    """The type's average power and its fit (the calculation's global value: shown first), and its geometric mean and
    the mean of the channels' fits (BIDS Manager's: hidden until chosen)."""
    exp, off, r2 = fit
    geo_exp, geo_off, fitted = mean_fit
    with np.errstate(divide="ignore", invalid="ignore"):
        geo = 10 ** np.nanmean(np.log10(np.where(power > 0, power, np.nan)), axis=0)
    # a spectrum over the stored frequencies, bold; a fit over the fit's range, dashed (each named in its hover)
    # the average in the theme's ink (as prominent in dark as in light), the fit in the palette's fit color
    spectrum = {"type": "scatter", "mode": "lines", "x": {"$ref": "fit_freqs"},
                "line": {"width": 3.2, "color": "@u:fg"},
                "hovertemplate": f"%{{y:,.3~r}} {unit} at %{{x}} Hz"}
    line = dict(spectrum, x=arr(xf), line={"width": 3.2, "color": "@p:line.fit", "dash": "dash"},
                hovertemplate=f"%{{y:,.3~r}} {unit} at %{{x:.2f}} Hz")
    # the calculation's global value first; BIDS Manager's geometric mean one click away (Show)
    return [dict(spectrum, y=arr(np.nanmean(power, axis=0)), name="Average power of the channels", legendgroup="fit"),
            dict(line, y=arr(10 ** (off - exp * np.log10(xf))), name=f"Fit: exponent {num(exp)}, R² {r_squared(r2)}",
                 legendgroup="fit"),
            dict(spectrum, y=arr(geo), name="Geometric mean of the channels", legendgroup="geo", visible=False),
            dict(line, y=arr(10 ** (geo_off - geo_exp * np.log10(xf))), legendgroup="geo", visible=False,
                 name=f"Mean of the {fitted} channels' fits: exponent {num(geo_exp)}")]


def _mean_fit(names, exponent_of: dict, offset_of: dict, shift: float):
    """The geometric mean's fit: the mean of the fitted channels' exponents and offsets (display unit), and how many."""
    fits = _channel_fits(names, exponent_of, offset_of, shift)
    if not fits:
        return float("nan"), float("nan"), 0
    e = np.array([v[0] for v in fits.values()])
    o = np.array([v[1] for v in fits.values()])
    return float(e.mean()), float(o.mean()), len(fits)


def _channel_table(ap: Aperiodic, names, areas: dict) -> dict:
    """Every channel's exponent and R squared (the stored PSDAperiodic table's), for the page's table beside the plot
    (sorted by a click on a header; a click on a row shows that channel's spectrum and fit)."""
    exponent_of = dict(zip(ap.names, ap.exponent))
    r2_of = dict(zip(ap.names, ap.r_squared))
    return {"names": list(names), "areas": [areas.get(nm, "") or "Extra" for nm in names],
            "exponent": arr([exponent_of.get(nm, np.nan) for nm in names]),
            "r2": arr([r2_of.get(nm, np.nan) for nm in names])}


def _hz_ticks(low: float, high: float) -> dict:
    """A log frequency axis labeled plainly at 1, 2 and 5 times the powers of ten (0.5, 1, 2, 5, 10, 20, 50 Hz),
    40 Hz too when it is the top of the range, from just below ``low`` to just above ``high``."""
    steps = sorted({v * d for d in (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0) for v in (1.0, 2.0, 5.0)} | {40.0})
    vals = [v for v in steps if low * 0.999 <= v <= high * 1.001]
    if 40.0 in vals and 50.0 in vals:
        vals.remove(40.0)
    pad = 10 ** 0.04
    return {"tickmode": "array", "tickvals": vals, "ticktext": [f"{v:g}" for v in vals],
            "range": [float(np.log10(low / pad)), float(np.log10(high * pad))]}


def fit_note(ap: Aperiodic, freqs: np.ndarray) -> str:
    """The figure's note: the spectrum drawn is the one each line was fitted to, its steps and range, the bins the
    fit left out (or none), and that a straight line cannot follow a spectrum that bends, R squared saying how well."""
    step = float(np.median(np.diff(freqs))) if len(freqs) > 1 else float("nan")
    left = [float(f) for f in ap.block.get("bins_left_out_hz") or []]
    r2 = (ap.summary or {}).get("r_squared")
    out = (f"The spectrum drawn is the one the lines are fitted to, in {num(step)} Hz steps from {num(float(freqs[0]))} "
           f"to {num(float(freqs[-1]))} Hz; the average is the mean of the channels' spectra. ")
    out += (f"Left out of the fit: {_ranges(left, step)} (open rings on the average)." if left else
            "No bin of it was left out of the fit.")
    return out + (" A straight line cannot follow a spectrum that bends: R squared, " + r_squared(r2) + " for the average, "
                  "says how well it does.")


def _ranges(freqs, step: float) -> str:
    """Frequencies in words, runs of neighboring bins as ranges: "48 to 52 Hz and 98 to 102 Hz"."""
    runs: List[List[float]] = []
    for f in sorted(freqs):
        if runs and np.isfinite(step) and f - runs[-1][-1] <= step * 1.01:
            runs[-1].append(f)
        else:
            runs.append([f])
    words = [f"{num(r[0])} to {num(r[-1])} Hz" if len(r) > 1 else f"{num(r[0])} Hz" for r in runs]
    return ", ".join(words[:-1]) + " and " + words[-1] if len(words) > 1 else words[0]


def _fit_range(s: dict, lo: float, hi: float, left_out) -> None:
    """The fit's range as two lines at its ends (as BIDS Manager draws it), named above the plot, and each mains
    frequency the fit left out dotted (on a log axis plotly places a shape by its values and an annotation by the
    log10 of its value)."""
    for f in (lo, hi):
        add_shape(s, {"type": "line", "xref": "x", "x0": float(f), "x1": float(f), "yref": "paper", "y0": 0, "y1": 1,
                      "line": {"color": "@p:line.fit", "width": 1.2}, "layer": "below"})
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
             "name": "channels", "hovertemplate": "exponent %{x:,.3~r}<extra>channels</extra>"}]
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


__all__ = ["aperiodic_distribution", "aperiodic_fit", "fit_note", "global_rows", "power_unit", "r_squared"]
