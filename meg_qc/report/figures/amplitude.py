"""The STD and the PtP of each channel: their distribution and the channel x epoch map (M3.3).

* :func:`distribution`: every channel's value over the recording as a dot by
  brain area over the box of the channels (today's figure: one dot per channel,
  jittered the same way on every build), each area a legend entry that hides or
  shows its channels; with QC on, the calculation's two thresholds (the mean of
  the channels plus and minus ``std_lvl`` times their standard deviation) and
  the noisy and flat channels ringed and framed.
* :func:`over_epochs`: each channel's median (or 95th percentile) over the epochs, as the calculation's summaries
  compute it: what the subject maps open on (and what the dataset maps draw).
* :func:`channel_epoch_map`: every channel in every epoch, as data the page draws
  (``t``: "cem", :file:`assets/kinds.js`): the matrix in the channels' natural
  order, which the page sorts by each channel's median over the epochs, with the
  profiles along the top (over channels, with the bands of the middle 50 % and
  90 %) and the right (over epochs), their Median, Mean and Upper tail buttons
  and the channel order buttons (today's figure, every element kept); with QC on,
  the cells the thresholds flag under a veil and the flagged epochs outlined.
"""
from __future__ import annotations

import zlib
from typing import List, Optional

import numpy as np

from meg_qc.report.figures.common import add_annotation, add_shape, arr, axis, hover_line, num, qc_marks, spec
from meg_qc.report.measures import Amplitude
from meg_qc.report.palette import area_order

#: What each measure is called on its figures.
WORDS = {"std": ("STD", "Standard deviation"), "ptp": ("PtP", "Peak-to-peak amplitude")}
BOX_WIDTH = 0.4


def over_epochs(amp: Amplitude, q: float = 0.5) -> np.ndarray:
    """Each channel's quantile ``q`` of its values over the epochs (NaN for a channel with none), with the
    summaries' own quantile (:func:`meg_qc.summary_tables.nan_quantile`, numpy's, bit for bit): the median (0.5) is the
    dataset STD map's value, the 95th percentile the dataset PtP map's."""
    from meg_qc.summary_tables import nan_quantile

    return np.asarray(nan_quantile(amp.matrix, q, axis=1), float)


def thresholds(amp: Amplitude):
    """The calculation's two thresholds over the channels' values: (noisy above, flat below), NaN without
    ``std_lvl``."""
    v = amp.values[np.isfinite(amp.values)]
    if not v.size or not np.isfinite(amp.std_lvl):
        return float("nan"), float("nan")
    mean, sd = float(np.mean(v)), float(np.std(v))
    return mean + amp.std_lvl * sd, mean - amp.std_lvl * sd


def _jitter(name: str) -> float:
    """A channel's place across the box: the same on every build (from its name)."""
    return ((zlib.crc32(name.encode("utf-8")) % 10_000) / 10_000.0 - 0.5) * 0.4 * BOX_WIDTH


def distribution(amp: Amplitude, areas: dict, system: str, *, help: Optional[str] = None) -> Optional[dict]:
    short, long = WORDS[amp.measure]
    ok = np.isfinite(amp.values)
    if not ok.any():
        return None
    names = [n for n, k in zip(amp.names, ok) if k]
    values = amp.values[ok]
    s = channel_dots(names, values, areas, system, amp.ch_type, short, amp.unit,
                     f"{long} over the recording ({amp.unit})", help=help)
    _threshold_lines(s, amp)
    _flag_rings(s, amp, dict(zip(names, values)))
    return s


def channel_dots(names, values, areas: dict, system: str, ch_type: str, what: str, unit: str, title: str, *,
                 help: Optional[str] = None) -> dict:
    """Every channel's value as a dot by brain area over the box of the channels (a distribution figure: the STD's,
    the PtP's, the drift's), the axis titled ``title``; the thresholds and flags are the caller's."""
    data = [{"type": "box", "x": arr(values), "y0": 0, "orientation": "h", "name": "channels", "boxpoints": False,
             "width": BOX_WIDTH, "line": {"width": 1, "color": "@u:fg2"}, "fillcolor": "@u:fg2/0.08",
             "showlegend": False, "hovertemplate": f"{what}: %{{x:,.3~r}} {unit}<extra>channels</extra>"}]
    data += _area_dots(ch_type, what, unit, names, values, areas, system)
    return spec(data, {"xaxis": axis(title), "yaxis": {"visible": False, "range": [-0.5, 0.5], "fixedrange": True},
                       "margin": {"l": 10, "r": 10, "t": 10, "b": 10}, "showlegend": True,
                       "legend": {"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom",
                                  "groupclick": "togglegroup", "bgcolor": "rgba(0,0,0,0)"},
                       "hovermode": "closest"},
                kind="Distribution", size=((360, 330), (620, 390)), help=help)


def _area_dots(ch_type: str, short: str, unit: str, names, values, areas: dict, system: str) -> List[dict]:
    """The channels' dots, one trace per brain area (in the areas' order), each a legend entry."""
    by_area = {}
    for n, v in zip(names, values):
        by_area.setdefault(areas.get(n, "") or "Extra", []).append((n, v))
    data = []
    for area in area_order(list(by_area)):
        members = by_area[area]
        data.append({"type": "scatter", "x": arr([v for _n, v in members]), "y": arr([_jitter(n) for n, _v in members]),
                     "mode": "markers", "marker": {"size": 6, "color": f"@p:area.{area}",
                                                   "line": {"width": 0.5, "color": "@u:plot"}},
                     "name": area, "legendgroup": area,
                     "customdata": [hover_line(n, ch_type, area, short, v, unit, system) for n, v in members],
                     "hovertemplate": "%{customdata}<extra></extra>"})
    return data


#: What a threshold's label carries so the page keeps it inside the plot at every width and value (page.js
#: ``placeThresholds``): on the side of its line it ``prefers`` when it fits, else the other, ``gap`` pixels away.
INSIDE = {"inside": True, "gap": 4}


def _threshold_lines(s: dict, amp: Amplitude) -> None:
    """The calculation's two thresholds as dashed lines with their values at the foot of the plot (QC): the legend
    is above the plot, and the dots are in its middle; each label inside the plot (:data:`INSIDE`)."""
    noisy_at, flat_at = thresholds(amp)
    for value, word, color, anchor in ((noisy_at, "noisy above", "@p:flag.noisy", "left"),
                                       (flat_at, "flat below", "@p:flag.flat", "right")):
        if not np.isfinite(value):
            continue
        add_shape(s, {"type": "line", "xref": "x", "x0": value, "x1": value, "yref": "paper", "y0": 0, "y1": 1,
                      "line": {"color": color, "width": 1.6, "dash": "dash"}}, qc=True)
        add_annotation(s, {"xref": "x", "x": value, "yref": "paper", "y": 0.02, "yanchor": "bottom", "xanchor": anchor,
                           "xshift": 4 if anchor == "left" else -4, "text": f"{word} {num(value)} {amp.unit}",
                           "showarrow": False, "font": {"size": 11, "color": color}, "bgcolor": "@u:surface/0.8",
                           **INSIDE, "prefers": anchor}, qc=True)


def _flag_rings(s: dict, amp: Amplitude, position: dict) -> None:
    """The noisy channels ringed and the flat ones framed (QC), at their dots."""
    short = WORDS[amp.measure][0]
    for key, symbol, color, label in (("noisy", "circle-open", "@p:flag.noisy", f"noisy by {short}"),
                                      ("flat", "square-open", "@p:flag.flat", f"flat by {short}")):
        flagged = [n for n in getattr(amp, key) if n in position]
        if flagged:
            qc_marks(s, [position[n] for n in flagged], [_jitter(n) for n in flagged], symbol=symbol, color=color,
                     size=12, name=f"{label} ({len(flagged)})", text=[f"{n}: {label}" for n in flagged])


def channel_epoch_map(amp: Amplitude, areas: dict, *, dtype: str = "f8", help: Optional[str] = None) -> Optional[dict]:
    """The channel x epoch map as data the page draws (see the module's text); None when not epoched."""
    if amp.matrix is None or not amp.epochs:
        return None
    short, long = WORDS[amp.measure]
    m = amp.matrix
    zmin, zmax = _color_range(m)
    layout = {
        "xaxis": {"domain": [0.0, 0.84], "anchor": "y", "showticklabels": False, "automargin": True},
        "yaxis": {"domain": [0.78, 1.0], "anchor": "x", "title": {"text": f"{short} ({amp.unit})"},
                  "automargin": True, "exponentformat": "none", "separatethousands": True},
        "xaxis3": {"domain": [0.0, 0.84], "anchor": "y3", "title": {"text": "Epoch"}, "matches": "x",
                   "automargin": True},
        "yaxis3": {"domain": [0.0, 0.72], "anchor": "x3", "automargin": True},
        "xaxis4": {"domain": [0.865, 1.0], "anchor": "y4", "showticklabels": True, "nticks": 3, "automargin": True,
                   "title": {"text": f"{short} ({amp.unit})"}},
        "yaxis4": {"domain": [0.0, 0.72], "anchor": "x4", "matches": "y3", "showticklabels": False},
        "margin": {"l": 10, "r": 86, "t": 10, "b": 10},
        "legend": {"orientation": "h", "x": 0, "y": 1.0, "yanchor": "bottom", "bgcolor": "rgba(0,0,0,0)"},
        "hovermode": "closest",
    }
    s = spec([], layout, kind="Heatmap", size=((560, 520), (1100, 660)), help=help)
    s.update({"t": "cem", "names": list(amp.names), "areas": [areas.get(n, "") for n in amp.names],
              "epochs": arr(amp.epochs, "i4"), "unit": amp.unit, "measure": short,
              "variants": [{"label": short, "z": arr(m.ravel(), dtype), "zmin": zmin, "zmax": zmax,
                            "title": f"{short}<br>({amp.unit})"}],
              "heat_name": f"{short} of each channel in each epoch"})
    flags = _cell_flags(amp)
    if flags or amp.flagged_epochs:
        s["flags"] = _flag_names(flags, amp)
    return s


def _color_range(m: np.ndarray):
    """The heatmap's color range: its values' 2nd to 98th percentile, or lowest to highest when those are equal or
    not finite (None, None without a finite value)."""
    fin = m[np.isfinite(m)]
    if not fin.size:
        return None, None
    zmin, zmax = float(np.nanquantile(fin, 0.02)), float(np.nanquantile(fin, 0.98))
    if not (np.isfinite(zmin) and np.isfinite(zmax)) or zmin == zmax:
        zmin, zmax = float(np.nanmin(fin)), float(np.nanmax(fin))
    return zmin, zmax


def _cell_flags(amp: Amplitude) -> dict:
    """The noisy and the flat cells as (row, column) pairs, for the kinds that flag any."""
    flags = {}
    for key in ("noisy", "flat"):
        cells = getattr(amp, f"{key}_cells")
        if cells is not None and cells.any():
            rows, cols = np.nonzero(cells)
            flags[key] = arr(np.column_stack([rows, cols]).ravel(), "i4")
    return flags


def _flag_names(flags: dict, amp: Amplitude) -> dict:
    """The cell flags with the flagged epochs and what each flag means, in the settings' numbers."""
    short, params = WORDS[amp.measure][0], amp.epoch_params
    flags["epochs"] = list(amp.flagged_epochs)
    flags["noisy_name"] = (f"noisy in the epoch ({short} above {num(params.get('noisy_channel_multiplier'))} x "
                           "the channel's mean)")
    flags["flat_name"] = (f"flat in the epoch ({short} below {num(params.get('flat_multiplier'))} x the "
                          "channel's mean)")
    flags["epoch_name"] = (f"epoch flagged (more than {num(params.get('allow_percent_noisy_flat_epochs'))} % of "
                           "the channels noisy or flat)")
    return flags


def numbers_rows(amp: Amplitude) -> List[List[str]]:
    """The numbers of one amplitude measure and channel type: (label, value) rows."""
    short, _long = WORDS[amp.measure]
    v = amp.values[np.isfinite(amp.values)]
    n = len(amp.names)
    rows = [["Channels", f"{n}"]]
    if v.size:
        rows += [[f"{short} over the recording: median", f"{num(float(np.median(v)))} {amp.unit}"],
                 [f"{short} over the recording: mean and standard deviation",
                  f"{num(float(np.mean(v)))} and {num(float(np.std(v)))} {amp.unit}"],
                 [f"{short} over the recording: lowest to highest",
                  f"{num(float(np.min(v)))} to {num(float(np.max(v)))} {amp.unit}"]]
    noisy_at, flat_at = thresholds(amp)
    if np.isfinite(noisy_at):
        rows += [["Noisy above (mean + std_lvl x standard deviation)",
                  f"{num(noisy_at)} {amp.unit} (std_lvl {num(amp.std_lvl)})"],
                 ["Flat below (mean - std_lvl x standard deviation)", f"{num(flat_at)} {amp.unit}"]]
    for key, word in (("noisy", "Noisy channels"), ("flat", "Flat channels")):
        names = getattr(amp, key)
        share = 100.0 * len(names) / n if n else 0.0
        rows.append([word, f"{len(names)} ({share:.1f} %)" + (f": {', '.join(names)}" if names else "")])
    if amp.epochs:
        rows += _epoch_rows(amp)
    return rows


def _epoch_rows(amp: Amplitude) -> List[List[str]]:
    """The numbers of an epoched measure: its epochs, the flagged ones, the rules and the flagged cells."""
    p = amp.epoch_params
    rows = [["Epochs", f"{len(amp.epochs)}"],
            ["Noisy epochs", f"{len(amp.noisy_epochs)}" + (f": {', '.join(map(str, amp.noisy_epochs))}"
                                                            if amp.noisy_epochs else "")],
            ["Flat epochs", f"{len(amp.flat_epochs)}" + (f": {', '.join(map(str, amp.flat_epochs))}"
                                                          if amp.flat_epochs else "")],
            ["A channel is noisy (flat) in an epoch when its value there is",
             f"above {num(p.get('noisy_channel_multiplier'))} x (below {num(p.get('flat_multiplier'))} x) its "
             "mean over the epochs"],
            ["An epoch is noisy (flat) when more than", f"{num(p.get('allow_percent_noisy_flat_epochs'))} % of "
                                                         "the channels are noisy (flat) in it"]]
    if amp.noisy_cells is not None:
        rows.append(["Channel-epoch cells flagged",
                     f"{int(amp.noisy_cells.sum())} noisy, "
                     f"{int(amp.flat_cells.sum()) if amp.flat_cells is not None else 0} flat of "
                     f"{amp.noisy_cells.size}"])
    return rows


__all__ = ["INSIDE", "WORDS", "channel_dots", "channel_epoch_map", "distribution", "numbers_rows", "over_epochs",
           "thresholds"]
