"""What every figure of the reports is made of (M3.3).

A figure is a **spec**: a plain dict the page draws with plotly (``data``,
``layout``), plus what the page needs around it: its ``controls`` (the buttons
under it and the Style menu's choices), its ``kind`` (what the Plot settings
drawer groups it by), its ``size`` (the smallest and the preferred size, in CSS
pixels, from what it holds: the layout never draws it below the smallest), the
indexes of its QC elements (``qc``: traces, shapes and annotations the QC switch
hides without drawing the figure again) and its explanation's id (``help``).

Numbers go into a spec in plotly's binary form (:func:`arr`): every value
kept, a quarter to a third of the text a list takes. Colors are tokens the page
resolves for the palette, the reading mode and the theme the reader chose
(:mod:`meg_qc.report.palette`): ``@p:<group>.<name>`` for a palette color,
``@u:<token>`` for an interface color, ``@cs:<name>`` for a color scale, each
optionally ``/<alpha>``.
"""
from __future__ import annotations

import base64
import math
from typing import Iterable, List, Optional, Sequence

import numpy as np

#: A figure's QC marks: the halo drawn under a mark so it never blends with the colors under it.
HALO = "@u:halo"
#: The marks of the flags a map can show: (key, symbol, color token): a ring or a square.
MARKS = (("noisy", "circle-open", "@p:flag.noisy"), ("flat", "square-open", "@p:flag.flat"),
         ("high", "circle-open", "@p:flag.high"), ("poor", "square-open", "@p:flag.poor_fit"))


def arr(values, dtype: str = "f8") -> dict:
    """``values`` as plotly's binary array (``{"dtype", "bdata"[, "shape"]}``): every value kept, NaN read by
    plotly as a gap. ``dtype``: "f8" (default), "f4" (32-bit floats), "i4", "u1" ..."""
    np_type = {"f8": np.float64, "f4": np.float32, "i4": np.int32, "i2": np.int16, "i1": np.int8, "u1": np.uint8,
               "u2": np.uint16, "u4": np.uint32}[dtype]
    a = np.ascontiguousarray(np.asarray(values, dtype=np_type))
    out = {"dtype": dtype, "bdata": base64.b64encode(a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes()).decode()}
    if a.ndim > 1:
        out["shape"] = ", ".join(str(n) for n in a.shape)
    return out


def decoded(value) -> np.ndarray:
    """A binary array (:func:`arr`) or a list back as numpy (the tests and the checks read specs with it)."""
    if isinstance(value, dict) and "bdata" in value:
        kind = {"f8": "<f8", "f4": "<f4", "i4": "<i4", "i2": "<i2", "i1": "i1", "u1": "u1", "u2": "<u2",
                "u4": "<u4"}[value["dtype"]]
        a = np.frombuffer(base64.b64decode(value["bdata"]), dtype=kind)
        if value.get("shape"):
            a = a.reshape([int(x) for x in str(value["shape"]).split(",")])
        return a
    return np.asarray(value)


def finite(values) -> np.ndarray:
    v = np.asarray(values, dtype=float).ravel()
    return v[np.isfinite(v)]


def num(value: Optional[float], digits: int = 3) -> str:
    """A number for a sentence or a table: ``digits`` significant digits, plain notation where it reads
    (1,234, 0.0123), scientific beyond; "n/a" for none."""
    if value is None:
        return "n/a"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(v):
        return "n/a"
    if v == 0:
        return "0"
    a = abs(v)
    if 1e-3 <= a < 1e6:
        decimals = max(0, digits - 1 - int(math.floor(math.log10(a))))
        text = f"{v:,.{decimals}f}"
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return text
    return f"{v:.{digits - 1}e}".replace("e+0", "e").replace("e-0", "e-").replace("e+", "e")


def percent(value: Optional[float], digits: int = 1) -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:.{digits}f} %"


def spec(data: List[dict], layout: dict, *, kind: str, size: Sequence[Sequence[int]], help: Optional[str] = None,
         controls: Optional[List[dict]] = None, config: Optional[dict] = None, **extra) -> dict:
    """A figure spec (see the module's text). ``size``: ((min width, min height), (preferred width, preferred
    height)) in CSS pixels."""
    (min_w, min_h), (pref_w, pref_h) = size
    out = {"data": data, "layout": layout, "kind": kind, "controls": controls or [],
           "qc": {"traces": [], "shapes": [], "annotations": []},
           "size": {"min": [int(min_w), int(min_h)], "pref": [int(pref_w), int(pref_h)]}}
    if help:
        out["help"] = help
    if config:
        out["config"] = config
    out.update(extra)
    return out


def add_trace(s: dict, trace: dict, qc: bool = False) -> int:
    """Add a trace; a QC trace is tagged (``meta`` "qc") and listed, so the QC switch hides it."""
    if qc:
        trace["meta"] = "qc"
    s["data"].append(trace)
    index = len(s["data"]) - 1
    if qc:
        s["qc"]["traces"].append(index)
    return index


def add_shape(s: dict, shape: dict, qc: bool = False) -> int:
    shapes = s["layout"].setdefault("shapes", [])
    if qc:
        shape["name"] = "qc"
    shapes.append(shape)
    if qc:
        s["qc"]["shapes"].append(len(shapes) - 1)
    return len(shapes) - 1


def add_annotation(s: dict, annotation: dict, qc: bool = False) -> int:
    annotations = s["layout"].setdefault("annotations", [])
    if qc:
        annotation["name"] = "qc"
    annotations.append(annotation)
    if qc:
        s["qc"]["annotations"].append(len(annotations) - 1)
    return len(annotations) - 1


def qc_marks(s: dict, x, y, *, symbol: str, color: str, size: float, name: str, text: Sequence[str] = (),
             legend: bool = True, width: float = 2.2, legendgroup: Optional[str] = None, xaxis: Optional[str] = None,
             yaxis: Optional[str] = None) -> List[int]:
    """QC marks (rings or squares) on a 2-D figure, each over a bright halo so it never blends with the colors
    under it: a halo trace (wider, in the halo color) and the mark itself, both tagged QC."""
    x, y = list(x), list(y)
    if not x:
        return []
    common = {"type": "scatter", "x": x, "y": y, "mode": "markers", "legendgroup": legendgroup or name,
              "hoverinfo": "skip"}
    if xaxis:
        common["xaxis"] = xaxis
    if yaxis:
        common["yaxis"] = yaxis
    # an open symbol is drawn in its marker's color, as wide as its line
    halo = dict(common, name=name, showlegend=False,
                marker={"symbol": symbol, "size": size, "color": HALO, "line": {"width": width + 3.4, "color": HALO}})
    mark = dict(common, name=name, showlegend=legend,
                marker={"symbol": symbol, "size": size, "color": color, "line": {"width": width, "color": color}})
    if text:
        mark["text"] = list(text)
        mark["hovertemplate"] = "%{text}<extra></extra>"
        del mark["hoverinfo"]
    return [add_trace(s, halo, qc=True), add_trace(s, mark, qc=True)]


def hover_word(ch_type: str, system: str = "") -> str:
    """What a channel is, in words (BIDS Manager's sensor words)."""
    from meg_qc.systems import is_axial

    if ch_type == "grad":
        return "axial gradiometer" if is_axial(system) else "planar gradiometer"
    return {"mag": "magnetometer", "eeg": "EEG electrode"}.get(ch_type, "channel")


def hover_line(name: str, ch_type: str, area: str, what: str, value: Optional[float], unit: str = "",
               system: str = "") -> str:
    """One channel in a hover: its name, what it is, its brain area and the value
    (``MEG0112, planar gradiometer (Left Frontal): STD 28.8 fT/cm``)."""
    region = f" ({area})" if area else ""
    v = "n/a" if value is None or not np.isfinite(value) else num(value)
    return f"{name}, {hover_word(ch_type, system)}{region}: {what} {v}{(' ' + unit) if unit else ''}"


def color_bar(title: str, unit: str = "", *, x: float = 1.02, length: float = 0.8, two: bool = False,
              index: int = 0, below: bool = False) -> dict:
    """A color bar with its title above it, at the right of the plot; when a figure holds two (``two``, this one
    the ``index``-th), each lies horizontally above the plot, in its half, so their titles never meet (``below``:
    under the plot, their titles under them: a 3-D scene keeps its top for the mode bar)."""
    text = f"{title} ({unit})" if unit else title
    if two:
        side, y, anchor = ("bottom", 0.0, "top") if below else ("top", 1.0, "bottom")
        return {"title": {"text": text, "side": side}, "orientation": "h", "x": 0.25 + 0.5 * index, "xanchor": "center",
                "y": y, "yanchor": anchor, "len": 0.42, "thickness": 10, "outlinewidth": 0, "xpad": 4, "ypad": 6}
    return {"title": {"text": text, "side": "top"}, "x": x, "len": length, "thickness": 12, "outlinewidth": 0,
            "xpad": 6, "ypad": 4}


def axis(title: str = "", **kw) -> dict:
    """An axis with its title, its margin made for its labels (plotly's automargin), and ``kw`` as given."""
    out = {"title": {"text": title}, "automargin": True}
    out.update(kw)
    return out


def legend_below() -> dict:
    """A legend under the plot, wrapping as wide as the figure (never past its edge)."""
    return {"orientation": "h", "x": 0, "xanchor": "left", "y": -0.18, "yanchor": "top", "bgcolor": "rgba(0,0,0,0)"}


def unique(values: Iterable) -> List:
    return list(dict.fromkeys(values))


def area_token(area: str) -> str:
    return f"@p:area.{area or 'Extra'}"


__all__ = ["HALO", "MARKS", "add_annotation", "add_shape", "add_trace", "area_token", "arr", "axis", "color_bar", "decoded",
           "finite", "hover_line", "hover_word", "legend_below", "num", "percent", "qc_marks", "spec", "unique"]
