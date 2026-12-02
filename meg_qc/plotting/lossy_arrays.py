"""The values two report options store with less: long traces as their
envelope, heatmaps in 32-bit floats (M3.1g).

Both options lose something (:mod:`meg_qc.plotting.report_options`), each in
one place and the same way for every report kind:

* ``trace_envelope``: a line over time of more than 2 x
  :data:`~meg_qc.plotting.report_options.ENVELOPE_BINS` samples (a scatter
  or scattergl trace drawn as a line, its x axis titled as time, its times
  in order) is drawn through, for each of ``ENVELOPE_BINS`` equal spans of
  its samples, the sample with the lowest and the sample with the highest
  value, in time order, and its first and last sample
  (:func:`envelope_indices`): every point drawn is a real sample at its real
  time, so a hover shows a true value and every peak and dip stays, but
  zooming in shows the envelope, not every sample. A NaN in a span (a gap
  in the line) keeps its first NaN sample, so the gap stays. Marker traces,
  event traces (lines with markers), every other trace, and a line that
  holds another per-point array or whose x or y a control sets are
  untouched.
* ``heatmap_float32``: the values of every heatmap trace (its ``z``, and any
  other array of numbers of it as large: a cohort overview's raw values in
  ``customdata``; never its coordinates ``x`` and ``y``) and the values its
  controls give it (a channel x epoch map's variants) are stored as 32-bit
  floats in plotly's binary form: NaN
  stays NaN; a heatmap with a value beyond what a 32-bit float holds (larger
  than its largest, or not zero and smaller than its smallest normal
  number) keeps its 64-bit values, nothing clipped.

An array is read in either form a page holds it (plotly's binary form, which
plotly 6 and later write, or a list) and written back as plotly writes it
(given to plotly in a figure of its own, as
:mod:`meg_qc.plotting.trace_arrays` does): with plotly 5, which writes lists
only, an envelope is written as lists and a heatmap is left as it is (its
values are their text: there is no binary form to store 32-bit floats in).

The page being built starts with :func:`start` (from
:func:`meg_qc.plotting.lazy_figures.start_page`), every figure's payload
passes :func:`reduce`, :func:`changed` counts what was changed on the page,
and :func:`sentences_html` is what the page says of it (each option's
``note``, near the page's top: :func:`meg_qc.plotting.page_sections.note_html`).
"""

from __future__ import annotations

import base64
import re
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import plotly.graph_objects as go

from meg_qc.plotting.control_arrays import data_updates, named_traces, trace_type
from meg_qc.plotting.report_options import ENVELOPE_BINS, OPTIONS, ReportOptions

#: What the page being built changes, and how many of each it changed.
_page: Dict[str, object] = {}
#: The largest float32, and its smallest normal number: a value beyond them
#: is not within float32 rounding of itself.
_F32 = np.finfo(np.float32)
#: An x axis titled as time ("Time (s)", "time, (s)", "Time, s").
_TIME = re.compile(r"\btime\b", re.IGNORECASE)
#: A heatmap's coordinates: never its values, however many they are (a
#: heatmap of one row has as many x as values; a z held as a list of rows is
#: as long as its rows).
_AXES = ("x", "y")


def start(options: ReportOptions = ReportOptions()) -> None:
    """Start a page built with ``options``: nothing changed on it yet."""
    _page.update(trace_envelope=options.trace_envelope, heatmap_float32=options.heatmap_float32,
                 changed={"trace_envelope": 0, "heatmap_float32": 0})


start()


def changed() -> Dict[str, int]:
    """How many lines the page drew as their envelope and how many heatmaps
    it stored in 32-bit floats, by option."""
    return dict(_page["changed"])


def add_changed(counts: Dict[str, int]) -> None:
    """Count on the page being built what a part of it built elsewhere
    changed (its :func:`changed`; :mod:`meg_qc.plotting.tab_processes`)."""
    for name, count in counts.items():
        _page["changed"][name] += count


def sentences_html(options: ReportOptions) -> str:
    """For each option of ``options`` with a ``note`` (one that loses
    something), its sentence with how many things it changed on the page
    being built, when it changed any."""
    counts = _page["changed"]
    return "".join(f"<p>{option.note.format(count=counts[option.name])}</p>" for option in OPTIONS
                   if option.note and getattr(options, option.name) and counts.get(option.name))


def reduce(figure: dict, controls: List[dict]) -> None:
    """Store a figure's payload (its JSON and the controls drawn under it,
    changed in place) with what the page's options lose."""
    traces = figure.get("data") or []
    if _page["trace_envelope"]:
        set_by_controls = _set_by_controls(controls, len(traces))
        for index, trace in enumerate(traces):
            if index not in set_by_controls and _enveloped(trace, figure.get("layout") or {}):
                _page["changed"]["trace_envelope"] += 1
    if _page["heatmap_float32"]:
        _page["changed"]["heatmap_float32"] += _float32_heatmaps(traces, controls)


# ---------------------------------------------------------------------------
# Long traces as an envelope
# ---------------------------------------------------------------------------

def envelope_indices(values: np.ndarray, bins: int = ENVELOPE_BINS) -> np.ndarray:
    """The samples a line of ``values`` (more than ``2 * bins`` of them) is
    drawn through, in time order: its first and last sample and, for each of
    ``bins`` equal spans of its samples, the first sample with the span's
    lowest value and the first with its highest (NaN left out), and the
    span's first NaN when it holds one."""
    values = np.asarray(values, dtype=float)
    edges = (np.arange(bins + 1) * values.size) // bins
    span = np.repeat(np.arange(bins), np.diff(edges))
    valid = ~np.isnan(values)
    lowest = np.minimum.reduceat(np.where(valid, values, np.inf), edges[:-1])
    highest = np.maximum.reduceat(np.where(valid, values, -np.inf), edges[:-1])
    masks = (valid & (values == lowest[span]), valid & (values == highest[span]), ~valid)
    firsts = [_first_per_span(np.flatnonzero(mask), span) for mask in masks]
    return np.unique(np.concatenate([[0, values.size - 1]] + firsts))


def _first_per_span(indices: np.ndarray, span: np.ndarray) -> np.ndarray:
    """Of sorted sample ``indices``, the first in each span."""
    if not indices.size:
        return indices
    return indices[np.r_[True, span[indices[1:]] != span[indices[:-1]]]]


def _enveloped(trace: dict, layout: dict) -> bool:
    """Draw ``trace`` (its JSON, changed in place) through its envelope when
    it is a long line over time; True when it was."""
    line = _long_line_over_time(trace, layout)
    if line is None:
        return False
    x, y = line
    keep = envelope_indices(y)
    written = _plotly_json(trace.get("type", "scatter"), {"x": x[keep], "y": y[keep]})
    trace["x"], trace["y"] = written["x"], written["y"]
    return True


def _long_line_over_time(trace: dict, layout: dict) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """A trace's x and y when it is a line over time of more than 2 x
    ``ENVELOPE_BINS`` samples (:func:`_drawn_as_long_line`, its times finite
    and in order, no other array per sample); None for any other trace."""
    if not _drawn_as_long_line(trace, layout):
        return None
    x, y = numbers(trace.get("x")), numbers(trace.get("y"))
    if x is None or y is None or x.ndim != 1 or x.shape != y.shape or _per_point(trace, x.size):
        return None
    return (x, y) if np.isfinite(x).all() and not (np.diff(x) < 0).any() else None


def _drawn_as_long_line(trace: dict, layout: dict) -> bool:
    """A scatter or scattergl drawn as lines, of more than 2 x
    ``ENVELOPE_BINS`` points, its x axis titled as time."""
    return (trace.get("type", "scatter") in ("scatter", "scattergl") and trace.get("mode", "lines") == "lines"
            and _length(trace.get("x")) > 2 * ENVELOPE_BINS and _titled_time(layout, trace.get("xaxis") or "x"))


def _titled_time(layout: dict, axis: str) -> bool:
    """True when the x axis ``axis`` (``x``, ``x2``), or the axis it matches,
    is titled as time."""
    for _ in range(2):
        held = layout.get("xaxis" + axis[1:]) or {}
        title = held.get("title")
        text = title.get("text") if isinstance(title, dict) else title
        if text and _TIME.search(str(text)):
            return True
        if not held.get("matches"):
            return False
        axis = held["matches"]
    return False


def _per_point(trace: dict, size: int) -> bool:
    """True when the trace holds an array of ``size`` values besides its x
    and y (hover texts, colors per point): the envelope would part them."""
    stack = [value for key, value in trace.items() if key not in ("x", "y")]
    while stack:
        value = stack.pop()
        if isinstance(value, dict) and not _typed(value):
            stack.extend(value.values())
        elif _length(value) == size:
            return True
    return False


def _set_by_controls(controls: List[dict], n_traces: int) -> set:
    """The traces whose x or y a control sets (restyle and update buttons)."""
    found = set()
    for control in controls:
        for button in control.get("buttons", ()):
            for update, indices in data_updates(button):
                if "x" in update or "y" in update:
                    found.update(named_traces(indices, n_traces) or range(n_traces))
    return found


# ---------------------------------------------------------------------------
# Heatmaps in 32-bit floats
# ---------------------------------------------------------------------------

def _float32_heatmaps(traces: List[dict], controls: List[dict]) -> int:
    """Store the values of the heatmap traces and those their controls give
    them as 32-bit floats; returns the number of heatmap traces stored so."""
    heatmaps = [trace for trace in traces if trace.get("type") == "heatmap"]
    if not heatmaps:
        return 0
    smallest = min(_length(trace.get("z")) for trace in heatmaps)
    _as_float32([(values, place, key) for values, place, key in _heatmap_entries(controls, traces)
                 if key == "z" or (key not in _AXES and _length(values[place]) >= smallest)])
    return sum(_trace_float32(trace) for trace in heatmaps)


def _trace_float32(trace: dict) -> bool:
    """Store a heatmap trace's z, and its arrays as large but its
    coordinates, as 32-bit floats; True when any was."""
    size = max(1, _length(trace.get("z")))
    return _as_float32([(trace, key, key) for key, value in trace.items()
                        if key not in _AXES and _length(value) >= size]) > 0


def _heatmap_entries(controls: List[dict], traces: List[dict]) -> Iterator[Tuple[list, int, str]]:
    """Each value a control's restyle or update button gives to heatmap
    traces (one per trace, plotly.js's rule): its list, place and property."""
    for control in controls:
        for button in control.get("buttons", ()):
            for update, indices in data_updates(button):
                for key, values in update.items():
                    if not isinstance(values, list):
                        continue
                    for place in range(len(values)):
                        if trace_type(traces, indices, len(values), place) == "heatmap":
                            yield values, place, key


def _as_float32(held: List[Tuple[object, object, str]]) -> int:
    """Each value at ``holder[place]`` that is an array of 64-bit floats in
    plotly's binary form or one a page holds as text (a control's values
    with a NaN, a list or a numpy array of floats: the NaN written as null,
    read back as NaN), stored as
    32-bit floats as plotly writes them for the heatmap property ``prop``,
    unless one of its values is beyond what a float32 holds (then left), or
    plotly writes no binary form (plotly 5: left). Returns how many were
    stored."""
    stored = 0
    for holder, place, prop in held:
        value = holder[place]
        array = numbers(value) if (_typed(value) and value.get("dtype") == "f8") or _held_as_text(value) else None
        if array is None or not _fits_float32(array):
            continue
        written = _plotly_json("heatmap", {prop: array.astype(np.float32)}).get(prop)
        if _typed(written):
            holder[place] = written
            stored += 1
    return stored


def _held_as_text(value) -> bool:
    """A list, or a numpy array of floats: what a page writes as text."""
    return isinstance(value, list) or (isinstance(value, np.ndarray) and value.dtype.kind == "f")


def _fits_float32(array: np.ndarray) -> bool:
    """True when every finite value is within float32 rounding of itself:
    zero, or of a magnitude from float32's smallest normal number to its
    largest (NaN and infinities stay what they are)."""
    finite = np.abs(array[np.isfinite(array)])
    finite = finite[finite != 0]
    return not finite.size or (finite.max() <= _F32.max and finite.min() >= _F32.tiny)


# ---------------------------------------------------------------------------
# Arrays in either form a page holds them
# ---------------------------------------------------------------------------

def _typed(value) -> bool:
    return isinstance(value, dict) and "dtype" in value and "bdata" in value


def numbers(value) -> Optional[np.ndarray]:
    """An array of a payload as numbers: plotly's binary form (in its shape),
    a list of numbers (None read as NaN), or a numpy array of numbers; None
    for anything else."""
    if _typed(value):
        array = np.frombuffer(base64.b64decode(value["bdata"]), dtype=np.dtype(value["dtype"]))
        shape = value.get("shape")
        return array.reshape([int(n) for n in str(shape).split(",")]) if shape else array
    if isinstance(value, np.ndarray):
        return value if value.dtype.kind in "iuf" else None
    return _list_numbers(value) if isinstance(value, list) and value else None


def _list_numbers(value: list) -> Optional[np.ndarray]:
    """A list of numbers (or of lists of numbers, of one length) as floats,
    None read as NaN; None for a list of anything else (text, even text of a
    number; bools; ragged lists)."""
    try:
        array = np.array(value)
    except ValueError:  # ragged
        return None
    if array.dtype.kind in "iuf":
        return array.astype(float)
    if array.dtype.kind != "O" or not all(item is None or type(item) in (int, float) for item in array.flat):
        return None
    return np.array([np.nan if item is None else item for item in array.flat], dtype=float).reshape(array.shape)


def _length(value) -> int:
    """How many values an array holds (0 for anything that is not one)."""
    if _typed(value):
        text = str(value["bdata"])
        return (len(text) * 3 // 4 - len(text) + len(text.rstrip("="))) // np.dtype(value["dtype"]).itemsize
    if isinstance(value, (list, np.ndarray)):
        return int(np.size(value)) if isinstance(value, np.ndarray) else len(value)
    return 0


def _plotly_json(kind: str, arrays: Dict[str, np.ndarray]) -> dict:
    """Plotly's JSON of ``arrays`` as properties of a trace of type ``kind``
    (a figure of their own: plotly 6 and later write each in binary form,
    plotly 5 as its numbers)."""
    return go.Figure(data=[{"type": kind, **arrays}], layout={"template": {}}).to_plotly_json()["data"][0]
