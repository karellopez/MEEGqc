"""The arrays a figure's controls give its traces, written as plotly writes a trace's arrays.

A figure's controls (its update menus, drawn as buttons under it:
:mod:`meg_qc.plotting.lazy_figures`) restyle or update its traces: such a
button's data update holds, for each property it sets, one entry per trace
(``Plotly.restyle(gd, {"x": [x0, x1]}, [2, 3])`` gives trace 2 ``x0`` and
trace 3 ``x1``), and an entry that is a list of numbers is the new array of
that trace's property (a dot's displaced positions, a heatmap's z in another
variant, a view's x and y), held as a list or a numpy array. Those lists were
most of the numbers a page still held as JSON text (3.1d). Each is written as
plotly writes that property's array for a trace of that type (as
:mod:`meg_qc.plotting.trace_arrays` writes a trace's own lists: a base64
typed array since plotly 6), which ``Plotly.restyle`` and ``Plotly.update``
of plotly.js 2.28 and later read as the list (plotly 5 writes the list as it
was), where that is shorter than its text: an array of two or three numbers
stays text. Only what changes no value is given as an array (a list,
:func:`meg_qc.plotting.trace_arrays.as_array`; a numpy array of finite
numbers, 1-D or 2-D: :func:`array_of`); an entry whose traces are not one
type, or a property plotly does not hold as an array, stays as it was.
Public plotly API only: a figure of the arrays, its ``to_plotly_json()`` and
a property read by its path.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import plotly.graph_objects as go

from meg_qc.plotting.payload_json import payload_text
from meg_qc.plotting.trace_arrays import as_array, kept

#: A control's array: the per-trace list holding it, its place there, the
#: type of the traces it is for, the property, the array.
_Entry = Tuple[list, int, str, str, np.ndarray]


def binary_controls(controls: List[Dict[str, object]], traces: List[dict]) -> None:
    """Write the arrays the ``controls`` (a payload's, changed in place) give
    the figure's ``traces`` (its JSON) as plotly writes them, where that is
    shorter than their text (:mod:`meg_qc.plotting.control_arrays`)."""
    entries = [entry for control in controls for button in control.get("buttons", ())
               for entry in _button_arrays(button, traces)]
    for (values, place, _kind, _key, _array), written in zip(entries, _written(entries)):
        if isinstance(written, dict) and len(payload_text(written)) < len(payload_text(values[place])):
            values[place] = written


def _button_arrays(button: dict, traces: List[dict]) -> List[_Entry]:
    """The arrays a restyle or update button gives the figure's traces (in
    its data updates, :func:`data_updates`)."""
    entries = []
    for update, indices in data_updates(button):
        for key, values in update.items():
            if not isinstance(values, list):
                continue
            for place, value in enumerate(values):
                array = array_of(value)
                kind = trace_type(traces, indices, len(values), place) if array is not None else None
                if kind is not None:
                    entries.append((values, place, kind, key, array))
    return entries


def array_of(value) -> Optional[np.ndarray]:
    """A control's entry as the array plotly is given for it, when that
    changes no value: a list (:func:`meg_qc.plotting.trace_arrays.as_array`),
    or a numpy array of finite ints or floats, 1-D or 2-D, as it is (written
    as its ``tolist()`` before); None for anything else."""
    if isinstance(value, list):
        return as_array(value)
    if (isinstance(value, np.ndarray) and value.dtype.kind in "iuf" and value.ndim in (1, 2) and value.size
            and np.isfinite(value).all()):
        return value
    return None


def data_update(button: dict, arguments: str = "args") -> Tuple[dict, object]:
    """A button's data update and the traces it is for (None: all), in its
    ``arguments`` (its ``args``, or its ``args2``), as plotly.js reads
    ``restyle(gd, update, traces)`` and ``update(gd, dataUpdate,
    layoutUpdate, traces)``; an empty update for any other method."""
    args = button.get(arguments) or []
    first = 1 if button.get("method") == "update" else 0
    if button.get("method") not in ("restyle", "update") or not args or not isinstance(args[0], dict):
        return {}, None
    return args[0], (args[first + 1] if len(args) > first + 1 else None)


def data_updates(button: dict) -> List[Tuple[dict, object]]:
    """Every data update a button gives the figure's traces (each with the
    traces it is for): its ``args``'s and, for a button holding its data in
    a second form (a channel x epoch map's "Heat" button: the variant in the
    natural channel order), its ``args2``'s."""
    return [data_update(button, arguments) for arguments in ("args", "args2") if arguments in button]


def trace_type(traces: List[dict], indices, n_values: int, place: int) -> Optional[str]:
    """The type of the traces the ``place``-th entry of a per-trace list of
    ``n_values`` entries is given to (plotly.js: the i-th of the traces gets
    entry i modulo ``n_values``); None when they are not of one type, or no
    trace."""
    named = named_traces(indices, len(traces))
    targets = [i for k, i in enumerate(named or []) if k % n_values == place]
    if not targets or not all(0 <= i < len(traces) for i in targets):
        return None
    kinds = {traces[i].get("type", "scatter") for i in targets}
    return kinds.pop() if len(kinds) == 1 else None


def named_traces(indices, n_traces: int) -> Optional[List[int]]:
    """The traces a button names, as plotly.js reads them: none named, all;
    one index, or a list of them, a negative one counted from the end; None
    for anything else."""
    if indices is None:
        return list(range(n_traces))
    if _is_index(indices):
        indices = [indices]
    if not isinstance(indices, list) or not all(_is_index(i) for i in indices):
        return None
    return [i + n_traces if i < 0 else i for i in indices]


def _is_index(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _written(entries: List[_Entry]) -> List[object]:
    """Plotly's JSON of each entry's array as its property of a trace of its
    type (None where plotly holds another value). A property a type does not
    have fails the figure of them all: each is then given alone."""
    if not entries:
        return []
    try:
        return _plotly_json(entries)
    except ValueError:
        return [_alone(entry) for entry in entries]


def _alone(entry: _Entry) -> object:
    try:
        return _plotly_json([entry])[0]
    except ValueError:  # a property the type does not have
        return None


def _plotly_json(entries: List[_Entry]) -> List[object]:
    """Plotly is given the arrays in a figure of their own, one trace of the
    entry's type per entry, holding the array only."""
    figure = go.Figure(data=[_holding({"type": kind}, key, array) for _v, _p, kind, key, array in entries],
                       layout={"template": {}})
    return [_value(written, key) if kept(held[key], array) else None
            for (_v, _p, _k, key, array), held, written in zip(entries, figure.data, figure.to_plotly_json()["data"])]


def _holding(trace: dict, key: str, value) -> dict:
    """``trace`` with ``value`` at the dotted property ``key``."""
    *parents, last = key.split(".")
    holder = trace
    for parent in parents:
        holder = holder.setdefault(parent, {})
    holder[last] = value
    return trace


def _value(trace: dict, key: str):
    for part in key.split("."):
        trace = trace[part]
    return trace
