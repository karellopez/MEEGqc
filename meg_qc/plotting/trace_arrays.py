"""A report figure's numbers held as lists, written as plotly writes a numpy array.

A figure's builder often holds its numbers in Python lists. Plotly 6 and
later write a numpy array in binary form (a base64 typed array, which
plotly.js reads since 2.28) and a list as JSON text; plotly 5 writes both as
lists. So the JSON a figure goes into its report page as
(:func:`meg_qc.plotting.payload_json.page_json`) holds each list of a trace
that holds numbers of one kind as plotly writes that list's numpy array
(:func:`binary_arrays`): the page is smaller and every value is the same.
Only what changes no value is given as an array: a list of finite floats, or
of ints that fit 64 bits, or a list of such lists of one length; never a list
holding None, a NaN or an infinity (plotly writes them as null), a bool or a
string. Where plotly holds other values than the array it is given (an array
of objects: a bar's ``base``, a trace's ``meta``), the list stays. The arrays
are written by plotly itself, in a figure of their own (the figure's other
values are never copied again): public plotly API only, a figure's
``to_plotly_json()`` and a property read by its path.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import plotly.graph_objects as go

#: The kinds of number a list may hold to be given to plotly as an array: a
#: float or an int, Python's or numpy's (never a bool).
_FLOATS = frozenset((float, np.float16, np.float32, np.float64))
_INTS = frozenset((int, np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64))

#: A list of a trace given as an array: its dotted path in the trace, the array.
Given = Tuple[str, np.ndarray]


def binary_arrays(figure: dict) -> None:
    """Write the lists of numbers of ``figure``'s traces (its
    ``to_plotly_json()``, changed in place) as plotly writes their arrays
    (:func:`as_array`): plotly is given the arrays in a figure of their own,
    one trace of the same type per trace, and its JSON of each array takes
    the list's place, but where plotly holds other values than the array."""
    traces = figure.get("data") or []
    found = [(trace, given) for trace in traces for given in [given_arrays(trace)] if given]
    if not found:
        return
    arrays = go.Figure(data=[_trace_of(trace, given) for trace, given in found], layout={"template": {}})
    for (trace, given), held, written in zip(found, arrays.data, arrays.to_plotly_json()["data"]):
        for path, array in given:
            if kept(held[path], array):
                _put(trace, path, _value(written, path))


def as_array(values: list) -> Optional[np.ndarray]:
    """A list of a trace as the numpy array plotly is given for it, when that
    changes no value: a list of finite floats (as float64), or of ints that
    fit 64 bits (int64), or a list of such lists of one length (2-D: a
    heatmap's z, a customdata of several values per point); None for any
    other list (empty; holding None, or a NaN or an infinity, which plotly
    writes as null; a bool, a string, both kinds of number; ragged or deeper
    nesting), which stays as it is."""
    kinds = _kinds(values)
    if kinds and kinds <= _FLOATS:
        array = np.array(values, dtype=np.float64)
        return array if np.isfinite(array).all() else None
    if kinds and kinds <= _INTS:
        try:
            return np.array(values, dtype=np.int64)
        except OverflowError:  # an int beyond 64 bits
            return None
    return None


def _kinds(values: list) -> set:
    """The types of a list's elements (of a 2-D list's, every row a list of
    one length); empty for an empty list and a ragged one."""
    if not values or not isinstance(values[0], list):
        return {type(x) for x in values}
    width = len(values[0])
    if not width or not all(isinstance(row, list) and len(row) == width for row in values):
        return set()
    return {type(x) for row in values for x in row}


def given_arrays(trace: dict, path: Tuple[str, ...] = ()) -> List[Given]:
    """Every list of a trace's JSON (``trace`` and the properties nested in
    it) that :func:`as_array` makes an array."""
    given = []
    for key, value in trace.items():
        if isinstance(value, dict):
            given += given_arrays(value, path + (key,))
        elif isinstance(value, list):
            array = as_array(value)
            if array is not None:
                given.append((".".join(path + (key,)), array))
    return given


def _trace_of(trace: dict, given: List[Given]) -> dict:
    """A trace of ``trace``'s type holding the arrays only."""
    out = {"type": trace.get("type", "scatter")}
    for path, array in given:
        _put(out, path, array)
    return out


def _put(trace: dict, path: str, value) -> None:
    """Set the property at the dotted ``path`` of a trace's JSON."""
    *parents, key = path.split(".")
    for parent in parents:
        trace = trace.setdefault(parent, {})
    trace[key] = value


def _value(trace: dict, path: str):
    for key in path.split("."):
        trace = trace[key]
    return trace


def kept(held, array: np.ndarray) -> bool:
    """True when plotly holds the array it was given (the numbers, in their
    shape): a property that takes numbers in an array."""
    return (isinstance(held, np.ndarray) and held.dtype.kind in "iuf" and held.shape == array.shape
            and np.array_equal(held, array))
