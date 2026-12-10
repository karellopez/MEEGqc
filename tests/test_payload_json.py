"""meg_qc.plotting.payload_json: a report figure's payload written exactly as
plotly's encoder writes it (``json.dumps(..., cls=PlotlyJSONEncoder,
separators=(",", ":"))``), byte for byte, on every kind of value the reports
put in a payload, but written once where plotly parses its text back and
writes it again for nothing (3.1b); the copy a figure goes into its page as
the JSON of plotly's copy with its numbers held as lists given to plotly as
numpy arrays where that changes no value (3.1d: plotly 6 and later write
them in binary form, plotly 5 as the lists they were)."""

from __future__ import annotations

import datetime as dt
import decimal
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from plotly.utils import PlotlyJSONEncoder

from meg_qc.plotting.payload_json import payload_text


def _plotly(value) -> str:
    return json.dumps(value, cls=PlotlyJSONEncoder, separators=(",", ":"))


NAN, INF = float("nan"), float("inf")
ARRAYS = {
    "float64": np.array([0.1, -2.5e-13, 1e300, -0.0, 3.0]),
    "float64 with NaN and infinities": np.array([0.5, np.nan, np.inf, -np.inf]),
    "float32": np.array([0.1, 1.5, -3.25e-7], dtype=np.float32),
    "float32 with NaN": np.array([0.1, np.nan], dtype=np.float32),
    "int64": np.array([1, -2, 3]),
    "int64 beyond int32": np.array([2 ** 40, -(2 ** 40)]),
    "int32": np.array([7, 8], dtype=np.int32),
    "int16": np.array([7, -8], dtype=np.int16),
    "int8": np.array([7, -8], dtype=np.int8),
    "uint8": np.array([0, 255], dtype=np.uint8),
    "uint64": np.array([0, 2 ** 63], dtype=np.uint64),
    "bool": np.array([True, False]),
    "2-D float": np.arange(6, dtype=float).reshape(2, 3),
    "2-D float with NaN": np.array([[1.0, np.nan], [np.inf, 2.0]]),
    "objects: strings": np.array(["MEG0111", "EEG 001", "</b>"], dtype=object),
    "objects: mixed": np.array(["a", None, 1.5, NAN, 3], dtype=object),
    "objects: 2-D": np.array([["a", "b"], ["c", "d"]], dtype=object),
    "unicode": np.array(["µV", "fT/cm"]),
    "datetime64": np.array(["2026-12-01T10:00:00", "2026-12-01T10:00:01"], dtype="datetime64[s]"),
    "empty": np.array([], dtype=float),
}
SCALARS = {
    "numpy float64": np.float64(0.1),
    "numpy float32": np.float32(0.1),
    "numpy int64": np.int64(5),
    "numpy bool": np.bool_(True),
    "numpy string": np.str_("x"),
    "numpy NaN": np.float64("nan"),
    "numpy float32 infinity": np.float32("inf"),
    "NaN": NAN,
    "infinity": INF,
    "minus infinity": -INF,
    "None": None,
    "big int": 2 ** 80,
    "minus zero": -0.0,
    "decimal": decimal.Decimal("1.25"),
    "date": dt.date(2026, 12, 1),
    "datetime": dt.datetime(2026, 12, 1, 10, 0, 1),
    "pandas timestamp": pd.Timestamp("2026-12-01 10:00:01"),
    "pandas NaT": pd.NaT,
    "pandas NA": pd.NA,
    "closing tag": "a</script>b",
    "non-ASCII": "µV é ≤ \U0001f600",
    "lone surrogate": "\ud800",
    "control characters": "tab\there\nnew\x00",
    "the letters NaN": "NaN values and Infinity",
}


def _payload(value) -> dict:
    """``value`` where the reports put values: a figure, its controls."""
    return {"figure": {"data": [{"type": "scatter", "x": value}], "layout": {"title": {"text": "t"}}},
            "config": {"responsive": True, "displaylogo": False},
            "controls": [{"title": "c", "active": 0, "buttons": [
                {"label": "1", "method": "restyle", "args": [{"x": [value, value]}, [0]]}]}],
            "kind": "Other"}


@pytest.mark.parametrize("value", list(ARRAYS.values()) + list(SCALARS.values()),
                         ids=list(ARRAYS) + list(SCALARS))
def test_every_kind_of_value_is_written_as_plotly_writes_it(value):
    assert payload_text(value) == _plotly(value)
    assert payload_text(_payload(value)) == _plotly(_payload(value))
    assert payload_text([value, {"k": (value, [value])}]) == _plotly([value, {"k": (value, [value])}])


def test_figures_as_the_reports_hold_them():
    """A figure's ``to_plotly_json()`` (numeric arrays in base64), with
    update menus holding arrays and NaN, and the letters NaN in its base64."""
    x = np.linspace(0.0, 1.0, 4000)
    # A finite float whose bytes 35 a3 40 are the base64 text "NaNA".
    letters = np.frombuffer(bytes([0x35, 0xA3, 0x40, 0, 0, 0, 0, 0x3F]), dtype="<f8")
    figures = [
        go.Figure(go.Scatter(x=x, y=np.concatenate([letters, np.sin(x * 77.0)]),
                             customdata=np.array([f"ch{i}" for i in range(4000)], dtype=object), mode="lines")),
        go.Figure(go.Heatmap(z=np.array([[1.0, np.nan], [2.0, 3.0]]), customdata=[["a", "b"], ["c", "d"]]),
                  layout={"updatemenus": [{"buttons": [{"label": "Heat: a", "method": "restyle",
                                                        "args": [{"z": [np.array([[np.nan, 1.0]])]}, [0]]}]}]}),
        go.Figure(go.Violin(y=[1.0, 2.0, NAN], name="NaN"), layout={"title": "Infinity </b>"}),
        go.Figure(),
    ]
    text = _plotly(figures[0].to_plotly_json())
    if '"bdata"' in text:  # plotly 6 and later write numeric arrays in base64
        assert "NaN" in text and "null" not in text  # the letters in base64 only
    for fig in figures:
        payload = {"figure": fig.to_plotly_json(), "config": {}, "controls": [], "kind": "Other"}
        assert payload_text(payload) == _plotly(payload)


@pytest.mark.parametrize("value", [
    {1: "NaN"},
    {1: "a", "1": "NaN"},  # plotly's second writing keeps one of the two keys
    {"a": {2.5: "Infinity"}},
    {"a": [{None: "NaN"}]},
    {"a": np.array([{1: "NaN"}], dtype=object)},
    {"a": [go.Scatter(name="NaN")]},  # a plotly object: plotly's encoder writes its JSON
    {1: NAN},
], ids=["int key", "keys that collide", "float key", "None key", "in an array of objects", "plotly object",
        "int key and NaN"])
def test_a_payload_this_cannot_tell_is_written_by_plotly(value):
    assert payload_text(value) == _plotly(value)


def test_plotly_parses_the_text_back_only_for_a_nan_or_an_infinity(monkeypatch):
    """The point of payload_text: plotly's second writing (it parses its text
    back) happens for a NaN or an infinity, not for the letters alone."""
    parsed = []
    loads = json.loads
    monkeypatch.setattr(json, "loads", lambda *a, **k: parsed.append(1) or loads(*a, **k))
    letters = {"figure": {"name": "NaN and Infinity"}, "x": np.array([1.0, 2.0])}
    assert payload_text(letters) == _plotly(letters)
    assert len(parsed) == 1  # by _plotly only
    nan = {"x": np.array([1.0, np.nan])}
    assert payload_text(nan) == _plotly(nan) == '{"x":[1.0,null]}'
    assert len(parsed) == 3  # by payload_text's call of plotly's encoder, and by _plotly


def test_a_value_json_cannot_write_raises_as_with_plotly():
    with pytest.raises(TypeError):
        payload_text({"x": object()})
    with pytest.raises(TypeError):
        _plotly({"x": object()})
    circular = []
    circular.append(circular)
    with pytest.raises(ValueError):
        payload_text(circular)


# ---------------------------------------------------------------------------
# 3.1d: a trace's numbers held as lists, written as plotly writes their arrays
# ---------------------------------------------------------------------------

#: A trace's list and the dtype of the array the page copy gives plotly for
#: it (None: the list stays as it is, because an array would change a value).
LISTS = {
    "floats": ([0.5, -2.5e-13, 1e300, -0.0, 3.0], np.float64),
    "ints": ([1, -2, 300], np.int64),
    "ints beyond 32 bits": ([2 ** 40, -(2 ** 40)], np.int64),
    "a 2-D list of floats": ([[1.5, 2.5], [3.5, 4.5], [5.5, 6.5]], np.float64),
    "a 2-D list of ints": ([[1, 2], [3, 4]], np.int64),
    "numpy float32 numbers": ([np.float32(0.1), np.float32(1.5)], np.float64),
    "numpy ints": ([np.int16(3), np.uint8(200)], np.int64),
    "an int beyond 64 bits": ([2 ** 70, 1], None),
    "a NaN": ([1.0, NAN], None),
    "an infinity": ([1.0, -INF], None),
    "None": ([1, None, 3], None),
    "bools": ([True, False], None),
    "ints and floats": ([1, 2.5], None),
    "a ragged 2-D list": ([[1, 2], [3]], None),
    "a 2-D list with a NaN": ([[1.0, NAN], [2.0, 3.0]], None),
    "a 2-D list of empty lists": ([[], []], None),
    "a list of numbers and lists": ([1, [2]], None),
    "empty": ([], None),
    "strings": (["a", "b"], None),
}


def _plotly_writes_binary() -> bool:
    return '"bdata"' in _plotly(go.Figure(go.Scatter(x=np.array([1.0, 2.0]))).to_plotly_json())


