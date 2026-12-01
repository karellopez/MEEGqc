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
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from plotly.utils import PlotlyJSONEncoder

from meg_qc.plotting.payload_json import payload_text


def _plotly(value) -> str:
    return json.dumps(value, cls=PlotlyJSONEncoder, separators=(",", ":"))


def _load_drawn():
    spec = importlib.util.spec_from_file_location("payload_as_drawn", Path(__file__).resolve().parent /
                                                  "payload_as_drawn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


drawn = _load_drawn()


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


@pytest.mark.parametrize("template", [None, "plotly_white", "plotly_dark", "none", {},
                                      {"layout": {"font": {"size": 20}}, "data": {"bar": [{"opacity": 0.5}]}}],
                         ids=["default", "plotly_white", "plotly_dark", "none", "empty", "own"])
def test_a_page_copy_has_the_json_of_a_copy(template):
    """The copy a figure goes into its page as: the JSON of go.Figure(fig)
    (its template too, in its place), its menus taken out and kept, its
    numbers held as lists given to plotly as arrays (read back, the same)."""
    from meg_qc.plotting import payload_json as pj

    fig = go.Figure(go.Scatter(x=[0, 1], y=[1, 2]), layout={"title": "t", "xaxis": {"title": "x"}})
    if template is not None:
        fig.update_layout(template=template)
    fig.update_layout(updatemenus=[{"name": "m", "buttons": [{"label": "a", "args": [{"visible": [True]}]}]}])
    whole = go.Figure(fig)
    page = pj.page_copy(fig, with_menus=True)
    assert drawn.drawn_text(_plotly(pj.page_json(page))) == drawn.drawn_text(_plotly(whole.to_plotly_json()))
    assert page.menus == []
    whole.layout.updatemenus = None
    page = pj.page_copy(fig)
    assert drawn.drawn_text(_plotly(pj.page_json(page))) == drawn.drawn_text(_plotly(whole.to_plotly_json()))
    assert [(m, o.name) for m, o in page.menus] == [(fig.layout.updatemenus[0].to_plotly_json(), "m")]
    known = len(pj._TEMPLATES)
    pj.page_copy(fig)
    assert len(pj._TEMPLATES) == known  # each template checked once


def test_a_figure_with_an_empty_template_is_copied_as_plotly_copies_it(monkeypatch):
    """A figure made while plotly's default template is an empty one holds an
    empty template, which plotly's copy writes its own way."""
    import plotly.io as pio

    from meg_qc.plotting import payload_json as pj

    monkeypatch.setattr(pio.templates, "default", go.layout.Template())
    fig = go.Figure(go.Scatter(x=[0, 1], y=[1, 2]))
    assert fig.layout.to_plotly_json()["template"] == {}
    page = pj.page_copy(fig)
    assert page.template is None
    assert drawn.drawn_text(_plotly(pj.page_json(page))) == drawn.drawn_text(_plotly(go.Figure(fig).to_plotly_json()))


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


@pytest.mark.parametrize("name", list(LISTS))
def test_a_trace_s_list_is_written_as_its_array_only_where_no_value_changes(name):
    """A list of finite floats or of ints that fit 64 bits (or a 2-D list of
    them) is written as plotly writes its numpy array (binary form since
    plotly 6; an int64 array beyond 32 bits and plotly 5 as numbers); every
    other list as the list (a list holding None or a NaN is written null,
    never turned into a NaN). Read back, the payload is the one written from
    the figure given, value by value, and the figure given and its copy are
    left as they were."""
    from meg_qc.plotting import payload_json as pj

    values, dtype = LISTS[name]
    fig = go.Figure(go.Scatter(x=[0, 1], customdata=values))
    given = _plotly(fig.to_plotly_json())
    page = pj.page_copy(fig)
    copied = _plotly(page.figure.to_plotly_json())
    written = pj.page_json(page)["data"][0]["customdata"]
    assert isinstance(written, list) == (dtype is None)
    if dtype is not None and not isinstance(written, dict):  # plotly 5, or int64 beyond 32 bits
        assert isinstance(written, np.ndarray) and written.dtype == dtype and written.shape == np.shape(values)
    text = _plotly(pj.page_json(page))
    assert drawn.drawn_text(text) == drawn.drawn_text(_plotly(go.Figure(fig).to_plotly_json()))
    binary = '"customdata":{"dtype"' in text
    assert binary == (dtype is not None and _plotly_writes_binary() and name != "ints beyond 32 bits")
    assert _plotly(fig.to_plotly_json()) == given and _plotly(page.figure.to_plotly_json()) == copied


def test_a_trace_s_lists_are_written_as_arrays_in_its_nested_properties():
    """Every numeric list of a trace, its nested properties' too (a marker's
    colors and sizes, a heatmap's z), is written as its array; its text
    (which plotly holds as strings) is not."""
    from meg_qc.plotting import payload_json as pj

    fig = go.Figure([go.Scatter(x=[0.0, 1.5], y=[1, 2], text=[1.5, 2.5], mode="markers",
                                marker={"color": [0.1, 0.2], "size": [4, 6], "line": {"width": [1.0, 2.0]}}),
                     go.Heatmap(z=[[1.0, 2.0], [3.0, 4.0]], x=[10, 20], y=["a", "b"])])
    scatter, heatmap = pj.page_json(pj.page_copy(fig))["data"]
    for written in (scatter["x"], scatter["y"], scatter["marker"]["color"], scatter["marker"]["size"],
                    scatter["marker"]["line"]["width"], heatmap["z"], heatmap["x"]):
        assert not isinstance(written, list)
    assert scatter["text"] == ["1.5", "2.5"] and heatmap["y"] == ["a", "b"]
    assert list(scatter) == list(go.Figure(fig).to_plotly_json()["data"][0])  # every key in its place
    text = _plotly(pj.page_json(pj.page_copy(fig)))
    assert drawn.drawn_text(text) == drawn.drawn_text(_plotly(go.Figure(fig).to_plotly_json()))


@pytest.mark.parametrize("trace", [go.Bar(x=[0, 1], y=[1, 2], base=[1, 2]),
                                   go.Scatter(x=[0, 1], meta=[1, 2])], ids=["a bar's base", "meta"])
def test_a_property_plotly_holds_otherwise_given_an_array_keeps_its_list(trace):
    """A property for which plotly, given a numeric array, holds something
    else (here an array of objects) is written as its list, as before."""
    from meg_qc.plotting import payload_json as pj

    fig = go.Figure(trace)
    key = "base" if "base" in fig.data[0].to_plotly_json() else "meta"
    written = pj.page_json(pj.page_copy(fig))["data"][0]
    assert written[key] == [1, 2]
    assert not isinstance(written["x"], list)  # the other lists written as arrays
    text = _plotly(pj.page_json(pj.page_copy(fig)))
    assert drawn.drawn_text(text) == drawn.drawn_text(_plotly(go.Figure(fig).to_plotly_json()))
