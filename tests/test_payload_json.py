"""meg_qc.plotting.payload_json: a report figure's payload written exactly as
plotly's encoder writes it (``json.dumps(..., cls=PlotlyJSONEncoder,
separators=(",", ":"))``), byte for byte, on every kind of value the reports
put in a payload, but written once where plotly parses its text back and
writes it again for nothing (3.1b)."""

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


@pytest.mark.parametrize("template", [None, "plotly_white", "plotly_dark", "none", {},
                                      {"layout": {"font": {"size": 20}}, "data": {"bar": [{"opacity": 0.5}]}}],
                         ids=["default", "plotly_white", "plotly_dark", "none", "empty", "own"])
def test_a_page_copy_has_the_json_of_a_copy(template):
    """The copy a figure goes into its page as: the JSON of go.Figure(fig)
    (its template too, in its place), its menus taken out and kept."""
    from meg_qc.plotting import payload_json as pj

    fig = go.Figure(go.Scatter(x=[0, 1], y=[1, 2]), layout={"title": "t", "xaxis": {"title": "x"}})
    if template is not None:
        fig.update_layout(template=template)
    fig.update_layout(updatemenus=[{"name": "m", "buttons": [{"label": "a", "args": [{"visible": [True]}]}]}])
    whole = go.Figure(fig)
    page = pj.page_copy(fig, with_menus=True)
    assert _plotly(pj.page_json(page)) == _plotly(whole.to_plotly_json()) and page.menus == []
    whole.layout.updatemenus = None
    page = pj.page_copy(fig)
    assert _plotly(pj.page_json(page)) == _plotly(whole.to_plotly_json())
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
    assert _plotly(pj.page_json(page)) == _plotly(go.Figure(fig).to_plotly_json())
