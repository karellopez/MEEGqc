"""M3.1e item 4: the arrays a figure's controls give its traces (restyle and
update buttons' data updates, one entry per trace) written as plotly writes
that property's array for a trace of that type (a base64 typed array since
plotly 6) where that is shorter than their text (meg_qc.plotting.
control_arrays). Every value is the same: read back, each array is the list
it was; everything else of a control is left as it was."""
from __future__ import annotations

import base64
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import plotly
import plotly.graph_objects as go
import pytest

from meg_qc.plotting import lazy_figures as lf
from meg_qc.plotting.control_arrays import array_of, binary_controls
from meg_qc.plotting.payload_json import payload_text

#: Plotly 6 and later write a numpy array in binary form; plotly 5 as a list.
BINARY = int(plotly.__version__.split(".")[0]) >= 6
needs_binary = pytest.mark.skipif(not BINARY, reason="plotly 5 writes every array as a list")
HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


drawn = _load("payload_as_drawn", HERE / "payload_as_drawn.py")

TRACES = [{"type": "scatter"}, {"type": "heatmap"}, {"type": "scattergl"}, {"type": "box"}]
FLOATS = [0.1 * k + 1e-9 for k in range(40)]


def _decoded(value):
    if isinstance(value, dict) and "bdata" in value:
        array = np.frombuffer(base64.b64decode(value["bdata"]), dtype=np.dtype(value["dtype"]))
        if value.get("shape"):
            array = array.reshape([int(n) for n in str(value["shape"]).split(",")])
        return array.tolist()
    return value


def _controls(*buttons):
    return [{"title": "t", "active": 0, "buttons": list(buttons)}]


@needs_binary
def test_a_restyle_s_arrays_are_written_as_plotly_writes_the_trace_s_array():
    z = [[float(i * 7 + j) / 3 for j in range(6)] for i in range(5)]
    ints = list(range(3, 300))
    controls = _controls({"label": "a", "method": "restyle",
                          "args": [{"x": [FLOATS, None, FLOATS], "z": [None, z], "marker.size": [ints, None, ints]},
                                   [0, 1, 2]]})
    before = copy.deepcopy(controls)
    binary_controls(controls, TRACES)
    update = controls[0]["buttons"][0]["args"][0]
    expected_x = go.Figure(go.Scatter(x=np.array(FLOATS))).to_plotly_json()["data"][0]["x"]
    assert update["x"][0] == expected_x and update["x"][1] is None
    assert update["x"][2] == go.Figure(go.Scattergl(x=np.array(FLOATS))).to_plotly_json()["data"][0]["x"]
    assert update["z"][1] == go.Figure(go.Heatmap(z=np.array(z))).to_plotly_json()["data"][0]["z"]
    assert update["z"][1]["shape"] == "5, 6"
    assert update["marker.size"][0] == go.Figure(go.Scatter(marker={"size": np.array(ints)})).to_plotly_json()[
        "data"][0]["marker"]["size"]
    # Read back, every value is the list it was (ints as ints).
    assert [_decoded(v) for v in update["x"]] == before[0]["buttons"][0]["args"][0]["x"]
    assert _decoded(update["z"][1]) == z and _decoded(update["marker.size"][0]) == ints
    assert update["marker.size"][2]["dtype"] == update["marker.size"][0]["dtype"]
    assert controls[0]["buttons"][0]["args"][1] == [0, 1, 2], "the traces it is for stay a list"


@needs_binary
def test_an_update_button_s_data_update_and_its_traces():
    controls = _controls({"label": "v", "method": "update",
                          "args": [{"x": [FLOATS], "visible": [True]}, {"xaxis.range": FLOATS[:2]}, [2]]})
    binary_controls(controls, TRACES)
    args = controls[0]["buttons"][0]["args"]
    assert args[0]["x"][0]["dtype"] == "f8" and args[0]["visible"] == [True]
    assert args[1] == {"xaxis.range": FLOATS[:2]} and args[2] == [2]


def test_what_is_left_as_it_was():
    controls = _controls(
        # Per-trace scalars, not arrays.
        {"label": "1", "method": "restyle", "args": [{"marker.size": [6.0, 7.5, None], "line.width": 2}, [0, 1, 2]]},
        # A relayout's values are the layout's.
        {"label": "2", "method": "relayout", "args": [{"xaxis.range": FLOATS}]},
        # Arrays a value of which would change: None, NaN, an infinity, bools, strings, both kinds, ragged.
        {"label": "3", "method": "restyle",
         "args": [{"x": [FLOATS[:-1] + [None], FLOATS[:-1] + [float("nan")], [True] * 40, ["a"] * 40,
                         FLOATS[:20] + list(range(20)), [[1.5, 2.5], [3.5]], FLOATS[:-1] + [float("inf")]]}]},
        # The traces of an entry are of two types (plotly.js gives entry 0 to traces 0 and 2).
        {"label": "4", "method": "restyle", "args": [{"x": [FLOATS]}, [0, 1]]},
        # Two or three numbers: their text is shorter.
        {"label": "5", "method": "restyle", "args": [{"x": [[0.04491682287234337, 0.0419833162634235]]}, [3]]},
        # A property the type does not have, an index beyond the traces.
        {"label": "6", "method": "restyle", "args": [{"notaproperty": [FLOATS]}, [0]]},
        {"label": "7", "method": "restyle", "args": [{"x": [FLOATS]}, [9]]},
        {"label": "8", "method": "animate", "args": [{"x": [FLOATS]}]},
    )
    before = copy.deepcopy(controls)
    binary_controls(controls, TRACES)
    assert json.dumps(controls, default=str) == json.dumps(before, default=str)


@needs_binary
def test_which_traces_an_entry_is_for():
    """plotly.js gives the i-th of the traces named entry i modulo the
    entries; no traces named: all of them; one index; a negative index
    counts from the end."""
    cases = [({"x": [FLOATS, FLOATS]}, None, [0, 1]),  # entry 0 to traces 0 and 2: two types: kept
             ({"x": [FLOATS]}, 2, [0]),
             ({"x": [FLOATS]}, [-1], [0]),
             ({"x": [FLOATS, FLOATS]}, [0, 2], [0, 1])]
    traces = [{"type": "scatter"}, {"type": "box"}, {"type": "scatter"}, {"type": "box"}]
    converted = []
    for update, indices, _ in cases:
        args = [copy.deepcopy(update)] + ([] if indices is None else [indices])
        controls = _controls({"label": "a", "method": "restyle", "args": args})
        binary_controls(controls, traces)
        converted.append([isinstance(v, dict) for v in controls[0]["buttons"][0]["args"][0]["x"]])
    assert converted == [[True, True], [True], [True], [True, True]]
    mixed = _controls({"label": "a", "method": "restyle", "args": [{"x": [FLOATS]}]})
    binary_controls(mixed, traces)
    assert mixed[0]["buttons"][0]["args"][0]["x"] == [FLOATS], "entry 0 for scatter and box traces: kept"


@needs_binary
def test_numpy_arrays_in_a_control_are_given_as_they_are():
    z = np.arange(30.0).reshape(5, 6) / 7
    assert array_of(z) is z and array_of(np.arange(40)) is not None
    for kept in (np.array([1.0, np.nan] * 20), np.array([True] * 40), np.array(["a"] * 40, dtype=object),
                 np.zeros((2, 2, 2)), np.array([], dtype=float)):
        assert array_of(kept) is None
    controls = _controls({"label": "z", "method": "restyle", "args": [{"z": [None, z]}, [0, 1]]})
    binary_controls(controls, TRACES)
    written = controls[0]["buttons"][0]["args"][0]["z"][1]
    assert written["dtype"] == "f8" and _decoded(written) == z.tolist()
    # A float16 array plotly writes as a list stays the array it was.
    half = np.arange(40, dtype=np.float16)
    controls = _controls({"label": "h", "method": "restyle", "args": [{"x": [half]}, [0]]})
    binary_controls(controls, TRACES)
    assert controls[0]["buttons"][0]["args"][0]["x"][0] is half


def _figure_with_controls():
    rng = np.random.default_rng(3)
    fig = go.Figure([go.Box(y=rng.normal(size=50)), go.Scattergl(x=np.zeros(50), y=rng.normal(size=50),
                                                                 mode="markers")])
    variants = [rng.normal(size=50).tolist() for _ in range(3)]
    fig.update_layout(updatemenus=[{"name": "Side displacement level", "buttons": [
        {"label": str(k), "method": "restyle", "args": [{"x": [v]}, [1]]} for k, v in enumerate(variants)]}])
    return fig, variants


@pytest.mark.parametrize("register", [lambda f: lf.figure_to_div(f), lambda f: lf.register_with_controls(
    lf.page_copy(f), height_px="420px")], ids=["figure_to_div", "register_with_controls"])
def test_a_figure_s_controls_in_its_payload_read_back_as_before(register):
    fig, variants = _figure_with_controls()
    before = payload_text(fig.to_plotly_json())
    lf.start_page()
    register(fig)
    payload = drawn.as_drawn(lf.LAZY_PLOT_PAYLOADS["lazy-payload-1"], lf.LAZY_PLOT_TEMPLATES)
    side = next(c for c in payload["controls"] if c["title"] == "Side displacement level")
    assert [b["args"][0]["x"][0] for b in side["buttons"]] == variants
    held = json.loads(lf.LAZY_PLOT_PAYLOADS["lazy-payload-1"])
    side = next(c for c in held["controls"] if c["title"] == "Side displacement level")
    assert all(isinstance(b["args"][0]["x"][0], dict) == BINARY for b in side["buttons"])
    assert payload_text(fig.to_plotly_json()) == before, "the figure given is left as it was"
