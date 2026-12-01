"""M3.1g: the two report options that lose something (meg_qc.plotting.lossy_arrays):
long traces drawn as their envelope (``trace_envelope``) and heatmaps stored in
32-bit floats (``heatmap_float32``), and the sentence a page built with them says."""
from __future__ import annotations

import base64
import json

import numpy as np
import plotly.graph_objects as go
import pytest
from plotly.subplots import make_subplots

from meg_qc.plotting import lazy_figures as lf
from meg_qc.plotting import lossy_arrays
from meg_qc.plotting.lossy_arrays import envelope_indices, numbers
from meg_qc.plotting.page_sections import note_html
from meg_qc.plotting.report_options import ENVELOPE_BINS, ReportOptions

ENVELOPE = ReportOptions(trace_envelope=True)
FLOAT32 = ReportOptions(heatmap_float32=True)
#: The threshold: a line of more than 2 x ENVELOPE_BINS samples is drawn as its envelope.
THRESHOLD = 2 * ENVELOPE_BINS
#: A long line: its envelope holds fewer points.
LONG = 5 * ENVELOPE_BINS + 3


def _payloads(figures, options, *, controls=True):
    """The payloads of a page started with ``options`` holding ``figures``."""
    lf.start_page(options=options)
    try:
        for figure in figures:
            lf.figure_to_div(figure, include_plot_controls=controls, include_axis_size_control=False)
        return [json.loads(text) for text in lf.LAZY_PLOT_PAYLOADS.values()]
    finally:
        counts = lossy_arrays.changed()
        lf.start_page()
        _payloads.counts = counts


def _time_line(y, *, mode="lines", x=None, title="Time, s", **trace):
    x = np.arange(len(y)) / 1000.0 if x is None else x
    figure = go.Figure(go.Scatter(x=x, y=y, mode=mode, **trace))
    figure.update_layout(xaxis_title=title)
    return figure


def _signal(n, seed=0):
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.standard_normal(n)) + 5 * np.sin(np.arange(n) / 50.0)


# --------------------------------------------------------------------------- #
# The envelope
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("n", [THRESHOLD + 1, LONG, 123_457])
def test_each_span_keeps_its_lowest_and_highest_sample_and_the_line_its_first_and_last(n):
    y = _signal(n)
    keep = envelope_indices(y)
    assert keep[0] == 0 and keep[-1] == n - 1 and np.all(np.diff(keep) > 0), "in time order, each once"
    edges = (np.arange(ENVELOPE_BINS + 1) * n) // ENVELOPE_BINS
    assert np.all(np.diff(edges) >= 2), "equal spans, each at least two samples"
    for start, stop in zip(edges[:-1], edges[1:]):
        inside = keep[(keep >= start) & (keep < stop)]
        assert y[inside].min() == y[start:stop].min() and y[inside].max() == y[start:stop].max()
        # the first sample of the lowest and of the highest value
        assert {start + int(np.argmin(y[start:stop])), start + int(np.argmax(y[start:stop]))} <= set(inside)
    assert len(keep) <= 2 * ENVELOPE_BINS + 2


def test_a_nan_in_a_span_keeps_its_first_nan_so_the_gap_stays():
    y = _signal(20_000)
    y[1000:1003] = np.nan        # a gap inside a span
    y[5000:9000] = np.nan        # a gap over many spans
    keep = envelope_indices(y)
    edges = (np.arange(ENVELOPE_BINS + 1) * y.size) // ENVELOPE_BINS
    for start, stop in zip(edges[:-1], edges[1:]):
        span = y[start:stop]
        inside = keep[(keep >= start) & (keep < stop)]
        if np.isnan(span).any():
            assert start + int(np.flatnonzero(np.isnan(span))[0]) in inside
        if np.isnan(span).all():
            assert len(inside) == 1
        else:
            drawn = y[inside][~np.isnan(y[inside])]
            assert drawn.min() == np.nanmin(span) and drawn.max() == np.nanmax(span)


def test_a_long_line_over_time_is_drawn_through_real_samples_at_their_real_times():
    y = _signal(50_000)
    x = np.arange(y.size) / 1200.0
    (payload,) = _payloads([_time_line(y, x=x)], ENVELOPE)
    trace = payload["figure"]["data"][0]
    drawn_x, drawn_y = numbers(trace["x"]), numbers(trace["y"])
    keep = envelope_indices(y)
    assert np.array_equal(drawn_x, x[keep]) and np.array_equal(drawn_y, y[keep])
    assert trace["x"]["dtype"] == "f8" and trace["y"]["dtype"] == "f8", "plotly's binary form, as the full page"
    # Every point a sample of the full trace at its time: the time's index gives the value.
    index = np.searchsorted(x, drawn_x)
    assert np.array_equal(x[index], drawn_x) and np.array_equal(y[index], drawn_y)
    assert _payloads.counts == {"trace_envelope": 1, "heatmap_float32": 0}


def test_a_line_just_above_the_threshold_is_drawn_through_its_envelope_too():
    y = _signal(THRESHOLD + 1)
    (payload,) = _payloads([_time_line(y)], ENVELOPE)
    assert np.array_equal(numbers(payload["figure"]["data"][0]["y"]), y[envelope_indices(y)])
    assert _payloads.counts["trace_envelope"] == 1


def _unchanged(figure, options=ENVELOPE):
    (full,) = _payloads([figure], ReportOptions())
    (page,) = _payloads([figure], options)
    return page["figure"] == full["figure"] and page["controls"] == full["controls"]


@pytest.mark.parametrize("make", [
    lambda: _time_line(_signal(THRESHOLD)),                                   # at the threshold
    lambda: _time_line(_signal(100)),                                         # far below it
    lambda: _time_line(_signal(LONG), mode="markers"),                        # a marker trace
    lambda: _time_line(_signal(LONG), mode="lines+markers"),                  # an event trace
    lambda: _time_line(_signal(LONG), title="Frequency, Hz"),                 # a line, not over time
    lambda: _time_line(_signal(LONG), title=""),                              # no title: not known as time
    lambda: _time_line(_signal(LONG), x=np.arange(LONG)[::-1] / 1000.0),      # times not in order
    lambda: _time_line(_signal(LONG), x=np.r_[np.nan, np.arange(LONG - 1)]),  # a time that is NaN
    lambda: _time_line(_signal(LONG), hovertext=[str(i) for i in range(LONG)]),  # another per-point array
    lambda: go.Figure(go.Bar(x=np.arange(LONG), y=_signal(LONG))),
], ids=["at 2 x bins", "short", "markers", "lines and markers", "frequency", "untitled", "unordered",
        "NaN time", "per-point text", "bar"])
def test_every_other_trace_is_untouched(make):
    assert _unchanged(make())
    # Not drawn as an envelope, not counted (a line of 2 x ENVELOPE_BINS samples would be drawn through them all).
    assert _payloads.counts == {"trace_envelope": 0, "heatmap_float32": 0}


def test_a_line_whose_values_a_control_sets_is_untouched():
    figure = _time_line(_signal(LONG))
    figure.update_layout(updatemenus=[{"buttons": [
        {"label": "a", "method": "restyle", "args": [{"y": [list(_signal(LONG, 1))]}, [0]]},
        {"label": "b", "method": "restyle", "args": [{"y": [list(_signal(LONG, 2))]}, [0]]}]}])
    assert _unchanged(figure)
    # A control that sets something else (its width) leaves it to the envelope.
    other = _time_line(_signal(LONG))
    other.update_layout(updatemenus=[{"buttons": [{"label": "1", "method": "restyle", "args": [{"line.width": 1}]},
                                                  {"label": "2", "method": "restyle", "args": [{"line.width": 2}]}]}])
    assert not _unchanged(other)


def test_beside_a_marker_trace_only_the_line_changes_and_the_events_stay_exact():
    y = _signal(30_000)
    x = np.arange(y.size) / 1000.0
    peaks = np.arange(100, y.size, 997)
    figure = _time_line(y, x=x)
    figure.add_trace(go.Scatter(x=x[peaks], y=y[peaks], mode="markers", name="peak"))
    (full,) = _payloads([figure], ReportOptions())
    (page,) = _payloads([figure], ENVELOPE)
    assert page["figure"]["data"][1] == full["figure"]["data"][1]
    assert np.array_equal(numbers(page["figure"]["data"][1]["x"]), x[peaks])
    assert len(numbers(page["figure"]["data"][0]["y"])) < len(y) // 4


def test_a_line_with_nan_keeps_its_gaps():
    y = _signal(30_000)
    y[:500] = np.nan
    y[12_000:12_010] = np.nan
    (page,) = _payloads([_time_line(y, title="time, (s)")], ENVELOPE)
    drawn = numbers(page["figure"]["data"][0]["y"])
    assert np.isnan(drawn[0]) and np.isnan(drawn).sum() >= 2
    assert np.nanmax(drawn) == np.nanmax(y) and np.nanmin(drawn) == np.nanmin(y)


def test_a_subplot_whose_x_axis_matches_one_titled_time_is_over_time():
    y = _signal(LONG)
    figure = make_subplots(rows=2, cols=1, shared_xaxes=True)
    figure.add_trace(go.Scatter(x=np.arange(LONG) / 10.0, y=y, mode="lines"), row=1, col=1)
    figure.add_trace(go.Scatter(x=np.arange(LONG) / 10.0, y=y, mode="lines"), row=2, col=1)
    figure.update_xaxes(title_text="Time, s", row=2, col=1)
    (page,) = _payloads([figure], ENVELOPE)
    assert all(len(numbers(trace["y"])) < LONG for trace in page["figure"]["data"])


def test_plotly_5_writes_the_envelope_as_lists(monkeypatch):
    """Plotly 5 writes no binary form: its figure gives the arrays back, written as their numbers."""
    monkeypatch.setattr(lossy_arrays, "_plotly_json", lambda kind, arrays: dict(arrays))
    y = _signal(LONG)
    trace = {"type": "scatter", "mode": "lines", "x": list(np.arange(LONG) / 10.0), "y": list(y)}
    figure = {"data": [trace], "layout": {"xaxis": {"title": {"text": "Time (s)"}}}}
    lossy_arrays.start(ENVELOPE)
    try:
        lossy_arrays.reduce(figure, [])
    finally:
        lossy_arrays.start()
    assert np.array_equal(np.asarray(trace["y"]), y[envelope_indices(y)])


# --------------------------------------------------------------------------- #
# Heatmaps in 32-bit floats
# --------------------------------------------------------------------------- #
def _heatmap(z, **trace):
    figure = go.Figure(go.Heatmap(z=z, **trace))
    figure.update_layout(updatemenus=[{"buttons": [
        {"label": "mean", "method": "restyle", "args": [{"z": [z * 2], "x": [np.arange(z.shape[1]) * 1.5]}, [0]]},
        {"label": "max", "method": "restyle", "args": [{"z": [z * 3]}, [0]]}]}])
    return figure


def _rel(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    finite = np.isfinite(b) & (b != 0)
    return float(np.max(np.abs(a[finite] - b[finite]) / np.abs(b[finite]))) if finite.any() else 0.0


def test_a_heatmap_and_its_controls_store_their_values_as_float32_within_rounding():
    rng = np.random.default_rng(3)
    z = rng.lognormal(-28, 2, size=(40, 30))  # values of the size MEG gives (tesla)
    z[3, 4] = np.nan
    custom = np.dstack([z * 1e3])
    figure = _heatmap(z, customdata=custom, x=np.arange(30), y=[f"MEG{i:04d}" for i in range(40)])
    (full,) = _payloads([figure], ReportOptions())
    (page,) = _payloads([figure], FLOAT32)
    trace, full_trace = page["figure"]["data"][0], full["figure"]["data"][0]
    assert trace["z"]["dtype"] == "f4" and trace["z"]["shape"] == "40, 30"
    assert trace["customdata"]["dtype"] == "f4", "a numeric array as large as z"
    stored = numbers(trace["z"])
    assert stored.dtype == np.float32 and np.isnan(stored[3, 4]) and np.isnan(stored).sum() == 1
    assert _rel(stored, numbers(full_trace["z"])) <= 2.0 ** -24
    assert _rel(numbers(trace["customdata"]), custom) <= 2.0 ** -24
    assert trace["x"] == full_trace["x"] and trace["y"] == full_trace["y"], "the axes are left"
    buttons = page["controls"][0]["buttons"]
    full_buttons = full["controls"][0]["buttons"]
    for button, full_button, factor in zip(buttons, full_buttons, (2, 3)):
        z_entry = button["args"][0]["z"][0]
        assert z_entry["dtype"] == "f4" and _rel(numbers(z_entry), z * factor) <= 2.0 ** -24
    assert buttons[0]["args"][0]["x"] == full_buttons[0]["args"][0]["x"], "a control's axis is left"
    assert _payloads.counts == {"trace_envelope": 0, "heatmap_float32": 1}
    assert len(json.dumps(page)) < len(json.dumps(full))


@pytest.mark.parametrize("value", [1e39, -1e40, 1e-40], ids=["above the largest", "below minus it", "subnormal"])
def test_a_heatmap_with_a_value_beyond_float32_keeps_its_64_bit_values(value):
    z = np.ones((5, 5))
    z[2, 2] = value
    assert _unchanged(_heatmap(z), FLOAT32)
    assert _payloads.counts["heatmap_float32"] == 0


def test_zero_and_infinities_fit_and_other_traces_are_left():
    z = np.ones((5, 5))
    z[0, 0], z[1, 1], z[2, 2] = 0.0, np.inf, -np.inf
    (page,) = _payloads([_heatmap(z)], FLOAT32)
    stored = numbers(page["figure"]["data"][0]["z"])
    assert stored.dtype == np.float32 and stored[0, 0] == 0 and np.isposinf(stored[1, 1]) and np.isneginf(stored[2, 2])
    assert _unchanged(go.Figure(go.Scatter(x=np.arange(50), y=np.arange(50) * 0.5)), FLOAT32)
    assert _unchanged(go.Figure(go.Contour(z=np.ones((5, 5)) * 0.3)), FLOAT32)


def test_only_numbers_are_read_as_numbers():
    assert numbers([1, 2.5, None]).tolist()[:2] == [1.0, 2.5] and np.isnan(numbers([1, 2.5, None])[2])
    assert numbers([[1, None], [3, 4]]).shape == (2, 2)
    for value in (["1.5", "2"], [True, False], [[1, 2], [3]], [], [1, "a"], [{"a": 1}]):
        assert numbers(value) is None, value
    assert numbers(np.array(["a"])) is None and numbers(np.arange(3)).tolist() == [0, 1, 2]


def test_a_heatmap_s_text_of_numbers_stays_text():
    z = np.arange(12.0).reshape(3, 4) / 7
    figure = go.Figure(go.Heatmap(z=z, text=[[f"{v:.2f}" for v in row] for row in z], texttemplate="%{text}"))
    (full,) = _payloads([figure], ReportOptions())
    (page,) = _payloads([figure], FLOAT32)
    assert page["figure"]["data"][0]["text"] == full["figure"]["data"][0]["text"]
    assert page["figure"]["data"][0]["z"]["dtype"] == "f4"


def test_plotly_5_leaves_a_heatmap_as_it_is(monkeypatch):
    """Plotly 5 has no binary form to store 32-bit floats in: a page holds the values as their text
    (lists), which stay; and plotly 5's figure gives an array back, not a binary form: left."""
    monkeypatch.setattr(lossy_arrays, "_plotly_json", lambda kind, arrays: dict(arrays))
    z = np.arange(12.0).reshape(3, 4) / 7
    binary = {"dtype": "f8", "bdata": base64.b64encode(z.tobytes()).decode(), "shape": "3, 4"}
    figure = {"data": [{"type": "heatmap", "z": dict(binary)}, {"type": "heatmap", "z": z.tolist()}]}
    lossy_arrays.start(FLOAT32)
    try:
        lossy_arrays.reduce(figure, [])
        counts = lossy_arrays.changed()
    finally:
        lossy_arrays.start()
    assert figure["data"][0]["z"] == binary and figure["data"][1]["z"] == z.tolist()
    assert counts["heatmap_float32"] == 0


@pytest.mark.parametrize("z", [np.array([[0.1, 0.2, 0.3, 0.4]]), [[0.1, 0.2, None, 0.4], [1.1, 1.2, 1.3, 1.4]]],
                         ids=["one row", "a list of rows"])
def test_a_heatmap_s_coordinates_are_never_its_values(z):
    """Its x and y, and those its controls give it, keep their 64-bit values even when they hold as many
    values as its z is long (one row; z a list of rows, whose length is its number of rows)."""
    times = 1_000_000.123456789 + np.arange(4)
    figure = go.Figure(go.Heatmap(z=z, x=times, y=np.arange(len(z)) + 0.5))
    figure.update_layout(updatemenus=[{"buttons": [{"label": "shifted", "method": "restyle", "args": [
        {"z": [np.asarray(z, dtype=float) * 2], "x": [times + 0.5]}, [0]]}]}])
    (full,) = _payloads([figure], ReportOptions())
    (page,) = _payloads([figure], FLOAT32)
    trace, full_trace = page["figure"]["data"][0], full["figure"]["data"][0]
    assert numbers(trace["z"]).dtype == np.float32 and _payloads.counts["heatmap_float32"] == 1
    assert trace["x"] == full_trace["x"] and trace["y"] == full_trace["y"], "the axes are left"
    button, full_button = page["controls"][0]["buttons"][0]["args"][0], full["controls"][0]["buttons"][0]["args"][0]
    assert numbers(button["z"][0]).dtype == np.float32
    assert button["x"] == full_button["x"], "a control's axis is left"


# --------------------------------------------------------------------------- #
# What a page built with them says
# --------------------------------------------------------------------------- #
def _note_of(figures, options):
    """What a page built with ``options`` holding ``figures`` says near its top."""
    lf.start_page(options=options)
    try:
        for figure in figures:
            lf.figure_to_div(figure, include_axis_size_control=False)
        return note_html(options, ())
    finally:
        lf.start_page()


def test_a_page_says_what_each_lossy_option_changed_and_nothing_where_it_changed_nothing():
    both = ReportOptions(trace_envelope=True, heatmap_float32=True)
    note = _note_of([_time_line(_signal(LONG)), _time_line(_signal(LONG, 4)), _heatmap(np.ones((4, 4)) * 0.5)], both)
    assert "<p><strong>Long traces as an envelope:</strong> because this report was built with --trace-envelope," in note
    assert "(2 in this report)" in note and "(1 in this report)" in note
    assert "<p><strong>Heatmaps in 32-bit floats:</strong> because this report was built with --float32-heatmaps," in note
    assert note.endswith("<p><strong>Report options:</strong> --trace-envelope --float32-heatmaps</p>")
    assert note.index("Long traces") < note.index("Heatmaps in 32-bit") < note.index("Report options")
    # Built with them, a page that changed nothing lists the options and says nothing more.
    assert _note_of([_time_line(_signal(100))], both) == (
        "<p><strong>Report options:</strong> --trace-envelope --float32-heatmaps</p>")
    assert "Heatmaps" not in _note_of([_heatmap(np.ones((4, 4)) * 0.5)], ENVELOPE)
    assert _note_of([_heatmap(np.ones((4, 4)) * 0.5)], ReportOptions()) == ""


def test_the_default_page_is_written_as_before():
    figures = [_time_line(_signal(LONG)), _heatmap(np.ones((4, 4)) * 0.5)]
    lf.start_page()
    for figure in figures:
        lf.figure_to_div(figure, include_axis_size_control=False)
    default = dict(lf.LAZY_PLOT_PAYLOADS)
    lf.start_page(options=ReportOptions(values_once=False))
    for figure in figures:
        lf.figure_to_div(figure, include_axis_size_control=False)
    assert dict(lf.LAZY_PLOT_PAYLOADS) == default
    assert lossy_arrays.changed() == {"trace_envelope": 0, "heatmap_float32": 0}
    lf.start_page()
