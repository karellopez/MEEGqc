"""M3.1e: the subject report's stimulus figures (universal_plots.plot_stim_csv).

* Fix 5: the counts a stimulus figure states (its title's total and per ID,
  each ID's legend entry, the hover's "count") were counts of SAMPLES; they
  are counts of events, runs of consecutive samples holding one ID, as
  ``mne.find_events(consecutive=True)`` finds them. The markers, one per
  sample, stay.
* The report option ``stimulus_events``: each event drawn as one line from
  its first sample to its last, with one hover text; nothing is lost: every
  ID's per-sample signal is rebuilt from the page's payload."""
from __future__ import annotations

import json
import re

import mne
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from meg_qc.plotting import lazy_figures as lf
from meg_qc.plotting import meg_qc_plots
from meg_qc.plotting import universal_plots as up


def _load_helper(name: str):
    """A helper module of the tests (tests/<name>.py)."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

as_drawn = _load_helper("payload_as_drawn")
N = 200
#: STI101: (first sample, number of samples, value). ID 5 from the first sample, a one-sample ID 5, ID 3 followed
#: at once by ID 5, a negative value (not drawn), ID 5 up to the last sample.
RUNS = ((0, 3, 5), (10, 1, 5), (20, 4, 3), (24, 2, 5), (40, 1, 3), (50, 3, -7), (70, 30, 3), (N - 2, 2, 5))


def _table(path, runs=RUNS):
    values = np.zeros(N, dtype=int)
    for first, n, value in runs:
        values[first:first + n] = value
    pd.DataFrame({"time": np.arange(N) / 1000.0 + 12.5, "STI101": values,
                  "STI001": (np.arange(N) % 50 == 0).astype(int), "STI301": np.arange(N) % 97}).to_csv(
        path, sep="\t", index=False)
    return path


@pytest.fixture
def table(tmp_path, found_file):
    return found_file(_table(tmp_path / "sub-01_task-rest_desc-stimulus_meg.tsv"))


def _events(values, stim_id):
    held = np.concatenate(([0], (np.asarray(values) == stim_id).astype(int), [0]))
    return int(np.sum(np.diff(held) == 1))


def _old_figure(time, y_data, col):
    """The ID channel's figure as plot_stim_csv drew it before 3.1e (its counts
    of samples), for the markers."""
    fig = go.Figure()
    ordered_ids = sorted(int(v) for v in y_data[y_data > 0].unique())
    for idx, stim_id in enumerate(ordered_ids):
        indices = y_data == stim_id
        n = int(np.sum(indices))
        fig.add_trace(go.Scatter(x=time[indices], y=np.full(n, f'ID-{stim_id}', dtype=object), mode='markers',
                                 name=f'ID-{stim_id}  (n={n})', marker=dict(color=up._STIM_COLORS[idx], size=6),
                                 hoverinfo='text',
                                 text=np.array([f'ID: {stim_id} | count: {n} | time: {t:.4f} s'
                                                for t in time[indices]], dtype=object)))
    return fig


def test_the_counts_are_of_events_and_the_markers_stay(table):
    df = pd.read_csv(table.path, sep="\t")
    fig = up.plot_stim_csv(table)[0].content
    events = {3: 3, 5: 4}  # ID 3: 20-23, 40, 70-99; ID 5: 0-2, 10, 24-25, 198-199
    assert {i: _events(df["STI101"], i) for i in events} == events
    title = fig.layout.title.text
    assert title == ('STI101<br><sup style="color:#555;">Total events: 7  |  ID-3: 3,  ID-5: 4</sup>')
    assert [tr.name for tr in fig.data] == ["ID-3  (n=3)", "ID-5  (n=4)"]
    assert fig.layout.legend.title.text == "Stim IDs (n = event count)"
    old = _old_figure(df["time"], df["STI101"], "STI101")
    for new_trace, old_trace, stim_id in zip(fig.data, old.data, (3, 5)):
        samples = int((df["STI101"] == stim_id).sum())
        assert np.array_equal(new_trace.x, old_trace.x) and list(new_trace.y) == list(old_trace.y)
        assert new_trace.mode == "markers" and new_trace.marker == old_trace.marker
        assert all(t.startswith(f"ID: {stim_id} | count: {events[stim_id]} | time: ") for t in new_trace.text)
        assert [t.replace(f"count: {events[stim_id]} |", f"count: {samples} |") for t in new_trace.text] == \
            list(old_trace.text)


def test_the_counts_are_those_mne_find_events_gives(tmp_path, found_file):
    """On a channel without an event at its first sample and without negative
    values, find_events(consecutive=True, min_duration=0, shortest_event=1)
    finds the figure's counts; at the first sample it leaves an event out
    (initial_event=False), and it reads a negative value as its absolute
    value: the two differences the full data showed."""
    runs = [r for r in RUNS if r[0] != 0 and r[2] > 0]
    found = found_file(_table(tmp_path / "sub-01_task-rest_desc-stimulus_meg.tsv", runs))
    values = pd.read_csv(found.path, sep="\t")["STI101"].to_numpy()
    raw = mne.io.RawArray(values[None, :].astype(float), mne.create_info(["STI101"], 1000.0, ["stim"]),
                          verbose="error")
    ev = mne.find_events(raw, stim_channel="STI101", consecutive=True, min_duration=0, shortest_event=1,
                         verbose="error")
    title = up.plot_stim_csv(found)[0].content.layout.title.text
    stated = {int(k): int(v) for k, v in re.findall(r"ID-(\d+): (\d+)", title)}
    assert stated == {int(i): int(c) for i, c in zip(*np.unique(ev[:, 2], return_counts=True))} == {3: 3, 5: 3}
    whole = pd.read_csv(_table(tmp_path / "whole.tsv"), sep="\t")["STI101"].to_numpy()
    raw = mne.io.RawArray(whole[None, :].astype(float), mne.create_info(["STI101"], 1000.0, ["stim"]),
                          verbose="error")
    ev = mne.find_events(raw, stim_channel="STI101", consecutive=True, min_duration=0, shortest_event=1,
                         verbose="error")
    assert {int(i): int(c) for i, c in zip(*np.unique(ev[:, 2], return_counts=True))} == {3: 3, 5: 3, 7: 1}


def test_with_the_option_each_event_is_one_line_with_one_hover_text(table):
    default = up.plot_stim_csv(table)[0].content
    fig = up.plot_stim_csv(table, as_events=True)[0].content
    assert fig.layout == default.layout
    assert [tr.name for tr in fig.data] == [tr.name for tr in default.data]
    three = fig.data[0]
    assert three.mode == "lines+markers" and three.hoverinfo == "text"
    assert list(three.x) == [12.52, 12.523, None, 12.54, 12.54, None, 12.57, 12.599, None]
    assert list(three.y) == ["ID-3", "ID-3", None] * 3
    assert three.text[:3] == ("ID: 3 | onset: 12.5200 s | duration: 0.0030 s | samples: 4",) * 2 + (None,)
    assert three.text[3] == "ID: 3 | onset: 12.5400 s | duration: 0.0000 s | samples: 1"
    assert three.line.color == three.marker.color == default.data[0].marker.color


def test_every_sample_of_every_id_is_rebuilt_from_the_page(table):
    """Nothing is lost: each ID's samples, rebuilt from the payload the page
    holds (each event's first and last sample's times and its number of
    samples, over the table's time axis), are the table's."""
    df = pd.read_csv(table.path, sep="\t")
    lf.start_page()
    meg_qc_plots._register_lazy_plotly_figure(up.plot_stim_csv(table, as_events=True)[0].content)
    payload = json.loads(lf.LAZY_PLOT_PAYLOADS["lazy-payload-1"].replace("<\\/", "</"))
    time = df["time"].to_numpy()
    rebuilt = np.zeros(N, dtype=int)
    for trace in payload["figure"]["data"]:
        stim_id = int(trace["name"].split()[0][3:])
        for k in range(0, len(trace["x"]), 3):
            first = int(np.searchsorted(time, trace["x"][k]))
            n = int(re.search(r"samples: (\d+)", trace["text"][k]).group(1))
            assert time[first] == trace["x"][k] and time[first + n - 1] == trace["x"][k + 1]
            rebuilt[first:first + n] = stim_id
    values = df["STI101"].to_numpy()
    assert np.array_equal(rebuilt, np.where(values > 0, values, 0))


def rebuilt_line(times, values, table_times) -> np.ndarray:
    """A step line's samples over the table's time axis, as plotly draws
    ``line_shape='hv'``: each sample the value of the last point at or
    before its time."""
    at = np.searchsorted(np.asarray(times, dtype=float), np.asarray(table_times, dtype=float), side="right") - 1
    return np.asarray(values)[at]


def test_a_channel_drawn_as_a_line_is_a_step_line_through_its_changes_with_the_option(table):
    """M3.1f (3.1e's defect a): a channel drawn as a line (one value above 0,
    or more than 30) is drawn, with the option, as a step line through the
    samples where its value changes and the last one: every sample's value
    rebuilt exactly from the page's payload over the table's time axis. The
    default is as before (every sample)."""
    default, events = up.plot_stim_csv(table), up.plot_stim_csv(table, as_events=True)
    assert [d.name for d in events] == ["Stimulus - STI101", "Stimulus - STI001", "Stimulus - STI301"]
    df = pd.read_csv(table.path, sep="\t")
    for d, e, col in zip(default[1:], events[1:], ("STI001", "STI301")):
        dj, ej = d.content.to_plotly_json(), e.content.to_plotly_json()
        assert d.content.data[0].mode == "lines" and d.content.data[0].line.shape is None
        assert len(d.content.data[0].x) == N, "the default keeps every sample"
        trace = e.content.data[0]
        assert trace.mode == "lines" and trace.line.shape == "hv" and trace.name == col
        assert ej["layout"] == dj["layout"]
        x, y = np.asarray(trace.x, dtype=float), np.asarray(trace.y)
        assert x[0] == df["time"].iloc[0] and x[-1] == df["time"].iloc[-1]
        # STI001 holds 1 at every 50th sample (a point at each change); STI301 changes at every sample.
        assert len(x) == {"STI001": 9, "STI301": N}[col] and np.all(np.diff(x) > 0)
        assert np.array_equal(rebuilt_line(x, y, df["time"]), df[col].to_numpy())
        # Through the page's payload, as it is stored and drawn.
        lf.start_page()
        lf.figure_to_div(e.content)
        drawn = as_drawn.as_drawn(lf.LAZY_PLOT_PAYLOADS["lazy-payload-1"], lf.LAZY_PLOT_TEMPLATES)
        line = drawn["figure"]["data"][0]
        assert line["line"]["shape"] == "hv"
        assert np.array_equal(rebuilt_line(line["x"], line["y"], df["time"]), df[col].to_numpy())


@pytest.mark.parametrize("values, rows", [
    ([0, 0, 1, 1, 0], [0, 2, 4]), ([3], [0]), ([1, 1, 1], [0, 2]), ([], []),
    ([0.0, np.nan, np.nan, 2.0, 2.0], [0, 1, 3, 4]), ([5, 4, 3], [0, 1, 2])])
def test_the_change_points_of_a_line_are_its_first_its_changes_and_its_last(values, rows):
    assert up.change_points(np.asarray(values)).tolist() == rows
    if values:
        kept_rows = up.change_points(np.asarray(values))
        times = np.arange(len(values)) * 0.001
        rebuilt = rebuilt_line(times[kept_rows], np.asarray(values)[kept_rows], times)
        assert np.array_equal(rebuilt, np.asarray(values), equal_nan=True)


def test_the_option_reaches_the_stimulus_figure_of_a_subject_report(table):
    """Through the subject report's figure builder (process_subject ->
    _build_metric_derivatives -> build_metric_derivatives_from_tsv)."""
    settings = {"m_or_g": ["mag", "grad"]}
    for flag, mode in ((False, "markers"), (True, "lines+markers")):
        derivs, _ = meg_qc_plots._build_metric_derivatives("stimulus", [table], None, settings, stimulus_events=flag)
        figure = derivs["STIMULUS"][0].content
        assert figure.data[0].mode == mode
