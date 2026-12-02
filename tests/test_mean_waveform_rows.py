"""M3.1h item 1: the subject report's mean R wave and mean blink figures draw
the rows of the reference table that hold something to draw, not every row
of it.

A reference table (``desc-ECGchannel``, ``desc-EOGchannel``) has one row per
sample of the recording and its mean waveform only in its first few hundred
rows: the rest hold no time and no value (CamCAN sub-CC320904's ECG figure
held 542,000 points, 161 with a time). The figure now draws the rows from the
first to the last holding a time or a value it draws
(:func:`meg_qc.plotting.universal_plots.waveform_rows`): every point, gap,
hover text and axis range is the one drawn before; a row inside without a
time stays (a gap stays a gap); the table itself is not changed."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from meg_qc.calculation.metrics.ECG_EOG_meg_qc import _build_reference_df
from meg_qc.outputs import Found
from meg_qc.plotting import universal_plots as up


def _table(tmp_path, kind="ecg_reference", n=2_000, wave=40, shifted=True, change=None):
    """A reference table as the calculation writes it: a signal of ``n``
    samples, a mean waveform of ``wave`` samples (its times from -0.08 s),
    shifted for ECG; ``change`` edits the frame before it is written."""
    rng = np.random.default_rng(3)
    mean_wave = rng.normal(size=wave) * 1e-6
    frame = _build_reference_df(
        "ECG063" if kind == "ecg_reference" else "EOG062", rng.normal(size=n), np.array([10, 900, 1800]), 1000.0,
        mean_wave, np.linspace(-0.08, 0.08, wave), "recorded",
        mean_wave_shifted=mean_wave * 0.9 if shifted else None)
    if change is not None:
        change(frame)
    path = tmp_path / ("sub-01_task-rest_desc-ECGchannel_meg.tsv" if kind == "ecg_reference"
                       else "sub-01_task-rest_desc-EOGchannel_meg.tsv")
    frame.to_csv(path, sep="\t", index=False)
    return Found(kind, path, path.name, None, (), "meegqc", "unreleased"), path


def _traces(found, what):
    (derivative,) = up.plot_mean_rwave_csv(found, what)
    return [(np.asarray(t.x, dtype=float), np.asarray(t.y, dtype=float), t.name) for t in derivative.content.data]


def _old_traces(path, columns):
    """What the figure drew before 3.1h: the table's whole columns."""
    df = pd.read_csv(path, sep="\t", low_memory=False)
    return [(df["mean_rwave_time"].to_numpy(dtype=float), df[c].to_numpy(dtype=float)) for c in columns]


def _drawn(x, y):
    """The points plotly.js draws of a line, and its y axis's range: a point
    without a number in x or y draws nothing and breaks the line (a gap);
    y values count in the axis range whatever x is."""
    finite = np.isfinite(x) & np.isfinite(y)
    gaps = np.flatnonzero(~finite)
    inner = gaps[(gaps > np.flatnonzero(finite).min()) & (gaps < np.flatnonzero(finite).max())]
    segments = np.split(np.flatnonzero(finite), np.searchsorted(np.flatnonzero(finite), inner))
    y_values = y[np.isfinite(y)]
    return ([(x[s].tolist(), y[s].tolist()) for s in segments if s.size],
            (float(y_values.min()), float(y_values.max())), np.flatnonzero(finite).size)


@pytest.mark.parametrize("kind, what, shifted", [("ecg_reference", "ECG", True), ("ecg_reference", "ECG", False),
                                                 ("eog_reference", "EOG", False)])
def test_the_figure_draws_the_waveform_s_rows_and_leaves_the_rest_out(tmp_path, kind, what, shifted):
    found, path = _table(tmp_path, kind, shifted=shifted)
    traces = _traces(found, what)
    columns = ["mean_rwave"] + (["mean_rwave_shifted"] if what == "ECG" and shifted else [])
    old = _old_traces(path, columns)
    assert [name for *_, name in traces] == (["Original ECG", "Shifted ECG"] if len(columns) == 2
                                              else [f"Original {what}"])
    for (x, y, _name), (old_x, old_y) in zip(traces, old):
        assert len(old_x) == 2_000 and len(x) == 40, "the waveform's 40 rows, not the table's 2,000"
        np.testing.assert_array_equal(x, old_x[:40])
        np.testing.assert_array_equal(y, old_y[:40])
        assert np.isnan(old_x[40:]).all() and np.isnan(old_y[40:]).all(), "what was left out drew nothing"
        assert _drawn(x, y) == _drawn(old_x, old_y), "every point, gap and axis range as drawn before"


def test_a_gap_inside_the_waveform_stays_a_gap(tmp_path):
    def gap(frame):
        frame.loc[[12, 13], "mean_rwave_time"] = None
        frame.loc[20, ["mean_rwave", "mean_rwave_shifted"]] = None
    found, path = _table(tmp_path, change=gap)
    (x, y, _), (sx, sy, _) = _traces(found, "ECG")
    (old_x, old_y), (old_sx, old_sy) = _old_traces(path, ["mean_rwave", "mean_rwave_shifted"])
    assert len(x) == 40 and np.isnan(x[[12, 13]]).all() and np.isnan(y[20]), "the rows inside stay, NaN as NaN"
    np.testing.assert_array_equal(x, old_x[:40])
    np.testing.assert_array_equal(sy, old_sy[:40])
    assert _drawn(x, y) == _drawn(old_x, old_y) and _drawn(sx, sy) == _drawn(old_sx, old_sy)
    assert len(_drawn(x, y)[0]) == 3, "two gaps: three pieces of line, as before"


def test_rows_before_the_waveform_without_a_time_are_left_out_and_a_value_without_a_time_stays(tmp_path):
    """Rows before the first time are left out as those after it are; a row
    with a value but no time stays (its value counts in the y axis's range,
    so the axis is the one drawn before)."""
    def moved(frame):
        values = frame[["mean_rwave", "mean_rwave_time", "mean_rwave_shifted"]].to_numpy().copy()
        frame[["mean_rwave", "mean_rwave_time", "mean_rwave_shifted"]] = np.roll(values, 5, axis=0)
        frame.loc[60, "mean_rwave"] = 7.0  # a value far beyond the waveform, without a time
    found, path = _table(tmp_path, change=moved)
    (x, y, _), _shifted = _traces(found, "ECG")
    old_x, old_y = _old_traces(path, ["mean_rwave"])[0]
    np.testing.assert_array_equal(x, old_x[5:61])
    np.testing.assert_array_equal(y, old_y[5:61])
    assert _drawn(x, y) == _drawn(old_x, old_y) and _drawn(x, y)[1][1] == 7.0


def test_the_table_is_not_changed(tmp_path):
    found, path = _table(tmp_path)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    _traces(found, "ECG")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_the_rows_kept_from_a_frame(tmp_path):
    frame = pd.DataFrame({"mean_rwave_time": [np.nan, 0.0, np.nan, 0.2, np.nan, np.nan],
                          "mean_rwave": [np.nan, 1.0, 2.0, np.nan, np.nan, np.nan],
                          "mean_rwave_shifted": [np.nan, np.nan, np.nan, np.nan, 5.0, np.nan]})
    assert up.waveform_rows(frame).index.tolist() == [1, 2, 3]
    assert up.waveform_rows(frame, shifted=True).index.tolist() == [1, 2, 3, 4]
    assert up.waveform_rows(frame.iloc[[0, 5]]).empty
