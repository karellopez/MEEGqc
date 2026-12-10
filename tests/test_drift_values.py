"""Drift's values and its stored record, at an odd sampling rate too (step
Q1.5: the mutants Q0 found surviving): the slow part per block, its size,
range and trend per minute, the points kept, the channels flagged above
the limit (a type of one channel never), the record's every key."""
from __future__ import annotations

import contextlib
import io
from types import SimpleNamespace

import mne
import numpy as np
import pytest

from meg_qc.calculation.metrics import drift_meg_qc as drift


def _raw(rows, sfreq, names=None, kinds="mag"):
    names = names or [f"MEG{k:03d}1" for k in range(len(rows))]
    return mne.io.RawArray(np.asarray(rows, dtype=float), mne.create_info(names, sfreq, kinds), verbose=False)


def test_the_blocks_are_whole_numbers_of_samples_at_any_rate():
    sfreq = 1017.25
    raw = _raw([np.arange(int(sfreq * 5) + 7, dtype=float)], sfreq)
    means, block = drift.block_means(raw, raw.ch_names)
    assert block == 1017 / sfreq and means.shape == (1, 5)
    assert means[0, 0] == pytest.approx(np.arange(1017).mean())


def test_size_range_and_trend_per_minute_of_a_line():
    slow = np.vstack([np.arange(120.0), np.zeros(120)])          # one unit per block of 0.5 s: 120 per minute
    found = drift.drift_measures(slow, 0.5)
    assert found["trend"][0] == pytest.approx(120.0) and found["trend"][1] == 0.0
    assert found["range"][0] == 119.0 and found["size"][0] == pytest.approx(np.arange(120.0).std())


def test_four_points_are_kept_per_period():
    idx, times = drift.kept_points(100, 0.5, 0.1)               # a period of 10 s: a point every 2.5 s = 5 blocks
    assert list(idx[:3]) == [0, 5, 10] and list(times[:3]) == [0.25, 2.75, 5.25]
    idx, times = drift.kept_points(10, 1.0, 1.0)               # faster than a block: every block
    assert list(idx) == list(range(10))
    assert drift._seconds(2.74999) == "2.75" and drift._seconds(3.0) == "3"


def test_a_channel_is_flagged_only_above_the_limit():
    assert drift.flagged({"A": 1.0}, 1.0) == ({}, 1.0)          # one channel: its size is the limit
    out, limit = drift.flagged({"A": 1.0, "B": 1.0, "C": 4.0}, 1.0)
    assert out == {"C": 4.0} and limit == pytest.approx(2.0 + np.std([1.0, 1.0, 4.0]))
    assert drift.flagged({}, 1.0)[0] == {} and np.isnan(drift.flagged({}, 1.0)[1])


def _channel(name, kind, loc=(0.1, 0.2, 0.3)):
    return SimpleNamespace(name=name, type=kind, lobe="Left Frontal", lobe_color="#123", system="sys",
                           loc=None if loc is None else np.array(loc))


def test_the_record_and_the_table_of_a_recording():
    sfreq, seconds = 100.0, 60
    t = np.arange(int(sfreq * seconds)) / sfreq
    rows = [np.zeros_like(t), 1e-12 * t / seconds, 1e-12 * np.sin(2 * np.pi * t / 40), 5e-12 * t / seconds]
    names = ["MEG0011", "MEG0021", "MEG0031", "MEG0041"]
    raw = _raw(rows, sfreq, names)
    lobes = {"mag": {"Left Frontal": [_channel("MEG0011", "mag", None), _channel("MEG0021", "mag"),
                                      _channel("MEG0031", "mag", (1.0,)), _channel("MEG0041", "mag"),
                                      _channel("MEG9999", "mag")]}}
    with contextlib.redirect_stdout(io.StringIO()) as said:
        derivs, simple, note = drift.DRIFT_meg_qc({"freq_max": 0.1, "drift_lvl": 1.0}, {"mag": names}, lobes, raw,
                                                  ["mag", "grad"], high_pass=0.1)
    assert note == "" and "Drift measured on 4 channels (60 one-second blocks)." in said.getvalue()
    assert derivs[0].name == "Drift" and derivs[0].content_type == "df"
    table = derivs[0].content
    assert list(table["Name"]) == names
    assert table.loc[0, ["Sensor_location_0", "Sensor_location_1", "Sensor_location_2"]].isna().all()
    assert table.loc[2, ["Sensor_location_0", "Sensor_location_1", "Sensor_location_2"]].isna().all()
    assert list(table.loc[1, ["Sensor_location_0", "Sensor_location_1", "Sensor_location_2"]]) == [0.1, 0.2, 0.3]
    assert list(table.columns[:11]) == list(drift.HEAD_COLUMNS) and table.columns[11] == "Drift_sec_0.5"
    block = simple["DRIFT_all_time_series"]
    mag = block["mag"]
    assert mag["number_of_drifting_ch"] == 1 and mag["percent_of_drifting_ch"] == 25.0 and mag["drift_lvl"] == 1.0
    assert list(mag["details"]["drifting_ch"]) == ["MEG0041"]
    sizes = np.sort(table["Drift"].to_numpy())
    assert mag["median_drift"] == pytest.approx(float(np.median(sizes)))
    assert block["grad"] is None and block["eeg"] is None and block["description"] == drift.DESCRIPTION
    assert simple["settings"] == {"freq_max": 0.1, "drift_lvl": 1.0, "high_pass": 0.1, "block_seconds": 1.0,
                                  "trace_step_seconds": 2.0, "trace_points": 30}


def test_a_recording_three_periods_long_is_measured_and_a_shorter_one_said():
    raw = _raw([np.zeros(3000)], 100.0)                       # 30 s: exactly three periods of 0.1 Hz
    with contextlib.redirect_stdout(io.StringIO()):
        derivs, simple, note = drift.DRIFT_meg_qc({"freq_max": 0.1, "drift_lvl": 1.0}, {"mag": raw.ch_names},
                                                  {"mag": {}}, raw, ["mag"])
    assert note == "" and simple["settings"]["trace_points"] == 15
    short = _raw([np.zeros(2900)], 100.0)
    with contextlib.redirect_stdout(io.StringIO()) as said:
        derivs, simple, note = drift.DRIFT_meg_qc({"freq_max": 0.1, "drift_lvl": 1.0}, {"mag": raw.ch_names},
                                                  {}, short, ["mag"])
    assert derivs == [] and note == ("Drift not measured: the recording is 29.0 s long, shorter than three periods "
                                     "of [Drift] freq_max = 0.1 Hz (30 s).")
    assert simple == {"description": note} and note in said.getvalue()


def test_a_point_kept_every_block_steps_by_a_block():
    raw = _raw([np.zeros(1200), np.ones(1200)], 100.0)        # freq_max 0.3 Hz: four points a period is every block
    with contextlib.redirect_stdout(io.StringIO()):
        _d, simple, _n = drift.DRIFT_meg_qc({"freq_max": 0.3, "drift_lvl": 0.0}, {"eeg": raw.ch_names}, {}, raw,
                                            ["eeg"])
    assert simple["settings"]["trace_step_seconds"] == 1.0 and simple["settings"]["trace_points"] == 12


def test_the_range_is_highest_minus_lowest_away_from_zero():
    found = drift.drift_measures(np.array([[3.0, 5.0, 4.0, 7.0]]), 1.0)
    assert found["range"][0] == 4.0


def test_the_slow_part_is_filtered_at_the_blocks_own_rate():
    rng = np.random.default_rng(0)
    means = rng.standard_normal((2, 200))
    expected = mne.filter.filter_data(means, 2.0, l_freq=None, h_freq=0.1, method="iir", verbose=False)
    assert np.allclose(drift.slow_part(means, 0.5, 0.1), expected)


def test_a_one_hertz_recording_takes_one_sample_a_block():
    means, block = drift.block_means(_raw([np.arange(6.0)], 1.0), ["MEG0001"])
    assert block == 1.0 and list(means[0]) == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]


def test_seconds_are_written_to_three_decimals():
    assert drift._seconds(0.12345) == "0.123"


def test_every_type_measured_is_stored_with_its_share_to_one_decimal():
    sfreq, seconds = 50.0, 60
    t = np.arange(int(sfreq * seconds)) / sfreq
    rows = [np.zeros_like(t), np.zeros_like(t), 3e-12 * t / seconds, 1e-12 * t / seconds, np.zeros_like(t)]
    names = ["MEG0011", "MEG0021", "MEG0031", "MEG0012", "MEG0013"]
    raw = mne.io.RawArray(np.asarray(rows), mne.create_info(names, sfreq, ["mag"] * 3 + ["grad"] * 2), verbose=False)
    full = np.arange(12) * 0.1
    lobes = {"mag": {"Left Frontal": [_channel("MEG9999", "mag"), _channel("MEG0011", "mag", full),
                                      _channel("MEG0021", "mag"), _channel("MEG0031", "mag")]},
             "grad": {"Left Frontal": [_channel("MEG0012", "grad"), _channel("MEG0013", "grad")]}}
    channels = {"mag": names[:3], "grad": names[3:]}
    with contextlib.redirect_stdout(io.StringIO()):
        derivs, simple, _n = drift.DRIFT_meg_qc({"freq_max": 0.1, "drift_lvl": 0.5}, channels, lobes, raw,
                                                ["mag", "grad"])
    table = derivs[0].content
    assert list(table["Name"]) == names                                  # an unmeasured channel first is passed over
    assert list(table.loc[0, ["Sensor_location_0", "Sensor_location_1", "Sensor_location_2"]]) == [0.0, 0.1, 0.2]
    block = simple["DRIFT_all_time_series"]
    assert block["mag"]["percent_of_drifting_ch"] == 33.3 and block["grad"]["number_of_drifting_ch"] == 1
    assert block["grad"]["percent_of_drifting_ch"] == 50.0
    assert set(simple) == {"measurement_unit_mag", "measurement_unit_grad", "measurement_unit_eeg",
                           "DRIFT_all_time_series", "settings"}            # no local metric
