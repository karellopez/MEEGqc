"""GQI 2's parts held exactly (meg_qc.calculation.gqi2): each record's keys
and rounding, each rule's boundary (a value at the threshold, a run one
sample short, a piece one sample long), each default, against values worked
out by hand or by numpy, SciPy and MNE. The mutation test of the step
(scripts/mutation.py) found what the other tests let pass."""
from __future__ import annotations

import math

import mne
import numpy as np
import pandas as pd
import pytest
from scipy.signal import welch

from meg_qc.calculation.gqi2 import amplitude as A
from meg_qc.calculation.gqi2 import definitions as D
from meg_qc.calculation.gqi2 import line_noise as L
from meg_qc.calculation.gqi2 import physiology as P
from meg_qc.calculation.gqi2 import scoring as S
from meg_qc.calculation.gqi2 import timeline as T
from meg_qc.calculation.objects import QC_derivative

SETTINGS = dict(D.MEASURE_SETTINGS)


def raw_of(data, sfreq=100.0, names=None):
    names = names or [f"C{k:03d}" for k in range(len(data))]
    return mne.io.RawArray(np.asarray(data, dtype=float), mne.create_info(names, sfreq, "mag"), verbose=False)


class _Nameless:
    content = pd.DataFrame({"x": [1.0]})


# --------------------------------------------------------------------------- timeline
def test_the_muscle_record_exactly():
    sfreq = 300.0
    t = np.arange(3001) / sfreq
    scores = np.zeros(3001)
    scores[300:400] = 9.0
    scores[460] = 5.0                       # at the threshold: not above it
    table = pd.DataFrame({"data_times": t, "scores_muscle": scores})
    record = T.muscle_family([_Nameless(), QC_derivative(table, "Muscle", "df")], {"threshold_muscle": [5.0]})
    assert record == {"value": 3.3322, "seconds": 0.333, "threshold_z": 5.0, "min_length_good_s": 0.2,
                      "intervals_s": [[1.0, 1.333]]}
    filled = T.muscle_family([QC_derivative(table, "Muscle", "df")], {"threshold_muscle": [4.0], "min_length_good": 0.5})
    assert filled["value"] == round(100 * 161 / 3001, 4) and filled["min_length_good_s"] == 0.5
    assert filled["intervals_s"] == [[1.0, 1.537]]
    assert T._table([QC_derivative([1, 2], "Muscle", "df")], "Muscle") is None


def test_the_muscle_trace_is_read_carefully():
    times = pd.DataFrame({"scores_muscle": [9.0, 9.0, 0.0]})
    assert T.muscle_mask([QC_derivative(times, "Muscle", "df")], 5.0, 0.2) is None      # no times
    table = pd.DataFrame({"data_times": [0.0, 0.01, "x", 0.03], "scores_muscle": [9.0, 0.0, 9.0, np.nan]})
    mask, sfreq = T.muscle_mask([QC_derivative(table, "Muscle", "df")], 5.0, 0.0)
    assert mask.tolist() == [True, False] and sfreq == pytest.approx(100.0)
    two = pd.DataFrame({"data_times": [0.0, 0.5], "scores_muscle": [9.0, 0.0]})
    assert T.muscle_mask([QC_derivative(two, "Muscle", "df")], 5.0, 0.0)[0].tolist() == [True, False]


def test_short_gaps_are_filled_up_to_and_not_at_their_length():
    assert T.fill_short_gaps(np.array([1, 0, 1], dtype=bool), 2).tolist() == [True, True, True]
    assert T.fill_short_gaps(np.array([1, 0, 0, 1], dtype=bool), 2).tolist() == [True, False, False, True]
    assert T.fill_short_gaps(np.array([1, 1, 0, 1], dtype=bool), 1).tolist() == [True, True, False, True]
    assert T._intervals(np.array([0, 1, 1], dtype=bool), 10.0) == [[0.1, 0.3]]
    assert T._intervals(np.array([1, 0, 1, 0, 0, 1], dtype=bool), 3.0) == [[0.0, 0.333], [0.667, 1.0], [1.667, 2.0]]


def test_the_head_motion_record_exactly():
    head = {"percent_time_above_displacement": 12.5, "max_displacement_mm": 6.0, "fd_mean_mm": 0.2,
            "coverage_percent": 98.0, "source": "cHPI"}
    table = pd.DataFrame({"t": [0.0, 1.23456, 2.0], "displacement": [0.0, 5.5, 5.0]})
    assert T.head_family(head, [QC_derivative(table, "HeadMotion", "df")]) == {
        "value": 12.5, "max_displacement_mm": 6.0, "fd_mean_mm": 0.2, "displacement_threshold_mm": None,
        "coverage_percent": 98.0, "source": "cHPI", "intervals_s": [[1.235, 2.235]]}
    head["displacement_threshold_mm"] = 5.4
    assert T.head_family(head, [QC_derivative(table, "HeadMotion", "df")])["intervals_s"] == [[1.235, 2.235]]
    head["displacement_threshold_mm"] = 5.6
    assert T.head_family(head, [QC_derivative(table, "HeadMotion", "df")])["intervals_s"] == []
    assert T.head_family({}, []) == {"value": None, "why": ""}
    assert T.head_family({"description": "none"}, [])["why"] == "none"


def test_the_usable_time_and_channels_exactly():
    assert T.usable_time(0.3, [[[0.0, 0.1]]]) == 66.6667
    assert T.usable_time(0.1, [[[0.0, 0.1]]]) == 0.0 and T.usable_time(0.1, []) == 100.0
    assert T.usable_channels(3, ["a"]) == 66.6667


# --------------------------------------------------------------------------- physiology
def test_the_reference_is_read_carefully():
    table = pd.DataFrame({"ECG1": [0.0] * 4, "event_indexes": ["10", "x", 30, None], "fs": [None] * 4,
                          "signal_source": [None] * 4})
    ref = P.reference_of([_Nameless(), QC_derivative(table, "ECGchannel", "df")], "ECG")
    assert ref["events"].tolist() == [10, 30] and ref["events"].dtype.kind == "i"
    assert ref["sfreq"] is None and ref["source"] == "unknown"
    assert ref["mean_wave"].size == 0 and ref["mean_wave_times"].size == 0
    assert not P.is_synthetic("unknown") and not P.is_synthetic(" ") and P.is_synthetic("x")
    # Without a rate, events are taken as they are.
    assert P.usable_events(ref, 100.0, 1000, "cardiac").tolist() == [30]
    ref = {"events": np.array([200, 600]), "sfreq": 1000.5}
    assert P.usable_events(ref, 1000.0, 1000, "cardiac").tolist() == [200, 600][:1] + [round(600 * 1000 / 1000.5)]
    assert P.usable_events(None, 100.0, 10, "ocular").dtype.kind == "i"


def test_complete_windows_and_random_times_at_their_bounds():
    assert P._complete(np.array([19, 20, 80, 81]), 20, 20, 100).tolist() == [20, 80]
    draws = P.random_times(200, 10, 10, 30, 0)
    assert draws.min() >= 10 and draws.max() <= 20 and {10, 20} <= set(draws.tolist())
    assert np.array_equal(P.random_times(3, 5, 5, 10, 1), np.array([5, 5, 5]))


def _shares_by_hand(data, events, before, after, draws=5):
    data = data - data.mean(axis=1, keepdims=True)
    off = np.arange(-before, after)

    def share(e):
        tmpl = data[:, e[:, None] + off[None, :]].mean(axis=1)
        return len(e) * (tmpl ** 2).sum(axis=1) / (data ** 2).sum(axis=1)
    rnd = np.mean([share(np.sort(np.random.default_rng(s).integers(before, data.shape[1] - after + 1, size=len(events))))
                   for s in range(draws)], axis=0)
    return share(events) - rnd


def test_the_explained_shares_equal_numpy_s_by_hand_with_offsets_and_an_artifact_after_the_event():
    rng = np.random.default_rng(9)
    n, sfreq = 6000, 100.0
    events = np.arange(50, n - 60, 120)
    data = rng.normal(size=(3, n)) + np.array([[5.0], [-3.0], [0.0]])
    for e in events:
        data[0, e + 10:e + 35] += 4.0                     # the artifact after the event
    got = P.explained_shares(data, events, sfreq, (-0.2, 0.4))
    np.testing.assert_allclose(got, _shares_by_hand(data, events, 20, 40), rtol=1e-12)
    assert got[0] > 0.3


def test_a_type_s_shares_are_band_passed_by_mne_s_iir_below_nyquist():
    rng = np.random.default_rng(10)
    sfreq = 60.0                                          # Nyquist 30: the cardiac band's 35 Hz is cut at 29
    data = rng.normal(size=(2, 6000))
    events = np.arange(30, 5900, 70)
    raw = raw_of(data, sfreq=sfreq)
    got = P.type_shares(raw, raw.ch_names, events, "cardiac")
    band = mne.filter.filter_data(data, sfreq, 5.0, 29.0, method="iir", verbose=False)
    np.testing.assert_allclose(got, 100.0 * P.explained_shares(band, events, sfreq, (-0.2, 0.4)), rtol=1e-12)


def test_the_half_height_width_and_the_blink_time_exactly():
    times = np.array([0.0, 0.1, 0.2])
    assert P.half_height_width(np.array([0.0, 2.0, 0.0]), times) == pytest.approx(0.1)
    # A sample exactly at half height belongs to the blink; the median subtracted first.
    wave = np.array([0.0, 0.0, 0.0, 1.0, 2.0, 1.0, 0.0, 0.0, 0.0]) + 7.0
    assert P.half_height_width(wave, np.arange(9) / 10.0) == pytest.approx(0.2 + 0.1)
    # Up to both ends.
    assert P.half_height_width(np.array([4.0, 5.0, 4.0, 0.0, 0.0, 0.0, 4.0]), np.arange(7.0)) == pytest.approx(3.0)
    assert P.half_height_width(np.array([0.0, 0.0, 0.0, 4.0, 5.0]), np.arange(5.0)) == pytest.approx(2.0)
    ref = {"mean_wave": np.array([0.0, 2.0, 0.0]), "mean_wave_times": np.array([0.0, 1 / 3, 2 / 3])}
    assert P.blink_time_percent(ref, 1, 0.9) == round(100 * (1 / 3) / 0.9, 4)


def test_the_summaries_exactly():
    value, types = P.family_of_types({"mag": np.array([1.0, 2.0, 4.0 / 3.0])})
    assert value == 1.3333 and types == {"mag": {"n_channels": 3, "percent": 1.3333, "percent_q90": 1.8667}}
    assert P.family_of_types({}) == (None, {})


# --------------------------------------------------------------------------- scoring
ANCHORS = {"gqi_version": 2, "provisional": False, "origin": {"how": "x"}, "modalities": {
    m: {"anchors": {s: {"good": 0.0, "bad": 20.0} for f in fams for s in D.SCORED[f]},
        "families": {f: {"typical": 80.0, "p5": 50.0, "p95": 95.0} for f in fams}}
    for m, fams in D.DEFINITION.items()}}


def _record(modality=None, value=2.0):
    families = {f: {"status": D.MEASURED, "measures": {m: value for m in D.SCORED[f]}} for f in D.FAMILIES}
    out = {"families": families, "measures_version": 1, "meegqc_version": "9", "usable": {"percent_time": 1.0}}
    if modality:
        out["modality"] = modality
    return out


def test_the_geometric_mean_s_weights_at_their_bounds():
    assert S.geometric_mean({"a": 50.0, "b": 10.0}, {"a": 0.5}) == pytest.approx(50.0)
    assert S.geometric_mean({"a": 50.0}, {"a": 0.5}) == pytest.approx(50.0)


def test_what_makes_a_custom_gqi2_exactly():
    assert S.why_custom({"weights": {"channels": 2.0}}) == ()
    assert S.why_custom({"exclude_synthetic_references": True}) == ("exclude_synthetic_references",)
    assert S.why_custom({"anchors": {"segments": {"good": 1.0, "bad": None}}}) == ("good_segments",)
    standard = S.definition_of("meg", {"missing": "ignore"}, anchors_file=ANCHORS)
    assert standard.standard is True and standard.missing == "typical" and standard.exclude_synthetic is False
    assert standard.weights == {f: 1.0 for f in D.FAMILIES} and standard.why_custom == ()
    custom = S.definition_of("meg", {"anchors": {"segments": {"good": 1.0, "bad": None}}}, standard=False,
                             anchors_file=ANCHORS)
    assert custom.standard is False and custom.missing == "typical" and custom.exclude_synthetic is False
    assert custom.weights == {f: 1.0 for f in D.FAMILIES} and custom.anchors["segments"] == {"good": 1.0, "bad": 20.0}


def test_a_scored_recording_exactly():
    out = S.score_recording(_record(), anchors_file=ANCHORS)
    assert set(out) == {"gqi_version", "measures_version", "measures_meegqc_version", "anchors", "standard", "custom",
                        "usable"}
    assert out["gqi_version"] == 2 and out["measures_version"] == 1 and out["measures_meegqc_version"] == "9"
    assert out["anchors"] == {"provisional": False, "origin": {"how": "x"}} and out["usable"] == {"percent_time": 1.0}
    family = out["standard"]["families"]["channels"]
    assert family == {"status": D.MEASURED, "score": 90.0, "measures": {"channels": 2.0}, "weight": 1.0,
                      "anchors": {"channels": {"good": 0.0, "bad": 20.0}}}
    assert set(out["standard"]["families"]) == set(D.FAMILIES)                       # no modality: MEG
    eeg = S.score_recording(_record("eeg", value=1.0 / 3.0), anchors_file=ANCHORS)
    assert eeg["standard"]["families"]["channels"]["score"] == round(100 * (20 - 1 / 3) / 20, 2) == 98.33
    assert "head_motion" not in eeg["standard"]["families"]
    assert S.score_recording({"modality": "meg", "families": {}}, anchors_file=ANCHORS)["usable"] == {}
    rescored = S.rescore([_record()], {"exclude_synthetic_references": True}, ANCHORS)[0]
    assert rescored["custom"]["custom_because"] == ["exclude_synthetic_references"]
    assert S.score_recording(_record())["anchors"]["origin"] == S.standard_anchors()["origin"]
    assert S._rounded(None) is None


# --------------------------------------------------------------------------- line noise
def test_the_frequencies_measured_at_their_bounds():
    assert L.targets(None, (5.0, 5.5), 140.0) == [5.5]
    assert L.targets(50.0, (), 105.0) == [50.0, 100.0]
    assert L.targets(None, (135.0, 140.0), 140.0) == [135.0]
    assert L.targets(50.0, (), 140.0, guards=(51.0,)) == [100.0]
    assert L.targets(50.0, (), 140.0, guards=(51.5,)) == [50.0, 100.0]


def test_pieces_are_the_channels_asked_for_and_their_own_samples():
    rng = np.random.default_rng(11)
    sfreq = 100.0
    data = rng.normal(size=(3, 1500)) * np.array([[1.0], [2.0], [3.0]])
    raw = raw_of(data, sfreq=sfreq)
    pieces = list(L.piece_spectra(raw, ["C002", "C000"], 10.0, 30.0))
    assert len(pieces) == 1                              # 15 s: one whole piece of 10 s
    freqs, power = pieces[0]
    f, p = welch(data[[2, 0], :1000], fs=sfreq, window="hann", nperseg=200, noverlap=100, axis=-1)
    np.testing.assert_allclose(power, p[:, f <= 30.0], rtol=1e-12)
    assert freqs[-1] == 30.0
    two = list(L.piece_spectra(raw_of(data[:, :1000].repeat(2, axis=1), sfreq), ["C001"], 10.0, 30.0))
    np.testing.assert_allclose(two[1][1], welch(data[1, :1000].repeat(2)[1000:], fs=sfreq, nperseg=200)[1][None, :61],
                               rtol=1e-12)


def test_a_line_s_background_and_peak_at_their_bounds():
    freqs = np.arange(0.0, 20.0, 0.5)
    power = np.ones((1, freqs.size))
    power[0, freqs == 4.5] = 10.0                        # a peak at 4.5 Hz: its flanks reach 0 Hz, left out
    got = L.db_above_background(freqs, power, [4.5], ())
    assert got[0, 0] == pytest.approx(10.0)
    power[0, freqs == 6.5] = 100.0                       # inside the flank of 4.5 unless guarded
    assert L.db_above_background(freqs, power, [4.5], [6.5])[0, 0] == pytest.approx(10.0)
    assert L.db_above_background(freqs, power, [4.5], [])[0, 0] != pytest.approx(10.0)
    power = np.ones((1, freqs.size))
    power[0, freqs == 10.5] = 100.0                      # half a hertz from 10: the peak's bin
    assert L.db_above_background(freqs, power, [10.0], ())[0, 0] == pytest.approx(20.0)
    # Three bins are enough for a background; the first frequency without one leaves the next measured.
    few = np.array([5.0, 7.5, 8.0, 10.0])
    assert L._background(few, np.ones((1, 4)), 10.0, ()) is not None
    grid = np.arange(0.0, 40.0, 0.5)
    out = L.db_above_background(grid, np.ones((1, grid.size)), [10.0, 30.0], (5.0, 7.0, 13.0, 15.0))
    assert np.isnan(out[0, 0]) and out[0, 1] == pytest.approx(0.0)


def test_a_type_s_lines_exactly():
    lines = L.TypeLines(["a", "b"])
    freqs = np.arange(0.0, 60.0, 0.5)
    power = np.ones((2, freqs.size))
    power[0, freqs == 50.0] = 10.0                       # exactly the threshold: not above
    power[1, freqs == 50.0] = 1000.0
    power[:, freqs == 30.0] = 1000.0                     # a cHPI line, reported
    lines.add(freqs, power, [50.0], [30.0])
    lines.add(freqs, power, [], [])
    assert lines.values().shape == (2, 2) and np.isnan(lines.values()[:, 1]).all()
    assert L.TypeLines(["a"]).values().shape == (1, 0)
    lines = L.TypeLines(["a", "b"])
    lines.add(freqs, power, [50.0], [30.0])
    assert lines.record([50.0], [30.0], 10.0, 50.0) == {
        "level_db": 20.0, "extent_percent": 50.0, "n_pieces": 1, "frequencies_db": {"50": 20.0},
        "chpi_db": {"30": 30.0}, "channels_above": ["b"], "pieces_above": [0]}
    assert lines.record([50.0], [30.0], 10.0, 50.0001)["pieces_above"] == []
    assert L.level_and_extent(np.array([1.0, 2.0, 11.0, 11.0 / 3.0]), 10.0) == (2.8333, 25.0)
    assert L.level_and_extent(np.array([10.0, 10.0]), 10.0) == (10.0, 0.0)
    assert L._median(np.array([1.0 / 3.0])) == 0.3333


def test_the_peaks_found_elsewhere_are_read_in_any_order():
    psd = {"PSD_global": {"mag": {"details": {"x": {}, "10.0": {}, "49.0": {}, "51.5": {}}}}}
    assert L.other_peaks(psd, [50.0]) == {"mag": [10.0, 51.5]}


# --------------------------------------------------------------------------- amplitude
def test_the_segments_of_a_recording_with_a_remainder_and_pieces_of_one_segment():
    rng = np.random.default_rng(12)
    data = rng.normal(size=(2, 2250))                    # 11 segments of 200 at 100 Hz, and 50 more samples
    data[:, -50:] += 40.0
    win = A.amplitude_windows(raw_of(data), ["C001", "C000"], 2.0)
    assert win.n_windows == 11 and win.names == ["C001", "C000"] and win.seconds == 2.0
    np.testing.assert_allclose(win.whole_std, data[[1, 0]].std(axis=1), rtol=1e-9)
    np.testing.assert_allclose(win.std[:, 10], data[[1, 0], 2000:2200].std(axis=1), rtol=1e-12)
    assert A.picks_of(raw_of(data), []).dtype.kind == "i" and A._window_samples(0.001, 100.0) == 2
    spread = A._Spread(1)
    spread.add(np.array([[1.0]]))
    spread.add(np.array([[3.0]]))
    assert spread.count == 2 and spread.std().tolist() == [1.0]


def test_stuck_runs_at_their_bounds_and_across_pieces():
    assert A._longest_equal_run(np.zeros((1, 5)), 5).dtype == bool
    assert A._longest_equal_run(np.zeros((1, 5)), 5).tolist() == [True]
    assert A._longest_equal_run(np.r_[np.arange(10.0), np.zeros(4)][None, :], 5).tolist() == [False]
    assert A._longest_equal_run(np.r_[np.arange(10.0), np.zeros(5)][None, :], 5).tolist() == [True]
    rng = np.random.default_rng(13)
    # 100 Hz: runs of 5 samples, segments of 200 samples, 5 segments a piece
    data = rng.normal(size=(1, 3000))
    data[0, 1400:1406] = 1.0                              # segment 7, in the second piece
    stuck, level, repeats = A.recorded_windows(raw_of(data), ["C000"], 2.0, 15)
    assert stuck.dtype == bool and np.flatnonzero(stuck[0]).tolist() == [7]
    short, level, repeats = A.recorded_windows(raw_of(data[:, :150]), ["C000"], 2.0, 1)
    assert not short.any() and np.isnan(level).all() and np.isnan(repeats).all()


def test_the_channel_record_exactly():
    std = np.array([1.0, 1.0, 1.0, 1.0, 5.0]) * 1e-13
    win = A.Windows(list("abcde"), np.zeros((5, 0)), np.zeros((5, 0)), std, [112] * 5, 2.0)
    record = A.channel_family_of_type(win, SETTINGS)
    assert record == {"n_channels": 5, "flat": [], "stuck": [], "unusually_variable": [], "percent_flat": 0.0,
                      "percent_unusually_variable": 0.0, "percent": 0.0, "flat_floor": 1e-14,
                      "median_level": 1e-13, "median_std": 1e-13}
    one = A.Windows(["a"], np.ones((1, 1)), np.ones((1, 1)), np.ones(1), [112], 2.0, robust=np.array([[3.0]]))
    assert one.level().tolist() == [3.0]
    nan_recorded = A.Windows(["a"], np.zeros((1, 0)), np.zeros((1, 0)), np.array([1e-16]), [112], 2.0)
    nan_recorded.recorded = np.array([np.nan])
    assert A.channel_family_of_type(nan_recorded, SETTINGS)["flat"] == ["a"]
    empty = A.Windows([], np.zeros((0, 0)), np.zeros((0, 0)), np.zeros(0), [], 2.0)
    assert A.channel_family_of_type(empty, SETTINGS)["median_level"] is None
    csd = A.Windows(["a"], np.zeros((1, 0)), np.zeros((1, 0)), np.ones(1), [999], 2.0)
    assert A.channel_family_of_type(csd, SETTINGS)["flat_floor"] is None
    assert A._percent(1, 3) == 33.3333 and A._percent(0, 0) is None
    assert A.floors_of([112], SETTINGS).dtype == float


def _segments(n_ch=10, n_win=20):
    rng = np.random.default_rng(14)
    scale = np.linspace(1.0, 10.0, n_ch)[:, None]        # channels of different sizes
    std = scale * (1.0 + 0.05 * rng.normal(size=(n_ch, n_win)))
    step = scale * (2.0 + 0.1 * rng.normal(size=(n_ch, n_win)))
    return A.Windows([f"C{k}" for k in range(n_ch)], std, step, std.mean(axis=1), [112] * n_ch, 2.0)


def test_lost_segments_at_their_bounds():
    win = _segments()
    win.std[:5, 3] *= 4.0                                # half of the channels at once: lost
    win.std[:5, 6] /= 1.8                                # below the median by less than 3: kept
    win.step[9, 8] *= 9.5                                # 9.5 times its median step: kept
    win.step[9, 9] *= 30.0                               # a jump on the largest channel
    why = A.lost_segments(win, SETTINGS)
    assert np.flatnonzero(why["variable"]).tolist() == [3] and not why["flat"].any()
    assert np.flatnonzero(why["jump"]).tolist() == [9] and not why["stuck"].any() and why["stuck"].dtype == bool
    assert not A.lost_segments(win, dict(SETTINGS, segment_channel_share=50.5))["variable"].any()
    eight = _segments(n_ch=8)
    eight.std[:4, 2] *= 4.0
    assert np.flatnonzero(A.lost_segments(eight, SETTINGS)["variable"]).tolist() == [2]
    seven = _segments(n_ch=7)
    seven.std[:4, 2] *= 4.0
    assert not A.lost_segments(seven, SETTINGS)["variable"].any()
    single = _segments(n_win=1)
    assert A.lost_segments(single, SETTINGS)["lost"].tolist() == [False]
    zero = _segments()
    zero.std[0] = 0.0
    zero.step[0] = 0.0
    assert not A.lost_segments(zero, SETTINGS)["lost"].any()
    assert A.segment_record_of_type(A.lost_segments(win, SETTINGS), 20) == {
        "n_segments": 20, "percent": 10.0, "percent_jump": 5.0, "percent_stuck": 0.0, "percent_variable": 5.0,
        "percent_flat": 0.0, "lost": [3, 9]}
    assert math.isclose(A.MAD_SCALE, 1.4826) and math.isclose(A.IQR_SCALE, 0.7413)


# --------------------------------------------------------------------------- bounds the mutation runs found
def test_the_last_bounds_of_the_amplitude_pass():
    # One whole segment is enough to judge a channel as recorded.
    data = np.random.default_rng(17).normal(size=(2, 200))
    data[1] = 1.0
    stuck, level, repeats = A.recorded_windows(raw_of(data), ["C000", "C001"], 2.0, 1)
    assert stuck[:, 0].tolist() == [False, True] and repeats[1] == 1.0 and level[1] == 0.0
    # A value exactly k robust standard deviations above the median is not an outlier; just above, it is.
    at = 4.0 + 5.0 * (A.MAD_SCALE * 2.0)
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, at])
    every = np.ones(7, dtype=bool)
    assert not A.robust_outliers(values, 5.0, every).any()
    assert A.robust_outliers(np.r_[values[:-1], np.nextafter(at, np.inf)], 5.0, every).tolist() == [False] * 6 + [True]
    empty = A.Windows([], np.zeros((0, 0)), np.zeros((0, 0)), np.zeros(0), [], 2.0)
    assert A.channel_family_of_type(empty, SETTINGS)["median_std"] is None


def test_the_last_bounds_of_the_line_noise_record():
    assert L._median(np.array([np.nan, np.inf])) is None
    assert L.level_and_extent(np.array([[11.0, 0.0, 0.0]]), 10.0) == (0.0, 33.3333)
    assert L._frequencies_of(None) == [] and L._frequencies_of(["50"]) == []
    lines = L.TypeLines(["a", "b"])
    lines.strongest = [np.array([12.0, 0.0]), np.array([0.0, 0.0])]
    lines.each = [np.array([[12.0], [0.0]]), np.array([[0.0], [0.0]])]
    lines.chpi = [np.array([[1.0], [2.0]]), np.array([[3.0], [40.0]])]
    record = lines.record([50.0], [83.0], 10.0, 50.0)
    assert record["channels_above"] == []            # above in half of its pieces: not more than half
    assert record["pieces_above"] == [0] and record["n_pieces"] == 2
    assert record["frequencies_db"] == {"50": 0.0}
    assert record["chpi_db"] == {"83": 2.5}           # the median over every channel and piece: 1, 2, 3, 40


def test_the_last_bounds_of_the_physiology_pass():
    # A reference at a rate 0.5 Hz off is resampled, and its events stay whole samples.
    got = P.usable_events({"events": np.array([3000]), "sfreq": 1000.5}, 1000.0, 5000, "cardiac")
    assert got.tolist() == [round(3000 * 1000 / 1000.5)] and got.dtype.kind == "i"
    # The mean wave and its times read leniently.
    table = pd.DataFrame({"event_indexes": [10, 20], "mean_rwave": [1.0, "x"], "mean_rwave_time": ["y", 0.5]})
    ref = P.reference_of([QC_derivative(table, "EOGchannel", "df")], "EOG")
    assert ref["mean_wave"].tolist() == [1.0] and ref["mean_wave_times"].tolist() == [0.5]
    steps = np.arange(7.0)
    # Half of a peak of 4 (2), not a quarter of 1 over it.
    assert P.half_height_width(np.array([0.0, 0.0, 1.0, 4.0, 1.0, 0.0, 0.0]), steps) == 1.0
    # Up to the first sample, never past it; up to the last.
    assert P.half_height_width(np.array([4.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0]), steps) == 2.0
    assert P.half_height_width(np.array([5.0, 5.0, 0.0, 0.0, 0.0, 0.0, 5.0]), steps) == 2.0
    assert P.half_height_width(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 4.0]), steps) == 2.0


def test_the_last_bounds_of_the_timeline():
    sfreq = 300.0
    scores = np.zeros(3001, dtype=object)
    scores[300:400] = 9.0
    scores[500:600] = 9.0                   # 0.333 s after the first: longer than the default 0.2 s
    scores[3000] = "x"
    table = pd.DataFrame({"data_times": np.arange(3001) / sfreq, "scores_muscle": scores})
    record = T.muscle_family([QC_derivative(table, "Muscle", "df")], {"threshold_muscle": [5.0]})
    assert record["intervals_s"] == [[1.0, 1.333], [1.667, 2.0]]
    head = {"percent_time_above_displacement": 1.0, "displacement_threshold_mm": 5.6}
    table = pd.DataFrame({"t": [0.0, "x", 2.0], "displacement": [6.0, 1.0, "y"]})
    found = T.head_family(head, [QC_derivative(table, "HeadMotion", "df")])
    assert found["displacement_threshold_mm"] == 5.6 and found["intervals_s"] == [[0.0, 1.0]]
