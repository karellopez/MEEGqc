"""GQI 2's family measures, part by part, against numpy and MNE computed
apart (meg_qc.calculation.gqi2: amplitude, line_noise, physiology,
timeline): the segments' and the whole recording's STD, stuck stretches,
flat and unusually variable channels, lost segments and why, a line's dB
above its background, the share of variance an artifact explains and its
debiasing, muscle time, head motion, the usable time and channels."""
from __future__ import annotations

import mne
import numpy as np
import pandas as pd
import pytest

from meg_qc.calculation.gqi2 import amplitude as A
from meg_qc.calculation.gqi2 import line_noise as L
from meg_qc.calculation.gqi2 import physiology as P
from meg_qc.calculation.gqi2 import timeline as T
from meg_qc.calculation.gqi2.definitions import MEASURE_SETTINGS, STUCK_MIN_SECONDS
from meg_qc.calculation.objects import QC_derivative

SETTINGS = dict(MEASURE_SETTINGS)


def raw_of(data, sfreq=250.0, kinds="mag", names=None):
    names = names or [f"C{k:03d}" for k in range(len(data))]
    info = mne.create_info(names, sfreq, kinds)
    return mne.io.RawArray(np.asarray(data, dtype=float), info, verbose=False)


# --------------------------------------------------------------------------- amplitude
def test_the_segments_and_the_whole_recording_std_equal_numpy_s():
    rng = np.random.default_rng(0)
    data = 1e-12 * rng.normal(size=(4, 2600)) + 3e-9            # an offset far above the signal
    data[1] *= 5
    raw = raw_of(data, sfreq=100.0)
    win = A.amplitude_windows(raw, raw.ch_names, 2.0)
    assert win.n_windows == 13 and win.std.shape == (4, 13)    # 2600 samples, 200 a segment
    expected = data[:, :2600].reshape(4, 13, 200).std(axis=2)
    np.testing.assert_allclose(win.std, expected, rtol=1e-9)
    np.testing.assert_allclose(win.step, np.abs(np.diff(data.reshape(4, 13, 200), axis=2)).max(axis=2), rtol=1e-12)
    np.testing.assert_allclose(win.whole_std, data.std(axis=1), rtol=1e-6)
    assert win.units == [112] * 4 and win.names == raw.ch_names
    # Shorter than a segment: no segment, the STD still of every sample.
    short = A.amplitude_windows(raw_of(data[:, :150], sfreq=100.0), raw.ch_names, 2.0)
    assert short.n_windows == 0 and short.std.shape == (4, 0)
    np.testing.assert_allclose(short.whole_std, data[:, :150].std(axis=1), rtol=1e-6)


def test_a_run_of_identical_samples_is_a_stuck_segment_and_noise_never_is():
    rng = np.random.default_rng(1)
    sfreq = 200.0
    data = rng.normal(size=(3, 2000))
    run = int(np.ceil(STUCK_MIN_SECONDS * sfreq))      # 10 samples at 200 Hz
    data[0, 450:450 + run] = data[0, 449]              # stuck in segment 1 (400-800)
    data[2, 1210:1210 + run - 2] = 0.0                 # one sample too short
    raw = raw_of(data, sfreq=sfreq)
    stuck, recorded, repeats = A.recorded_windows(raw, ["C000", "C001", "C002", "absent"], 2.0, 5)
    assert stuck.shape == (4, 5)
    assert stuck[0].tolist() == [False, True, False, False, False]
    assert not stuck[1:].any()
    # Each channel's robust amplitude as recorded: the median segment's 0.7413 * IQR (none for an absent channel).
    q25, q75 = np.percentile(data.reshape(3, 5, 400), [25, 75], axis=2)
    np.testing.assert_allclose(recorded[:3], np.median(0.7413 * (q75 - q25), axis=1), rtol=1e-12)
    assert np.isnan(recorded[3])
    # The share of samples repeating the one before: channel 0 holds sample 449 for 10 more, channel 2 run - 3.
    np.testing.assert_allclose(repeats[:3], [10 / (5 * 399), 0.0, (run - 3) / (5 * 399)])
    assert np.isnan(repeats[3])
    nothing, level, none = A.recorded_windows(raw, ["absent"], 2.0, 5)
    assert nothing.shape == (1, 5) and np.isnan(level).all() and np.isnan(none).all()
    assert A._longest_equal_run(np.zeros((2, 3)), 5).tolist() == [False, False]


def test_a_dead_electrode_is_flat_as_recorded_and_a_channel_stuck_most_of_the_time_too():
    """Under an average reference a dead electrode carries minus the others'
    mean, far above the floor: it is judged as recorded. A channel that
    repeats its previous sample more than half of the time does not record."""
    names = [f"E{k}" for k in range(10)]
    level = np.full(10, 1e-5)
    win = A.Windows(names, np.ones((10, 4)), np.ones((10, 4)), level, [107] * 10, 2.0, robust=np.full((10, 4), 1e-5))
    win.recorded = np.r_[0.0, np.full(9, 1e-5)]
    win.repeats = np.zeros(10)
    win.repeats[3] = 0.8                                    # repeats its samples most of the time
    win.repeats[4] = 0.5                                    # half of the time: still recording
    record = A.channel_family_of_type(win, SETTINGS)
    assert record["flat"] == ["E0", "E3"] and record["stuck"] == ["E3"] and record["unusually_variable"] == []
    win.recorded = np.full(10, np.nan)                      # not known as recorded: as analyzed
    assert A.channel_family_of_type(win, SETTINGS)["flat"] == ["E3"]


def test_flat_channels_are_below_their_unit_s_floor_and_outliers_are_robust():
    names = [f"M{k}" for k in range(10)]
    std = np.array([1.0, 1.1, 0.9, 1.05, 0.95, 1.0, 1.02, 8.0, 0.001, 1.0]) * 1e-13
    win = A.Windows(names, np.zeros((10, 0)), np.zeros((10, 0)), std, [112] * 10, 2.0)
    record = A.channel_family_of_type(win, SETTINGS)
    assert record["flat"] == ["M8"] and record["unusually_variable"] == ["M7"]
    assert record["percent_flat"] == 10.0 and record["percent_unusually_variable"] == 10.0 and record["percent"] == 20.0
    assert win.good.tolist() == [True] * 7 + [False, False, True] and record["flat_floor"] == 1e-14
    # A gradient (T/m) below 1e-12 is flat, a field of 5e-13 T is not; a Laplacian has no floor.
    floors = A.floors_of([201, 112, 107, 999], SETTINGS)
    assert floors[:3].tolist() == [1e-12, 1e-14, 1e-7] and np.isnan(floors[3])
    csd = A.Windows(["a", "b"], np.zeros((2, 0)), np.zeros((2, 0)), np.zeros(2), [999, 999], 2.0)
    assert A.channel_family_of_type(csd, SETTINGS)["flat"] == []
    # No spread: no outlier.
    assert not A.robust_outliers(np.ones(5), 5.0, np.ones(5, dtype=bool)).any()
    assert not A.robust_outliers(np.ones(5), 5.0, np.zeros(5, dtype=bool)).any()


def _windows(n_ch=10, n_win=20, seed=2):
    rng = np.random.default_rng(seed)
    std = 1.0 + 0.05 * rng.normal(size=(n_ch, n_win))
    step = 2.0 + 0.1 * rng.normal(size=(n_ch, n_win))
    return A.Windows([f"C{k}" for k in range(n_ch)], std, step, std.mean(axis=1), [112] * n_ch, 2.0)


def test_a_segment_is_lost_to_a_jump_a_stuck_channel_or_many_channels_at_once():
    win = _windows()
    win.step[3, 4] = 50.0                         # one channel jumps in segment 4
    win.std[:6, 7] *= 4.0                         # 6 of 10 unusually variable in segment 7
    win.std[:4, 9] *= 4.0                         # only 4 of 10 in segment 9: kept
    win.std[:5, 12] /= 4.0                        # half of them flat in segment 12
    win.stuck = np.zeros((10, 20), dtype=bool)
    win.stuck[8, 15] = True
    why = A.lost_segments(win, SETTINGS)
    assert np.flatnonzero(why["jump"]).tolist() == [4]
    assert np.flatnonzero(why["variable"]).tolist() == [7]
    assert np.flatnonzero(why["flat"]).tolist() == [12]
    assert np.flatnonzero(why["stuck"]).tolist() == [15]
    assert np.flatnonzero(why["lost"]).tolist() == [4, 7, 12, 15]
    record = A.segment_record_of_type(why, 20)
    assert record["percent"] == 20.0 and record["percent_jump"] == 5.0 and record["lost"] == [4, 7, 12, 15]
    # A broken channel is judged by the Channels family, not here.
    win.good = np.array([True] * 8 + [False, True])
    assert np.flatnonzero(A.lost_segments(win, SETTINGS)["lost"]).tolist() == [4, 7, 12]
    win.good = np.zeros(10, dtype=bool)
    assert A.lost_segments(win, SETTINGS) is None
    assert A.segment_record_of_type(None, 20) == {"n_segments": 20, "percent": None}


# --------------------------------------------------------------------------- line noise
def _pink(rng, n, sfreq):
    spectrum = np.fft.rfft(rng.normal(size=n))
    freqs = np.fft.rfftfreq(n, 1.0 / sfreq)
    spectrum[1:] /= np.sqrt(freqs[1:])
    return np.fft.irfft(spectrum, n)


def test_a_line_stands_as_many_db_above_its_background_as_welch_says():
    rng = np.random.default_rng(3)
    sfreq, seconds = 500.0, 40.0
    t = np.arange(int(sfreq * seconds)) / sfreq
    noise = np.vstack([_pink(rng, t.size, sfreq) for _ in range(3)])
    data = noise.copy()
    data[1] += 0.2 * np.sin(2 * np.pi * 50.0 * t)
    data[2] += 0.05 * np.sin(2 * np.pi * 50.0 * t) + 0.05 * np.sin(2 * np.pi * 100.0 * t)
    raw = raw_of(data, sfreq=sfreq)
    measured = L.targets(50.0, (), 140.0)
    assert measured == [50.0, 100.0]
    lines = L.TypeLines(raw.ch_names)
    pieces = list(L.piece_spectra(raw, raw.ch_names, 10.0, 140.0))
    assert len(pieces) == 4
    for freqs, power in pieces:
        lines.add(freqs, power, measured, [])
    rec = lines.record(measured, [], 10.0, 50.0)
    # The oracle: the same Welch spectrum by scipy, its 50 Hz bin over a log-log line through its flanks.
    from scipy.signal import welch
    f, p = welch(data[1, :5000], fs=sfreq, window="hann", nperseg=1000, noverlap=500)
    flank = ((np.abs(f - 50) >= 2) & (np.abs(f - 50) <= 5))
    fit = np.polyfit(np.log10(f[flank]), np.log10(p[flank]), 1)
    oracle = 10 * np.log10(p[np.abs(f - 50) <= 0.5].max() / 10 ** np.polyval(fit, np.log10(50.0)))
    assert lines.each[0][1, 0] == pytest.approx(oracle, rel=1e-9)
    assert rec["n_pieces"] == 4 and lines.each[0][1, 0] > 20
    assert rec["frequencies_db"]["50"] == pytest.approx(np.median(np.stack(lines.each, axis=2)[:, 0, :]), abs=1e-3)
    # Two of the three channels above in every piece: every piece is above on most channels.
    assert rec["channels_above"] == ["C001", "C002"] and rec["pieces_above"] == [0, 1, 2, 3]
    assert rec["extent_percent"] == pytest.approx(100 * 8 / 12)
    assert abs(lines.each[0][0, 0]) < 6                # no line on channel 0: about 0 dB


def test_the_frequencies_measured_and_where_the_line_frequency_comes_from():
    assert L.targets(60.0, (16.7,), 140.0) == [16.7, 60.0, 120.0]
    assert L.targets(50.0, (), 140.0, guards=(100.5,)) == [50.0]
    assert L.targets(None, (), 140.0) == [] and L.targets(50.0, (3.0,), 140.0) == [50.0, 100.0]
    assert L.line_frequency(50.0, 60.0, {}) == (50.0, "the PSD measure")
    assert L.line_frequency(None, 60.0, {}) == (60.0, "the recording")
    rng = np.random.default_rng(4)
    t = np.arange(20000) / 500.0
    data = np.vstack([_pink(rng, t.size, 500.0) + 0.3 * np.sin(2 * np.pi * 60 * t) for _ in range(3)])
    first = next(L.piece_spectra(raw_of(data, 500.0), ["C000", "C001", "C002"], 10.0, 140.0))
    assert L.line_frequency(None, None, {"mag": first}) == (60.0, "the peak of the median spectrum")
    flat = next(L.piece_spectra(raw_of(data - 0.3 * np.sin(2 * np.pi * 60 * t), 500.0), ["C000"], 10.0, 140.0))
    assert L.line_frequency(None, None, {"mag": flat}) == (None, "")
    psd = {"PSD_global": {"mag": {"details": {"10.0": {}, "50.0": {}, "x": {}}}, "grad": None, "eeg": "n/a"}}
    assert L.other_peaks(psd, [50.0]) == {"mag": [10.0]} and L.other_peaks(None, []) == {}
    # A recording shorter than a piece: one piece when it holds two of Welch's windows.
    assert len(list(L.piece_spectra(raw_of(data[:, :2000], 500.0), ["C000"], 10.0, 140.0))) == 1
    assert list(L.piece_spectra(raw_of(data[:, :900], 500.0), ["C000"], 10.0, 140.0)) == []
    assert L.TypeLines(["a"]).record([50.0], [], 10.0, 50.0) == {"level_db": None, "extent_percent": None}
    freqs = np.arange(0, 4, 0.5)                     # two flank bins only: no background
    assert L._background(freqs, np.ones((1, freqs.size)), 1.0, ()) is None
    assert np.isnan(L.db_above_background(freqs, np.ones((1, freqs.size)), [1.0], ())).all()


# --------------------------------------------------------------------------- physiology
def _artifact_case(share_target=0.25, sfreq=250.0, seconds=120.0, seed=5):
    """Noise plus a known artifact at known events, band-limited like the cardiac band."""
    rng = np.random.default_rng(seed)
    n = int(sfreq * seconds)
    events = np.arange(int(0.5 * sfreq), n - int(0.5 * sfreq), int(0.9 * sfreq))
    template = np.sin(2 * np.pi * 15 * np.arange(-50, 100) / sfreq) * np.hanning(150)
    art = np.zeros(n)
    for e in events:
        art[e - 50:e + 100] += template
    noise = rng.normal(size=(2, n))
    noise = mne.filter.filter_data(noise, sfreq, 5.0, 35.0, method="iir", verbose=False)
    art = mne.filter.filter_data(art, sfreq, 5.0, 35.0, method="iir", verbose=False)
    scale = np.sqrt(share_target / (1 - share_target) * np.sum(noise[0] ** 2) / np.sum(art ** 2))
    return np.vstack([noise[0] + scale * art, noise[1]]), events, sfreq


def test_the_share_of_variance_an_artifact_explains_and_noise_debiased_to_about_zero():
    data, events, sfreq = _artifact_case(0.25)
    shares = P.explained_shares(data, events, sfreq, (-0.2, 0.4))
    assert shares[0] == pytest.approx(0.25, abs=0.03)
    assert abs(shares[1]) < 0.01
    # Without debiasing, noise alone explains about window / interval of itself.
    before, after = 50, 100
    raw_share = P._share(data[1:] - data[1:].mean(), events[(events >= 50) & (events + 100 <= data.shape[1])],
                         before, after)[0]
    # An average of N windows of noise holds about window / length of its energy (here a narrow band's).
    assert 0 < raw_share < 0.01 and abs(shares[1]) < raw_share
    np.testing.assert_array_equal(P.random_times(5, 10, 10, 100, 0), P.random_times(5, 10, 10, 100, 0))


def test_a_channel_s_share_in_percent_from_its_raw_band_passed_a_few_rows_at_a_time():
    data, events, sfreq = _artifact_case(0.3, seed=6)
    raw = raw_of(np.vstack([data] * 9), sfreq=sfreq)          # 18 channels: two blocks of rows
    shares = P.type_shares(raw, raw.ch_names, events, "cardiac")
    assert shares.shape == (18,) and shares[0] == pytest.approx(30, abs=4) and abs(shares[1]) < 1.5
    assert shares[16] == pytest.approx(shares[0], abs=1e-6)
    assert P.type_shares(raw, [], events, "cardiac").size == 0


def test_the_reference_the_metric_used_its_events_and_where_it_came_from():
    df = pd.DataFrame({"ECG063": [0.1, 0.2, 0.3, 0.4], "event_indexes": [100, 300, None, None],
                       "fs": [250.0, None, None, None], "signal_source": ["megnet", None, None, None],
                       "mean_rwave": [0.0, 1.0, 0.0, None], "mean_rwave_time": [-0.1, 0.0, 0.1, None]})
    derivs = [QC_derivative(df, "ECGchannelmegnet", "df"), QC_derivative(df, "ECGchannel", "df")]
    ref = P.reference_of(derivs, "ECG")
    assert ref["events"].tolist() == [100, 300] and ref["sfreq"] == 250.0 and ref["source"] == "megnet"
    assert P.is_synthetic(ref["source"]) and not P.is_synthetic("recorded") and not P.is_synthetic("none")
    assert P.is_synthetic("mne_reconstructed")
    assert P.reference_of(derivs[:1], "ECG") is None and P.reference_of(None, "EOG") is None
    # At 500 Hz the events are at 200 and 600, a window 100 samples before and 200 after each.
    assert P.usable_events(ref, 500.0, 1000, "cardiac").tolist() == [200, 600]
    assert P.usable_events(ref, 500.0, 700, "cardiac").tolist() == [200]
    assert P.usable_events(ref, 250.0, 1000, "cardiac").tolist() == [100, 300]
    assert P.usable_events(None, 250.0, 100, "ocular").size == 0
    assert not P.enough(np.arange(4)) and P.enough(np.arange(5))


def test_a_blink_s_width_at_half_height_and_the_time_in_blinks():
    times = np.round(np.arange(-0.2, 0.401, 0.01), 3)
    wave = np.exp(-0.5 * (times / 0.05) ** 2)                 # FWHM 2.355 * 0.05
    width = P.half_height_width(wave, times)
    assert width == pytest.approx(2.3548 * 0.05, abs=0.011)
    ref = {"mean_wave": wave, "mean_wave_times": times}
    assert P.blink_time_percent(ref, 30, 120.0) == pytest.approx(100 * 30 * width / 120.0)
    assert P.blink_time_percent(ref, 10_000, 120.0) == 100.0
    assert P.blink_time_percent(None, 3, 120.0) is None and P.blink_time_percent(ref, 3, 0.0) is None
    assert P.half_height_width(np.zeros(2), np.zeros(2)) is None
    assert P.blink_time_percent({"mean_wave": np.zeros(1), "mean_wave_times": np.zeros(1)}, 3, 60.0) is None
    value, types = P.family_of_types({"mag": np.array([1.0, 3.0, np.nan]), "grad": np.array([5.0, 7.0]),
                                      "eeg": np.array([np.nan])})
    assert value == 4.0 and types["mag"]["percent"] == 2.0 and types["eeg"]["percent"] is None


# --------------------------------------------------------------------------- muscle, head, usable
def test_muscle_time_fills_the_short_gaps_as_mne_s_annotations_do():
    mask = np.array([0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 1], dtype=bool)
    assert T.fill_short_gaps(mask, 3).astype(int).tolist() == [0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1]
    assert T.fill_short_gaps(np.array([0, 1, 0], dtype=bool), 5).tolist() == [False, True, False]
    sfreq = 100.0
    scores = np.zeros(1000)
    scores[100:150] = 9.0
    scores[160:200] = 9.0                        # a 0.1 s gap, shorter than 0.2 s: filled
    table = pd.DataFrame({"data_times": np.arange(1000) / sfreq, "scores_muscle": scores})
    record = T.muscle_family([QC_derivative(table, "Muscle", "df")],
                             {"threshold_muscle": [5.0], "min_length_good": 0.2})
    assert record["value"] == 10.0 and record["seconds"] == 1.0 and record["intervals_s"] == [[1.0, 2.0]]
    assert T.muscle_family([], {"threshold_muscle": [5.0]}) == {"value": None}
    short = pd.DataFrame({"data_times": [0.0], "scores_muscle": [1.0]})
    assert T.muscle_mask([QC_derivative(short, "Muscle", "df")], 5.0, 0.2) is None


def test_head_motion_from_the_head_metric_and_the_usable_time_and_channels():
    head = {"percent_time_above_displacement": 25.0, "max_displacement_mm": 7.5, "fd_mean_mm": 0.1,
            "displacement_threshold_mm": 5.0, "coverage_percent": 100.0, "source": "cHPI"}
    table = pd.DataFrame({"t": [0.0, 1.0, 2.0, 3.0], "displacement": [0.0, 2.0, 6.0, 4.0]})
    record = T.head_family(head, [QC_derivative(table, "HeadMotion", "df")])
    assert record["value"] == 25.0 and record["intervals_s"] == [[2.0, 3.0]] and record["source"] == "cHPI"
    assert T.head_family({"skipped": True, "reason": "no coils"}, [])["why"] == "no coils"
    assert T.head_family(head, [])["intervals_s"] == []
    assert T.usable_time(10.0, [[[0.0, 2.0]], [[1.0, 3.0], [9.0, 10.0]]]) == 60.0
    assert T.usable_time(0.0, []) is None
    assert T.usable_channels(10, ["a", "b", "a"]) == 80.0 and T.usable_channels(0, []) is None


def test_a_channel_s_level_is_its_robust_amplitude_and_blinks_do_not_raise_it():
    """PREP's robust amplitude (0.7413 times the interquartile range), per
    segment, its median over them: a channel with large blinks in some
    segments keeps its level; a broken one is broken in every segment."""
    rng = np.random.default_rng(7)
    sfreq = 100.0
    data = rng.normal(size=(10, 4000)) * 1e-13
    blinks = np.zeros(4000)
    for start in range(150, 4000, 400):                       # a blink every 4 s
        blinks[start:start + 20] = 30e-13
    data[0] += blinks
    data[1] *= 8.0                                            # broken: eight times the noise throughout
    win = A.amplitude_windows(raw_of(data, sfreq=sfreq), [f"C{k:03d}" for k in range(10)], 2.0)
    q25, q75 = np.percentile(data.reshape(10, 20, 200), [25, 75], axis=2)
    np.testing.assert_allclose(win.robust, 0.7413 * (q75 - q25), rtol=1e-12)
    np.testing.assert_allclose(win.level(), np.median(0.7413 * (q75 - q25), axis=1), rtol=1e-12)
    assert win.whole_std[0] > 2 * np.median(win.whole_std)    # blinks raise the STD of the whole recording
    record = A.channel_family_of_type(win, SETTINGS)
    assert record["unusually_variable"] == ["C001"] and record["flat"] == []
    assert record["median_level"] == pytest.approx(np.median(win.level()))
    # Without a whole segment, the level is the whole recording's STD.
    assert A.Windows(["a"], np.zeros((1, 0)), np.zeros((1, 0)), np.ones(1), [112], 2.0).level().tolist() == [1.0]


def test_nothing_read_leaves_the_spread_empty_and_no_finite_line_has_no_level():
    spread = A._Spread(2)
    spread.add(np.zeros((2, 0)))
    assert spread.count == 0 and np.isnan(spread.std()).all()
    assert L.level_and_extent(np.array([np.nan, np.inf]), 10.0) == (None, None)
    assert L.level_and_extent(np.array([5.0, 15.0, np.nan]), 10.0) == (10.0, 50.0)
