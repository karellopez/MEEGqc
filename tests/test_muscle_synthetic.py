"""Muscle on synthetic recordings (no data needed): bursts of 125 Hz activity
of known times are found; the power line is notched first, the channel type
analyzed is said, and an EEG recording is analyzed in its own band."""
from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
import warnings
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest
from scipy.fft import next_fast_len
from scipy.signal import hilbert
from scipy.stats import zscore

from meg_qc.calculation.metrics import muscle_meg_qc as muscle
from meg_qc.outputs import Analysis, recording_from_raw

_spec = importlib.util.spec_from_file_location("synthetic_meeg", Path(__file__).parent / "fixtures" / "synthetic_meeg.py")
synth = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(synth)

BURSTS = (10.0, 30.0)


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    """The metric waits 3 s before reading its filtered copy: not here."""
    monkeypatch.setattr(muscle.time, "sleep", lambda seconds: None)


def _setup(tmp_path, **kw):
    folder = tmp_path / "ds" / "sub-01" / "meg"
    path = synth.recording(str(folder / "sub-01_task-rest_meg.fif"), seconds=40.0, with_muscle=True, line=50.0, **kw)
    analysis = Analysis(root=tmp_path / "out" / "MEEGqc", source=tmp_path / "out" / "MEEGqc", dataset=tmp_path / "ds")
    settings, internal = synth.settings()
    channels, _lobes = synth.prepared(path)
    return path, analysis, recording_from_raw(path), settings, internal, channels


def _run(path, analysis, recording, settings, internal, channels, chosen, noisy=None, **kw):
    with contextlib.redirect_stdout(io.StringIO()) as said:
        out = muscle.MUSCLE_meg_qc(copy.deepcopy(settings["Muscle"]), settings["PSD"], internal["PSD"], channels, path,
                                   noisy, list(chosen), analysis, recording, **kw)
    return out, said.getvalue()


def test_the_bursts_are_found_on_the_magnetometers_after_the_mains_are_notched(tmp_path):
    path, analysis, recording, settings, internal, channels = _setup(tmp_path)
    with warnings.catch_warnings():
        # pandas warned that a table made of sequences of unequal lengths will raise in pandas 4 (C2.3).
        warnings.filterwarnings("error", message=".*mismatched lengths.*")
        (derivs, simple, text, scores), said = _run(path, analysis, recording, settings, internal, channels,
                                                   ["mag", "grad"], noisy={"mag": np.array([50.0]), "grad": []})
    assert "performed on magnetometers" in text and "110-140 Hz band" in text
    assert "Notch filtering at:  [50]  Hz" in said
    events = simple["zscore_thresholds"]
    assert simple["muscle_calculated_using"] == "mag" and events["number_muscle_events"] == len(BURSTS)
    times = sorted(events["Details"]["muscle_event_times"])
    assert all(abs(t - b) < 0.6 for t, b in zip(times, BURSTS))
    assert all(z > settings["Muscle"]["threshold_muscle"][0] for z in events["Details"]["muscle_event_zscore"])
    table = derivs[0].content
    # The table's times and scores are the recording's samples, the 3 s attached at each end cut off both
    # alike: one row per score, the recording's times (C2.3: the times kept one more, the first sample of
    # the attached end, its score empty).
    assert derivs[0].name == "Muscle" and len(table) == len(scores) == 40 * 500
    np.testing.assert_array_equal(table["data_times"].to_numpy(dtype=float), np.arange(40 * 500) / 500.0)
    np.testing.assert_array_equal(table["scores_muscle"].to_numpy(dtype=float), scores)
    # The table is written with its row numbers as its first column, as always (the writer leaves them out of a
    # table whose index is a plain range), and its short columns padded with NaN.
    assert type(table.index) is not pd.RangeIndex and table.index.tolist() == list(range(40 * 500))
    assert table["ch_type"].iloc[0] == "mag" and np.isnan(table["ch_type"].iloc[1])
    assert not list((tmp_path / "out").rglob("*MUSCLE_FILTERED*.fif"))


def test_gradiometers_alone_and_the_noise_found_here(tmp_path):
    path, analysis, recording, settings, internal, channels = _setup(tmp_path)
    (derivs, simple, text, _scores), said = _run(path, analysis, recording, settings, internal, channels, ["grad"])
    assert "performed on gradiometers" in text and simple["muscle_calculated_using"] == "grad"
    assert "Noisy frequencies found in data at (HZ)" in said and simple["zscore_thresholds"]["number_muscle_events"] >= 1


def test_an_eeg_recording_is_analyzed_in_its_own_band(tmp_path):
    path, analysis, recording, settings, internal, channels = _setup(tmp_path, meg=False)
    (derivs, simple, text, _scores), _said = _run(path, analysis, recording, settings, internal, channels, ["eeg"],
                                                  noisy={"eeg": []})
    assert "EEG muscle artifacts are detected in the 20-100 Hz band" in text and "20-100 Hz band" in text
    assert simple["muscle_calculated_using"] == "eeg"


def test_without_a_channel_type_to_analyze_the_metric_is_skipped(tmp_path):
    path, analysis, recording, settings, internal, channels = _setup(tmp_path)
    (derivs, simple, text, scores), _said = _run(path, analysis, recording, settings, internal, channels, [],
                                                 noisy={})
    # C5.1: it said "No magnetometers, gradiometers or EEG channels found in data. Artifact detection skipped.",
    # untrue of a recording with channels of types [GENERAL] ch_types does not name.
    assert text == "Muscle artifacts not measured: the recording has none of the channel types [GENERAL] ch_types names."
    assert (derivs, scores) == ([], None) and simple == {"description": text}


def test_without_the_dummy_data_the_scores_keep_their_length(tmp_path):
    path, analysis, recording, settings, internal, channels = _setup(tmp_path)
    (derivs, simple, _text, scores), _said = _run(path, analysis, recording, settings, internal, channels, ["mag"],
                                                  noisy={"mag": []}, attach_dummy=False, cut_dummy=False)
    assert len(scores) == 40 * 500


def test_a_low_sampling_rate_clamps_the_muscle_band(tmp_path):
    folder = tmp_path / "ds" / "sub-01" / "meg"
    path = synth.recording(str(folder / "sub-01_task-rest_meg.fif"), seconds=20.0, sfreq=250.0)
    analysis = Analysis(root=tmp_path / "out" / "MEEGqc", source=tmp_path / "out" / "MEEGqc", dataset=tmp_path / "ds")
    settings, internal = synth.settings()
    channels, _lobes = synth.prepared(path)
    (_d, _s, text, _scores), said = _run(path, analysis, recording_from_raw(path), settings, internal, channels,
                                         ["mag"], noisy={"mag": []})
    assert "Muscle fmax clamped from 140.0 Hz to 124.0 Hz" in said and "110-124 Hz band" in text


@pytest.mark.parametrize("noisy, sfreq, kept", [
    ({"mag": [50.0, 123.0]}, 1000.0, [50]),            # 100 Hz is outside 110-140: no harmonic added
    ({"mag": [60.0], "grad": [60.04]}, 1000.0, [60, 120]),  # 120 Hz, inside: added
    ({"mag": [60.0]}, 200.0, [60]),                       # 120 Hz is above Nyquist less 1
    ({"mag": [17.0]}, 1000.0, []),
])
def test_the_power_line_and_its_harmonics_in_the_muscle_band_are_notched(noisy, sfreq, kept, capsys):
    # 9 s: the shortest signal the metric gives the notch (3 s of recording with 3 s mirrored at each end);
    # MNE's notch is 6.6 s long.
    raw = mne.io.RawArray(np.random.default_rng(0).normal(size=(1, int(sfreq * 9))),
                          mne.create_info(["MEG0111"], sfreq, ["mag"]), verbose=False)
    muscle.filter_noise_before_muscle_detection(raw, {k: np.asarray(v) for k, v in noisy.items()}, [110, 140])
    out = capsys.readouterr().out
    if kept:
        assert f"Notch filtering at:  {kept}  Hz" in out
    else:
        assert "No powerline noise found in data" in out
    assert muscle._powerline_in_muscle_range({"mag": np.array([50.0])}, [90, 140]) == [50, 100]


# ── the attached ends filtered with the recording (C2.4) ────────────────────

def test_the_attached_ends_and_the_recording_are_one_signal_its_own_marks_kept(capsys):
    """MNE's concatenation marks each join as an edge, where its filters stop
    and start again: each 3 s end was filtered on its own, the notch (6.6 s)
    longer than its 1,500 samples. The joins' marks are removed, a mark of
    the recording's own is kept, and each end is the recording's mirror
    image, exactly the samples cut off again."""
    sfreq, n = 500.0, 1500
    data = np.random.default_rng(1).normal(size=(2, 10_000))
    raw = mne.io.RawArray(data, mne.create_info(["MEG0111", "MEG0121"], sfreq, ["mag", "mag"]), first_samp=250,
                          verbose=False)
    # 4 s and 8 s into the data: a mark of its own and a boundary of its own (a join of the recording's own pieces)
    raw.set_annotations(mne.Annotations([4.0, 8.0], [0.5, 0.0], ["BAD_own", "BAD boundary"]))
    padded = muscle.attach_dummy_data(raw.copy(), 3)
    assert padded.n_times == 10_000 + 2 * n
    np.testing.assert_array_equal(padded.get_data()[:, :n], data[:, :n][:, ::-1])
    np.testing.assert_array_equal(padded.get_data()[:, -n:], data[:, -n:][:, ::-1])
    np.testing.assert_array_equal(padded.get_data()[:, n:-n], data)
    assert [(a["description"], round(a["onset"] - padded.first_time, 6)) for a in padded.annotations] == \
        [("BAD_own", 7.0), ("BAD boundary", 11.0)]
    capsys.readouterr()
    with mne.utils.use_log_level("INFO"), warnings.catch_warnings():
        warnings.simplefilter("error")
        padded.notch_filter([50.0])
    assert "Filtering raw data in 1 contiguous segment" in capsys.readouterr().out


@pytest.mark.parametrize("first_samp, dated", [(0, False), (12_345, False), (250, True)])
def test_a_mark_within_an_end_lies_on_the_mirror_image_of_what_it_marks(first_samp, dated):
    """A mark of the recording within its first or last 3 s is copied into
    the attached end (the crop keeps it): it lies there on the mirror image
    of the samples it marks, so MNE's ``reject_by_annotation`` leaves out of
    the z-score the mirror of what it leaves out of the recording (C3.10).
    Before, the copy stayed where it was in the end, beside them."""
    sfreq, n = 500.0, 1500
    data = np.random.default_rng(2).normal(size=(1, 10_000))
    raw = mne.io.RawArray(data, mne.create_info(["MEG0111"], sfreq, ["mag"]), first_samp=first_samp, verbose=False)
    if dated:
        raw.set_meas_date(1_700_000_000.0)
    # within the first 3 s, across its end, within the last 3 s, and one between them (not copied)
    # MNE reads onsets from the measurement's start when the recording has a date, else from its first sample.
    raw.set_annotations(mne.Annotations(np.array([0.5, 2.6, 17.2, 9.0]) + (raw.first_time if dated else 0.0),
                                        [0.4, 0.8, 1.1, 0.3],
                                        ["BAD_a", "BAD_b", "BAD_c", "BAD_d"],
                                        orig_time=raw.info["meas_date"]))
    kept = raw.get_data(reject_by_annotation="NaN")[0]
    padded = muscle.attach_dummy_data(raw.copy(), 3)
    marked = np.isnan(padded.get_data(reject_by_annotation="NaN")[0])
    own = np.isnan(kept)
    np.testing.assert_array_equal(marked[n:-n], own)
    np.testing.assert_array_equal(marked[:n], own[:n][::-1])
    np.testing.assert_array_equal(marked[-n:], own[-n:][::-1])
    assert marked[:n].sum() > 0 and marked[-n:].sum() > 0
    assert sorted(a["description"] for a in padded.annotations) == ["BAD_a", "BAD_a", "BAD_b", "BAD_b", "BAD_c",
                                                                    "BAD_c", "BAD_d"]


def test_a_mark_mirrored_into_an_end_keeps_its_channels_and_extras():
    raw = mne.io.RawArray(np.zeros((2, 5000)), mne.create_info(["MEG0111", "MEG0121"], 500.0, ["mag", "mag"]),
                          verbose=False)
    raw.set_annotations(mne.Annotations([0.5], [0.4], ["BAD_one"], ch_names=[("MEG0121",)],
                                        extras=[{"rater": "R1"}]))
    marks = muscle.attach_dummy_data(raw.copy(), 3).annotations
    assert [(round(a["onset"], 3), a["ch_names"], a["extras"]) for a in marks] == [
        (2.1, ("MEG0121",), {"rater": "R1"}), (3.5, ("MEG0121",), {"rater": "R1"})]


def test_the_scores_are_those_of_the_recording_filtered_as_one_signal_with_its_mirrored_ends(tmp_path):
    """The muscle z-scores against MNE's filters on the mirror-padded
    recording as one array (numpy padding, mne.filter, scipy's z-score): the
    same values. Filtered piece by piece (C2.4) they differed most at the
    recording's ends."""
    path, analysis, recording, settings, internal, channels = _setup(tmp_path)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*longer than the signal.*")
        (_d, _s, _t, scores), _said = _run(path, analysis, recording, settings, internal, channels, ["mag"],
                                           noisy={"mag": np.array([50.0])})
    raw = mne.io.read_raw_fif(path, preload=True, verbose=False)
    data, sfreq, n = raw.get_data(picks=channels["mag"]), raw.info["sfreq"], 1500
    padded = np.concatenate([data[:, :n][:, ::-1], data, data[:, -n:][:, ::-1]], axis=1)
    notched = mne.filter.notch_filter(padded, sfreq, [50.0], verbose=False).astype(np.float32).astype(float)
    band = mne.filter.filter_data(notched, sfreq, 110.0, 140.0, fir_design="firwin", pad="reflect_limited",
                                  verbose=False)
    # MNE's envelope: the analytic signal of the next fast FFT length, cut back (Raw.apply_hilbert).
    envelope = np.abs(hilbert(band, N=next_fast_len(band.shape[1]), axis=1)[:, :band.shape[1]])
    summed = zscore(envelope, axis=1).sum(axis=0) / np.sqrt(len(data))
    expected = mne.filter.filter_data(summed, sfreq, None, 4.0, verbose=False)[n:-n]
    assert len(scores) == len(expected) == raw.n_times
    np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-9 * np.abs(expected).max())
