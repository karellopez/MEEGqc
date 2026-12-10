"""Muscle on synthetic recordings (no data needed): bursts of 125 Hz activity
of known times are found; the power line is notched first, the channel type
analyzed is said, and an EEG recording is analyzed in its own band."""
from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
from pathlib import Path

import mne
import numpy as np
import pytest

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
    # The table's times are the cropped recording's, whose crop keeps the sample where the attached end
    # begins: one row more than the scores, its score empty (reported in Q1).
    assert derivs[0].name == "Muscle" and len(table) == len(scores) + 1 and np.isnan(table["scores_muscle"].iloc[-1])
    # The scores are the recording's, the 3 s attached at each end cut off.
    assert len(scores) == pytest.approx(40.0 * 500, abs=2)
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
    assert (derivs, scores) == ([], None) and "Artifact detection skipped" in text and simple == {"description": text}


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
    raw = mne.io.RawArray(np.random.default_rng(0).normal(size=(1, int(sfreq * 4))),
                          mne.create_info(["MEG0111"], sfreq, ["mag"]), verbose=False)
    muscle.filter_noise_before_muscle_detection(raw, {k: np.asarray(v) for k, v in noisy.items()}, [110, 140])
    out = capsys.readouterr().out
    if kept:
        assert f"Notch filtering at:  {kept}  Hz" in out
    else:
        assert "No powerline noise found in data" in out
    assert muscle._powerline_in_muscle_range({"mag": np.array([50.0])}, [90, 140]) == [50, 100]
