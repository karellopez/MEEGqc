"""Events and epochs of initial processing (meg_qc.calculation.initial_meg_qc)
on synthetic recordings and tables: the BIDS events table read by value, by
trial type or by row; the stimulus channels chosen; fixed-length epochs the
settings cannot make; the channel types a run cannot do; the temporary
copies removed, and only those."""
from __future__ import annotations

import contextlib
import io

import mne
import numpy as np
import pandas as pd
import pytest

from meg_qc.calculation import initial_meg_qc as imq
from meg_qc.calculation.objects import QC_channel

_PARAMS = dict(event_dur=0.0, epoch_tmin=-0.2, epoch_tmax=0.8, stim_channel=None, event_repeated="merge",
               fixed_epoch_duration=1.0, fixed_epoch_overlap=0.0, preferred_stim_channels=[], noisy_stim_channels=[])


def _raw(stim=("STI101",), seconds=30.0, sfreq=250.0):
    names = ["MEG0111", "MEG0112"] + list(stim)
    info = mne.create_info(names, sfreq, ["mag", "grad"] + ["stim"] * len(stim))
    data = np.random.default_rng(0).normal(size=(len(names), int(seconds * sfreq))) * 1e-12
    for row in range(2, len(names)):
        data[row] = 0
        for k in range(10):
            data[row, int((1 + 2.5 * k) * sfreq):int((1 + 2.5 * k) * sfreq) + 5] = 1 + k % 2
    return mne.io.RawArray(data, info, verbose=False)


def _epoched(raw, file_path=None, **params):
    with contextlib.redirect_stdout(io.StringIO()) as said:
        out = imq.Epoch_meg(dict(_PARAMS, **params), raw, file_path=file_path)
    return out, said.getvalue()


@pytest.mark.parametrize("columns, ids, types", [
    ({"onset": [1.0, 3.5, 6.0], "value": [3, 4, 3], "trial_type": ["a", "b", "a"]}, [3, 4, 3], {3: "a", 4: "b"}),
    ({"onset": [1.0, 3.5, 6.0], "trial_type": ["b", "a", "b"]}, [1, 2, 1], {1: "b", 2: "a"}),
    ({"onset": [1.0, 3.5, 6.0]}, [1, 1, 1], {}),
])
def test_the_events_table_gives_ids_by_value_trial_type_or_none(tmp_path, columns, ids, types):
    path = tmp_path / "sub-01_task-x_meg.fif"
    pd.DataFrame(columns).to_csv(tmp_path / "sub-01_task-x_events.tsv", sep="\t", index=False)
    raw = _raw(stim=())
    with contextlib.redirect_stdout(io.StringIO()):
        events, tsv, id_to_type = imq._read_bids_events_tsv(str(path), raw)
    assert list(events[:, 2]) == ids and list(events[:, 0]) == [250, 875, 1500] and id_to_type == types
    out, said = _epoched(raw, file_path=str(path))
    assert out["event_summary"]["source"] == "bids_tsv" and "Using BIDS events TSV (3 events)." in said
    info = imq.bids_events_info(str(path), raw, str(tmp_path))
    assert info["tsv_path"] == "sub-01_task-x_events.tsv" and info["total_events"] == 3


@pytest.mark.parametrize("text", ["value\n3\n", "onset\n99.0\n"])
def test_an_events_table_without_onsets_within_the_data_gives_none(tmp_path, text):
    path = tmp_path / "sub-01_task-x_meg.fif"
    (tmp_path / "sub-01_task-x_events.tsv").write_text(text)
    with contextlib.redirect_stdout(io.StringIO()):
        assert imq._read_bids_events_tsv(str(path), _raw(stim=())) == (None, None, {})


def test_a_value_that_is_no_number_is_id_0(tmp_path):
    path = tmp_path / "sub-01_task-x_meg.fif"
    (tmp_path / "sub-01_task-x_events.tsv").write_text("onset\tvalue\n1.0\tx\n")
    with contextlib.redirect_stdout(io.StringIO()):
        events, _tsv, ids = imq._read_bids_events_tsv(str(path), _raw(stim=()))
    assert events.tolist() == [[250, 0, 0]] and ids == {}
    assert imq._read_bids_events_tsv(str(tmp_path / "sub-01_task-x_meg.txt"), _raw(stim=())) == (None, None, {})


def test_an_events_table_that_cannot_be_read_is_said(tmp_path, capsys, monkeypatch):
    path = tmp_path / "sub-01_task-x_meg.fif"
    (tmp_path / "sub-01_task-x_events.tsv").write_text("onset\n1.0\n")
    monkeypatch.setattr(imq.pd, "read_csv", lambda *a, **k: (_ for _ in ()).throw(OSError("busy")))
    assert imq._read_bids_events_tsv(str(path), _raw(stim=())) == (None, None, {})
    assert "Could not read BIDS events TSV" in capsys.readouterr().out
    monkeypatch.setattr(imq, "_read_bids_events_tsv", lambda *a: (_ for _ in ()).throw(ValueError("odd")))
    assert imq.bids_events_info(str(path), _raw(stim=())) == {}
    assert "Could not build BIDS events comparison: odd" in capsys.readouterr().out


def test_the_stimulus_channels_preferred_or_not_noisy_are_used():
    raw = _raw(stim=("STI001", "STI101"))
    out, said = _epoched(raw, preferred_stim_channels=["sti101"], noisy_stim_channels=["STI001"])
    assert "Using preferred stim channel(s): ['STI101']" in said
    out, said = _epoched(raw, noisy_stim_channels=["STI001"])
    assert "Using stim channel(s) (noise channels excluded): ['STI101']" in said
    out, said = _epoched(raw, noisy_stim_channels=["STI001", "STI101"])
    assert "Warning: only noisy stim channels found; trying anyway" in said
    out, said = _epoched(raw, stim_channel=["STI101"])
    assert out["event_summary"]["source"] == "find_events" and "Using preferred" not in said


def test_events_found_and_failing_find_events_fall_back(monkeypatch):
    raw = _raw()
    monkeypatch.setattr(imq.mne, "find_events", lambda *a, **k: (_ for _ in ()).throw(ValueError("no clock")))
    out, said = _epoched(raw)
    assert out["epoching_mode"] == "fixed_length" and "mne.find_events failed (no clock). Falling back" in said
    out, said = _epoched(raw, epoching_strategy="events")
    assert out["mag"] is None and 'epoching_strategy="events": no fixed-length fallback' in said


@pytest.mark.parametrize("duration, overlap, said", [
    (0.0, 0.0, "Fixed-length epoch duration must be positive."),
    (1.0, -1.0, "Fixed-length epoch overlap must be >= 0."),
    (1.0, 1.0, "Fixed-length epoch overlap must be smaller than duration."),
])
def test_fixed_length_epochs_the_settings_cannot_make_are_said(duration, overlap, said):
    out, text = _epoched(_raw(stim=()), fixed_epoch_duration=duration, fixed_epoch_overlap=overlap)
    assert out["mag"] is None and said in text and out["epoch_onset_times_s"] is None


def test_the_stimulus_table_and_the_events_on_each_channel(monkeypatch):
    raw = _raw(stim=("STI101", "STI102"))
    real = mne.find_events

    def broken_on_102(raw, stim_channel, **k):
        if stim_channel == "STI102":
            raise ValueError("no")
        return real(raw, stim_channel=stim_channel, **k)

    monkeypatch.setattr(imq.mne, "find_events", broken_on_102)
    with contextlib.redirect_stdout(io.StringIO()):
        derivs, counts = imq.stim_data_to_df(raw, None)
    assert counts == {"STI101": {1: 5, 2: 5}, "STI102": {}} and list(derivs[0].content.columns)[-1] == "time"
    with contextlib.redirect_stdout(io.StringIO()) as said:
        assert imq.stim_data_to_df(_raw(stim=()), {"event_dur": 0.0}) == ([], {})
    assert "No stimulus channels found." in said.getvalue()


def _objs(**types):
    return {kind: [QC_channel(name=f"{kind}{k}", type=kind) for k in range(n)] for kind, n in types.items()}


def test_channel_types_a_run_cannot_do_stop_it():
    with pytest.raises(ValueError) as stopped:
        imq.check_chosen_ch_types(["ecg"], _objs(mag=2))
    assert str(stopped.value) == ("No channel type to analyze: [GENERAL] ch_types names none of the types MEEGqc "
                                  "analyzes (eeg, grad, mag).")
    with pytest.raises(ValueError, match="There are no magnetometers, gradiometers, nor EEG channels"):
        imq.check_chosen_ch_types(["mag"], _objs(mag=0, grad=0, eeg=0))


def test_only_meegqc_s_own_copies_are_removed(tmp_path, capsys):
    own = tmp_path / "derivatives" / "MEEGqc" / ".tmp" / "sub-01"
    own.mkdir(parents=True)
    for name in ("rec_FILTERED.fif", "rec_FILTERED-1.fif", "rec_FILTERED_split-02.fif", "notes.txt", "keep.fif"):
        (own / name).write_bytes(b"x")
    recording = tmp_path / "sub-01_meg.fif"
    recording.write_bytes(b"x")
    imq.remove_fif_and_splits(str(recording))
    assert recording.exists() and "not deleting" in capsys.readouterr().out
    imq.remove_fif_and_splits(str(own / "rec_FILTERED.fif"))
    imq.remove_fif_and_splits(str(own / "notes.txt"))
    imq.remove_fif_and_splits(str(own / "gone.txt"))
    assert sorted(p.name for p in own.iterdir()) == ["keep.fif"]
    imq.remove_fif_and_splits(imq.PreparedRecording(path=str(recording)))
    assert recording.exists()


def test_a_drift_that_fails_is_recorded_and_the_digitization_that_cannot_be_made_is_said(monkeypatch, capsys):
    from meg_qc.calculation.metrics import drift_meg_qc
    monkeypatch.setattr(drift_meg_qc, "DRIFT_meg_qc", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no")))
    drift = imq._drift({"run_Drift": True}, {"freq_max": 0.1}, {"apply_filtering": True, "l_freq": 0.1}, {}, {},
                       None, ["mag"])
    assert drift.note == "⚠ Drift metric failed: RuntimeError: no" and drift.errors("f.fif")[0]["file"] == "f.fif"
    monkeypatch.setattr(imq, "digitization", lambda *a: (_ for _ in ()).throw(KeyError("dig")))
    assert imq._digitization_derivs(None, None, "f.fif", None, {"mag": ["A"]}) == []
    assert "The digitization table could not be made (KeyError: 'dig')." in capsys.readouterr().out


def test_an_empty_event_summary_gives_no_html():
    """No event summary (the epoching found nothing to summarize): nothing for the report."""
    assert imq._build_epoch_summary_html({}) == ""


def test_without_epochs_the_note_names_the_settings_as_the_settings_file_does():
    """C5.3: the note told the user to set the stimulus channel and the event duration "in the config file";
    MEEGqc reads a settings file, whose [Epoching] section names them stim_channel and event_dur."""
    note = imq._epoching_sentence({"mag": None, "grad": None, "eeg": None}, _PARAMS, {})
    assert note == ("<p>No epoching could be done in this data set: no events found. Quality measurements were only "
                    "performed on the entire time series. If this was not expected, try: 1) checking the presence of "
                    "a stimulus channel in the data set, 2) naming the stimulus channel in [Epoching] stim_channel, "
                    "3) a different event duration in [Epoching] event_dur.</p><br></br>")
    assert "config" not in note
    assert imq._epoching_sentence({"mag": None, "grad": None}, _PARAMS, {}) == note


@pytest.mark.parametrize("epochs", [
    {"mag": "epochs", "grad": None, "eeg": None}, {"mag": None, "grad": "epochs", "eeg": None},
    {"mag": None, "grad": None, "eeg": "epochs"}])
def test_any_type_s_epochs_are_summarized_by_their_events_word_for_word(epochs):
    """The note's three cases word for word (the no-epochs note changed in C5.3): events, by their summary."""
    summary = {"source": "find_events", "all_ids": [1], "count_before_merge": {1: 3}, "count_after_merge": {1: 3},
               "total_before_merge": 3, "total_after_merge": 3}
    html = imq._build_epoch_summary_html(summary)
    assert html.startswith("<p><b>Event source:</b> stimulus channel (mne.find_events)</p>")
    assert imq._epoching_sentence(epochs, _PARAMS, summary) == html + "<br></br>"


def test_fixed_length_epochs_say_their_length_and_overlap_word_for_word():
    params = dict(_PARAMS, fixed_epoch_duration=2.0, fixed_epoch_overlap=0.5)
    summary = {"source": "fixed_length", "all_ids": [1], "total_before_merge": 15, "total_after_merge": 15}
    note = imq._epoching_sentence({"epoching_mode": "fixed_length", "mag": None, "grad": None}, params, summary)
    assert note == ("<p>No stimulus channels were detected or too few events found. The data was epoched into "
                    "fixed-length segments with duration 2.0 s and overlap 0.5 s.</p>"
                    + imq._build_epoch_summary_html(summary) + "<br></br>")
    assert "fixed-length segmentation (no event channel)" in note
