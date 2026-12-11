"""The notes the calculation stores for the reports say what was done
(step Q1.6): a recording cut into fixed-length epochs drops or merges no
event; the EEG reference names the data it reaches; an EEG recording's
notes do not ask for gradiometers it never had."""
from __future__ import annotations

import contextlib
import io

import mne
import numpy as np
import pytest

from meg_qc.calculation import eeg_reference
from meg_qc.calculation import initial_meg_qc as imq
from meg_qc.calculation.objects import QC_channel


def _raw(stim: bool, seconds: float = 30.0, sfreq: float = 250.0):
    names = ["MEG0111", "MEG0112"] + (["STI101"] if stim else [])
    info = mne.create_info(names, sfreq, ["mag", "grad"] + (["stim"] if stim else []))
    data = np.random.default_rng(0).normal(size=(len(names), int(seconds * sfreq))) * 1e-12
    if stim:
        data[-1] = 0
        for k in range(10):
            data[-1, int((1 + 2.5 * k) * sfreq):int((1 + 2.5 * k) * sfreq) + 5] = 1
    return mne.io.RawArray(data, info, verbose=False)


_PARAMS = dict(event_dur=0.0, epoch_tmin=-0.2, epoch_tmax=0.8, stim_channel=None, event_repeated="merge",
               fixed_epoch_duration=1.0, fixed_epoch_overlap=0.0, preferred_stim_channels=[], noisy_stim_channels=[])


def _epoched(raw, **params):
    with contextlib.redirect_stdout(io.StringIO()) as said:
        out = imq.Epoch_meg(dict(_PARAMS, **params), raw)
    return out, said.getvalue()


@pytest.mark.parametrize("strategy", ["auto", "fixed"])
def test_fixed_length_epochs_drop_or_merge_no_event(strategy):
    """(a) ds000246, cut into fixed-length epochs: the note said "-180
    event(s) dropped or merged" (the epochs' own synthetic events counted
    after, nothing before)."""
    out, said = _epoched(_raw(stim=strategy == "fixed"), epoching_strategy=strategy)
    summary = out["event_summary"]
    assert out["epoching_mode"] == "fixed_length" and summary["source"] == "fixed_length"
    n = len(out["mag"])
    assert n == 30
    assert summary["dropped_count"] == 0 and summary["total_before_merge"] == summary["total_after_merge"] == n
    assert "dropped/merged" not in said and f"Events: {n}, all used in epochs." in said
    html = imq._build_epoch_summary_html(summary)
    assert "dropped or merged" not in html and f"<b>Epochs used:</b> {n}" in html


def test_event_epochs_still_count_what_mne_dropped_or_merged():
    raw = _raw(stim=True)
    out, said = _epoched(raw, epoch_tmax=8.0, event_repeated="merge")
    summary = out["event_summary"]
    assert summary["source"] == "find_events" and summary["total_before_merge"] == 10
    assert summary["dropped_count"] == summary["total_before_merge"] - summary["total_after_merge"] > 0
    assert "dropped or merged" in imq._build_epoch_summary_html(summary)


def test_the_reference_sentence_names_the_data_it_reaches():
    """(b) the stored sentence said "applied to the data before every
    measure": it names the measures and which data each reads."""
    out = eeg_reference.AppliedReference(setting="average", method="average", applied="average",
                                         channels=["Fz", "Cz", "Pz"])
    sentence = eeg_reference._sentence(out, 3)
    assert sentence.startswith("EEG reference: the average of 3 of the 3 EEG channels.")
    assert "before every measure" not in sentence
    assert ("Applied to the EEG channels' data before any measure reads them: drift, ECG and EOG read them "
            "unfiltered; STD, PtP, PSD, the aperiodic slope and muscle filtered.") in sentence


def _objs(**types):
    return {kind: [QC_channel(name=f"{kind}{k}", type=kind) for k in range(n)] for kind, n in types.items()}


def test_an_eeg_recording_is_not_told_it_lacks_gradiometers(capsys):
    """(c) ds007338: "There are no gradiometers in this data set: check
    parameter ch_types in config file. Analysis will be done for: EEG
    channels." An EEG recording has no MEG channels by nature: nothing said."""
    chosen, said = imq.check_chosen_ch_types(["mag", "grad", "eeg"], _objs(mag=0, grad=0, eeg=4))
    assert chosen == ["eeg"] and said == ""
    assert "There are no" not in capsys.readouterr().out


@pytest.mark.parametrize("chosen_types, present, analyzed", [
    (["mag", "grad", "eeg"], dict(mag=102, grad=204, eeg=0), ["mag", "grad"]),   # a MEGIN recording without EEG
    (["mag", "grad", "eeg"], dict(mag=275, grad=0, eeg=0), ["mag"]),             # CTF: no planar gradiometers
    (["mag", "grad", "eeg"], dict(mag=0, grad=4, eeg=2), ["grad", "eeg"]),
    (["eeg", "mag"], dict(mag=0, grad=0, eeg=64), ["eeg"]),
    (["grad", "eeg"], dict(mag=102, grad=204, eeg=0), ["grad"]),
], ids=["meg-without-eeg", "ctf", "no-mag", "eeg-with-mag-named", "grad-only-named"])
def test_a_type_named_that_the_recording_lacks_is_ordinary_and_not_said(capsys, chosen_types, present, analyzed):
    """C4.2: a MEG recording without EEG, analyzed for its MEG types while
    [GENERAL] ch_types also names EEG, said "There are no EEG channels in
    this data set: check parameter ch_types in config file. Analysis will be
    done for: magnetometers, gradiometers." A type missing is ordinary (the
    default names all three), MEEGqc has no config file, and the reports show
    the types analyzed: nothing is said, for every type and modality."""
    chosen, said = imq.check_chosen_ch_types(chosen_types, _objs(**present))
    assert chosen == analyzed and said == ""
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("chosen_types, present, named", [
    (["mag", "grad"], dict(mag=0, grad=0, eeg=4), "magnetometers, gradiometers"),
    (["eeg"], dict(mag=102, grad=204, eeg=0), "EEG channels"),
    (["grad", "eeg"], dict(mag=275, grad=0, eeg=0), "gradiometers, EEG channels"),
], ids=["eeg-recording-meg-named", "meg-recording-eeg-named", "ctf-grad-and-eeg-named"])
def test_a_recording_with_none_of_the_types_named_says_so_naming_the_setting(capsys, chosen_types, present, named):
    """Every type named is missing: one sentence names the setting as the
    settings file names it and every type it names (up to C4 only the last
    type looked at: "There are no gradiometers in this data set.")."""
    chosen, said = imq.check_chosen_ch_types(chosen_types, _objs(**present))
    assert chosen == []
    assert said == (f"The recording has none of the channel types [GENERAL] ch_types names ({named}): none of its "
                    "channels is analyzed.")
    assert capsys.readouterr().out == f"___MEGqc___: {said}\n"


def test_the_caller_s_list_of_types_is_never_changed():
    named = ["mag", "grad", "eeg"]
    imq.check_chosen_ch_types(named, _objs(mag=2, grad=0, eeg=0))
    assert named == ["mag", "grad", "eeg"]
