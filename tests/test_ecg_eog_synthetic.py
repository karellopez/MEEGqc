"""The ECG and EOG measures on synthetic recordings (no data needed): a heart
rate and a blink rate known in advance, heartbeats and blinks mixed into
known channels, so every reference the measures can take (the recorded
channel, a lead typed EEG, MNE's reconstruction, a plugin's) is checked by
its values: the events found, their rate, and the channels ranked by how
much they carry them."""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from meg_qc.calculation.metrics import ECG_EOG_references as refs

_spec = importlib.util.spec_from_file_location("synthetic_meeg", Path(__file__).parent / "fixtures" / "synthetic_meeg.py")
synth = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(synth)

SECONDS = 60.0
BEATS = int((SECONDS - 0.6) / (60.0 / synth.HEART_RATE)) + 1
BLINKS = len(np.arange(1.5, SECONDS - 1.0 - 1 / 500.0, synth.BLINK_EVERY))


@pytest.fixture(scope="session")
def recordings(tmp_path_factory):
    """Every synthetic recording the tests read, made once."""
    folder = tmp_path_factory.mktemp("synthetic_ecg_eog")
    made = {
        "meg": dict(),
        "meg_no_ecg": dict(ecg=False),
        "meg_noisy_ecg": dict(ecg_noise=3.0),
        "meg_no_eog": dict(eog=False),
        "meg_eeg_leads": dict(ecg=False, eog=False, eeg_ecg_name="EEG062", eeg_eog_name="EEG061"),
        "eeg": dict(meg=False),
        "eeg_no_ecg": dict(meg=False, ecg=False),
        "eeg_ecg_by_name": dict(meg=False, ecg=False, eeg_ecg_name="ECG"),
    }
    return {name: synth.recording(str(folder / f"{name}_meg.fif"), **kw) for name, kw in made.items()}


@pytest.fixture(scope="session")
def params():
    return synth.settings()


def _run(func, path, params, kind, *, references=(), system="OTHER", chosen=("mag", "grad"), **changes):
    settings, internal = params
    channels, lobes = synth.prepared(path, system)
    return func(dict(copy.deepcopy(settings[kind]), **changes), internal[kind], path, channels, lobes,
                list(chosen), references=list(references))


def _table(derivs, name):
    return next(d.content for d in derivs if d.name == name)


def _ranked(simple, kind, m_or_g):
    return simple[f"all_channels_ranked_by_{kind}_contamination_level"]["measurement_unit_mag" if False else m_or_g]


def _details(simple, kind, m_or_g):
    block = simple[f"all_channels_ranked_by_{kind}_contamination_level"]
    return block[m_or_g]["details"]


# ── ECG ────────────────────────────────────────────────────────────────────

def test_the_recorded_ecg_finds_every_heartbeat_and_ranks_the_channels_carrying_them(recordings, params):
    derivs, simple, text, avg = _run(refs.ECG_meg_qc, recordings["meg"], params, "ECG")
    table = _table(derivs, "ECGchannel")
    assert table["signal_source"].iloc[0] == "recorded" and table.columns[0] == "ECG063"
    assert abs(table["n_events"].iloc[0] - BEATS) <= 1
    assert abs(table["events_rate_per_min"].iloc[0] - synth.HEART_RATE) < 2
    assert "ECG063 is used to identify heartbeats" in text and "Heart beats per minute" in text
    assert simple["reference_source"] == "recorded" and avg == [None, None]
    mags = _details(simple, "ECG", "mag")
    # The magnetometers carrying the heartbeat (every one but each third) come first.
    with_heart = {name for k, name in enumerate(synth.meg_names()[0]) if k % 3}
    assert set(list(mags)[:len(with_heart)]) == with_heart
    assert all(abs(mags[name][0]) > 0.9 for name in with_heart)
    assert all(abs(mags[name][0]) < 0.5 for name in set(mags) - with_heart)
    # The channel table carries each channel's mean heartbeat.
    ecgs = _table(derivs, "ECGs")
    assert any(col.startswith("mean_ecg_sec_") for col in ecgs.columns)


def test_without_an_ecg_channel_the_ecg_is_reconstructed_from_the_magnetometers(recordings, params):
    derivs, simple, text, _avg = _run(refs.ECG_meg_qc, recordings["meg_no_ecg"], params, "ECG")
    assert "No ECG channel found" in text and "reconstructed from the magnetometers" in text
    assert simple["reference_source"] == "mne_reconstructed"
    table = _table(derivs, "ECGchannel")
    assert abs(table["events_rate_per_min"].iloc[0] - synth.HEART_RATE) < 5


def test_a_noisy_ecg_channel_is_dropped_or_kept_as_the_settings_say(recordings, params):
    _d, simple, text, _a = _run(refs.ECG_meg_qc, recordings["meg_noisy_ecg"], params, "ECG")
    assert "too noisy and was dropped" in text and simple["reference_source"] == "mne_reconstructed"
    _d, simple, text, _a = _run(refs.ECG_meg_qc, recordings["meg_noisy_ecg"], params, "ECG", drop_bad_ch=False)
    assert "drop_bad_ch=False so recorded ECG is still used" in text
    assert simple["reference_source"] == "recorded"


def test_an_eeg_recording_uses_its_ecg_channel_or_skips_the_metric(recordings, params):
    derivs, simple, text, _a = _run(refs.ECG_meg_qc, recordings["eeg"], params, "ECG", system="EEG", chosen=("eeg",))
    assert simple["reference_source"] == "recorded" and _details(simple, "ECG", "eeg")
    derivs, simple, text, _a = _run(refs.ECG_meg_qc, recordings["eeg_no_ecg"], params, "ECG", system="EEG",
                                    chosen=("eeg",))
    assert derivs == [] and "no MEG channels available for ECG reconstruction" in text
    assert simple["reference_source"] == "none"


def test_an_eeg_recording_s_ecg_is_found_by_its_name(recordings, params):
    _d, simple, text, _a = _run(refs.ECG_meg_qc, recordings["eeg_ecg_by_name"], params, "ECG", system="EEG",
                                chosen=("eeg",))
    assert "ECG is used to identify heartbeats (detected by common name)" in text
    assert simple["reference_source"] == "recorded"


def test_fixed_channel_names_name_the_ecg_and_a_missing_one_is_said(recordings, params, capsys):
    _d, simple, text, _a = _run(refs.ECG_meg_qc, recordings["meg"], params, "ECG",
                                fixed_channel_names=["NOPE", "ECG063"])
    assert "ECG fixed channels not found in data: ['NOPE']" in capsys.readouterr().out
    assert simple["reference_source"] == "recorded"


def test_a_lead_typed_eeg_carrying_heartbeats_is_suggested_or_used(recordings, params):
    _d, simple, text, _a = _run(refs.ECG_meg_qc, recordings["meg_eeg_leads"], params, "ECG")
    assert "EEG062" in text and "eeg_typed_channels = use" in text
    assert simple["reference_source"] == "mne_reconstructed"
    derivs, simple, text, _a = _run(refs.ECG_meg_qc, recordings["meg_eeg_leads"], params, "ECG",
                                    eeg_typed_channels="use")
    assert simple["reference_source"] == "recorded"
    assert _table(derivs, "ECGchannel")["channel_label"].iloc[0] == "EEG062 (ECG)"


# ── EOG ────────────────────────────────────────────────────────────────────

def test_the_eog_channel_s_blinks_are_found_and_the_channels_carrying_them_ranked(recordings, params):
    derivs, simple, text, avg = _run(refs.EOG_meg_qc, recordings["meg"], params, "EOG")
    table = _table(derivs, "EOGchannel")
    assert table["signal_source"].iloc[0] == "recorded" and bool(table["carries_blinks"].iloc[0])
    assert abs(table["n_events"].iloc[0] - BLINKS) <= 1
    assert table["blink_polarity"].iloc[0] == "up"
    assert "Blinks were found on EOG061" in text and simple["reference_source"] == "recorded"
    mags = _details(simple, "EOG", "mag")
    with_blinks = {name for k, name in enumerate(synth.meg_names()[0]) if k % 2}
    assert set(list(mags)[:len(with_blinks)]) == with_blinks
    assert avg == [None, None]


def test_without_an_eog_channel_the_metric_says_so(recordings, params):
    derivs, simple, text, avg = _run(refs.EOG_meg_qc, recordings["meg_no_eog"], params, "EOG")
    assert derivs == [] and "No EOG channels found in this data set" in text
    assert simple["reference_source"] == "none" and avg == []


def test_an_eog_lead_typed_eeg_is_used_when_the_settings_say_so(recordings, params):
    _d, simple, text, _a = _run(refs.EOG_meg_qc, recordings["meg_eeg_leads"], params, "EOG")
    assert "EEG061" in text and "It is not used" in text and simple["reference_source"] == "none"
    derivs, simple, text, _a = _run(refs.EOG_meg_qc, recordings["meg_eeg_leads"], params, "EOG",
                                    eeg_typed_channels="use")
    assert simple["reference_source"] == "recorded"
    assert _table(derivs, "EOGchannel")["channel_label"].iloc[0] == "EEG061 (EOG)"


def test_fixed_eog_names_missing_from_the_data_are_said(recordings, params, capsys):
    derivs, simple, text, _a = _run(refs.EOG_meg_qc, recordings["meg"], params, "EOG", fixed_channel_names=["NOPE"])
    assert "EOG fixed channels not found in data: ['NOPE']" in capsys.readouterr().out
    assert derivs == [] and "No EOG channels found" in text


# ── a plugin's reference ───────────────────────────────────────────────────

class _Plugin:
    """A plugin's reference (as meg_qc.calculation.references.SyntheticReference
    behaves) whose components are the recording's heartbeat and blinks, or
    noise."""

    def __init__(self, use, has=True, noise=False):
        self.source, self.label, self.use = "fake", "Fake", {"ECG": use, "EOG": use}
        self.lowpass_h_freq = {"ECG": 40.0, "EOG": 20.0}
        self.status, self.reason, self._has, self._noise = "not run", "no reason", has, noise
        t = np.arange(int(500.0 * SECONDS)) / 500.0
        self._sig = {"ECG": synth.heartbeat(t)[0], "EOG": synth.blinks(t)[0]}

    def requested(self, kind):
        return self.use.get(kind, "off") != "off"

    def stands_in(self, kind):
        return self.use.get(kind, "off") in ("fallback", "always")

    def beside(self, kind):
        return self.use.get(kind, "off") == "always"

    @property
    def computed(self):
        return self.status != "not run"

    @property
    def method(self):
        return f"correlation_{self.source}"

    def ensure(self):
        if not self.computed:
            self.status = "ok"
        return self

    def channel_name(self, kind):
        return f"{self.label}_{kind}"

    def signal(self, kind):
        if self.status != "ok" or not self._has:
            return None
        s = np.random.default_rng(5).normal(size=self._sig[kind].size) if self._noise else self._sig[kind]
        return SimpleNamespace(signal=s, component_ids=[0], component_probs=[0.9], description="component 0")


def test_a_plugin_stands_in_for_a_missing_ecg_and_is_compared_when_always(recordings, params):
    derivs, simple, text, _a = _run(refs.ECG_meg_qc, recordings["meg_no_ecg"], params, "ECG",
                                    references=[_Plugin("fallback")])
    names = [d.name for d in derivs]
    assert names[:2] == ["ECGchannel", "ECGs"] and "ECGchannelfake" in names
    assert simple["reference_source"] == "fake" and "Fake stands in for it (fallback)" in text
    table = _table(derivs, "ECGchannel")
    assert abs(table["n_events"].iloc[0] - BEATS) <= 2
    # Beside the recorded ECG, its heartbeats agree with the recorded ones.
    derivs, simple, text, _a = _run(refs.ECG_meg_qc, recordings["meg"], params, "ECG",
                                    references=[_Plugin("always")])
    assert simple["reference_source"] == "recorded" and simple["plugin_references"]["fake"]["mean_waveform_ok"]
    fake = _table(derivs, "ECGchannelfake")
    assert fake["agreement_precision"].iloc[0] > 0.9 and fake["agreement_recall"].iloc[0] > 0.9


def test_a_plugin_whose_heartbeats_fail_gives_way_to_the_reconstruction(recordings, params):
    derivs, simple, text, _a = _run(refs.ECG_meg_qc, recordings["meg_no_ecg"], params, "ECG",
                                    references=[_Plugin("fallback", noise=True)])
    assert "Fake's heartbeats failed their checks too" in text
    assert simple["reference_source"] == "mne_reconstructed"


def test_a_plugin_without_a_signal_says_why(recordings, params):
    _d, simple, text, _a = _run(refs.ECG_meg_qc, recordings["meg"], params, "ECG",
                                references=[_Plugin("always", has=False)])
    assert "Fake gave no ECG reference: no reason" in text and "plugin_references" not in simple
    _d, simple, text, _a = _run(refs.ECG_meg_qc, recordings["meg"], params, "ECG", references=[_Plugin("fallback")])
    assert "Fake did not run: the recording's own ECG passed its checks (ecg = fallback)" in text


def test_a_plugin_stands_in_for_a_missing_eog(recordings, params):
    derivs, simple, text, _a = _run(refs.EOG_meg_qc, recordings["meg_no_eog"], params, "EOG",
                                    references=[_Plugin("fallback")])
    assert simple["reference_source"] == "fake" and "No recorded EOG. Fake stands in for it" in text
    assert abs(_table(derivs, "EOGchannel")["n_events"].iloc[0] - BLINKS) <= 2
    derivs, simple, text, _a = _run(refs.EOG_meg_qc, recordings["meg"], params, "EOG",
                                    references=[_Plugin("always")])
    fake = _table(derivs, "EOGchannelfake")
    assert fake["agreement_reference"].iloc[0] == "recorded EOG (EOG061)"


def test_a_noisy_plugin_reference_is_kept_only_as_a_table(recordings, params):
    derivs, simple, text, _a = _run(refs.EOG_meg_qc, recordings["meg"], params, "EOG",
                                    references=[_Plugin("always", noise=True)])
    names = [d.name for d in derivs]
    assert "EOGchannelfake" in names and "EOGsfake" not in names
    assert simple["plugin_references"]["fake"]["mean_waveform_ok"] is False
