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

import mne
import numpy as np
import pytest

from meg_qc.calculation.metrics import ECG_EOG_meg_qc as ee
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


# ── the mean heartbeat aligned where the channels' heartbeat is (C2.2) ─────

@pytest.mark.parametrize("sfreq", [250.0, 500.0, 1000.0])
def test_the_mean_heartbeat_is_aligned_where_numpy_finds_the_channels_heartbeat(tmp_path_factory, params, sfreq):
    """numpy alone, at the heartbeats' known times: the channels' mean
    heartbeat lies where the ECG's does (the lag that correlates best is 0).
    The alignment the package chooses moves the mean ECG wave by at most a
    sample (MNE's ECG epochs lie within a sample of the R peaks the mean wave
    is cut at), and every channel carrying the heartbeat correlates above 0.9
    with it, those without below. Before (C2.2), at 250 and 1000 Hz the
    magnetometers carrying it correlated -0.24 to 0.8 and -0.38, at 500 Hz
    the gradiometers 0.42 to 0.71: the wave was shifted onto a noise peak
    of a channel without the heartbeat."""
    path = synth.recording(str(tmp_path_factory.mktemp("rates") / f"sf{int(sfreq)}_meg.fif"), sfreq=sfreq)
    derivs, simple, _text, _avg = _run(refs.ECG_meg_qc, path, params, "ECG")
    raw = mne.io.read_raw_fif(path, preload=True, verbose=False)
    internal = params[1]["ECG"]
    n = int((internal["ecg_epoch_tmax"] - internal["ecg_epoch_tmin"]) * sfreq) + 1
    starts = np.round((synth.heartbeat(raw.times)[1] + internal["ecg_epoch_tmin"]) * sfreq).astype(int)
    starts = starts[(starts >= 0) & (starts + n <= raw.n_times)]

    def mean_at(name):
        x = raw.get_data(picks=[name])[0]
        return np.mean([x[s:s + n] for s in starts], axis=0)

    ecg, lags = mean_at("ECG063"), np.arange(-(n // 2), n // 2 + 1)
    for m_or_g, names, every in (("mag", synth.meg_names()[0], 3), ("grad", synth.meg_names()[1], 4)):
        carriers = [name for k, name in enumerate(names) if k % every]
        artifact = np.mean([mean_at(name) for name in carriers], axis=0)
        assert lags[np.argmax([np.corrcoef(np.roll(ecg, lag), artifact)[0, 1] for lag in lags])] == 0
        details = _details(simple, "ECG", m_or_g)
        assert all(abs(details[name][0]) > 0.9 for name in carriers)
        assert all(abs(details[name][0]) < 0.9 for name in set(names) - set(carriers))
    table = _table(derivs, "ECGchannel")
    mean, shifted = (np.asarray(table[c].dropna(), dtype=float) for c in ("mean_rwave", "mean_rwave_shifted"))
    assert abs(int(np.argmax(shifted)) - int(np.argmax(mean))) <= 1


# ── a type whose every channel is flat, a plugin's reference standing in (C2.1) ──

def _flat_copy(path: str, folder: Path, m_or_g: str) -> str:
    raw = mne.io.read_raw_fif(path, preload=True, verbose=False)
    raw._data[mne.pick_types(raw.info, eeg=True) if m_or_g == "eeg" else mne.pick_types(raw.info, meg=m_or_g)] = 0.0
    out = str(folder / f"flat_{m_or_g}_{Path(path).name}")
    raw.save(out, overwrite=True, verbose=False)
    return out


@pytest.mark.parametrize("kind, made, flat", [("ECG", "meg_no_ecg", "mag"), ("ECG", "meg_no_ecg", "grad"),
                                              ("EOG", "meg_no_eog", "mag"), ("ECG", "eeg_no_ecg", "eeg")])
def test_a_plugin_reference_ranks_no_channel_of_a_flat_type_and_says_so(recordings, params, tmp_path, kind, made,
                                                                         flat):
    path = _flat_copy(recordings[made], tmp_path, flat)
    func = refs.ECG_meg_qc if kind == "ECG" else refs.EOG_meg_qc
    chosen = ("eeg",) if flat == "eeg" else ("mag", "grad")
    _d, simple, text, _a = _run(func, path, params, kind, references=[_Plugin("fallback")],
                                system="EEG" if flat == "eeg" else "OTHER", chosen=chosen)
    assert simple["reference_source"] == "fake"
    block = simple[f"all_channels_ranked_by_{kind}_contamination_level"]
    word = {"mag": "magnetometer", "grad": "gradiometer", "eeg": "EEG channel"}[flat]
    assert block[flat].startswith(f"No {word} is ranked against the mean {kind} wave") and block[flat] in text
    assert block[flat] in simple["description"]
    for other in set(chosen) - {flat}:
        assert len(block[other]["details"]) == {"mag": 6, "grad": 12}[other]


# ── the channels at the lead's heartbeats, the similarity score, a plugin's flat channel (C3b) ──

def test_the_channels_mean_heartbeats_are_taken_at_the_lead_the_text_names(recordings, params):
    """A MEG recording whose ECG is a lead typed EEG (used: eeg_typed_channels
    = use). MNE, given no channel, would take a channel typed ECG or
    reconstruct one from the magnetometers; every channel's mean heartbeat
    is create_ecg_epochs' at the lead's own heartbeats, value for value, and
    not the reconstruction's."""
    path = recordings["meg_eeg_leads"]
    derivs, simple, text, _a = _run(refs.ECG_meg_qc, path, params, "ECG", eeg_typed_channels="use")
    assert simple["reference_source"] == "recorded" and "EEG062 (ECG) is used to identify heartbeats" in text
    table = _table(derivs, "ECGs").set_index("Name")
    columns = [c for c in table.columns if c.startswith("mean_ecg_sec_")]
    raw = mne.io.read_raw_fif(path, preload=True, verbose=False)
    internal = params[1]["ECG"]
    window = dict(tmin=internal["ecg_epoch_tmin"], tmax=internal["ecg_epoch_tmax"])
    for names in synth.meg_names():
        ours = table.loc[names, columns].to_numpy(dtype=float)
        with mne.utils.use_log_level("ERROR"):
            at_lead = mne.preprocessing.create_ecg_epochs(raw, ch_name="EEG062", picks=names, **window).average()
            rebuilt = mne.preprocessing.create_ecg_epochs(raw, picks=names, **window).average()
        np.testing.assert_array_equal(ours, at_lead.data)
        assert np.max(np.abs(ours - rebuilt.data)) > 0.02 * np.max(np.abs(ours))


@pytest.mark.parametrize("kind", ["ECG", "EOG"])
def test_the_similarity_score_is_the_size_of_r_times_the_size_of_the_amplitude_ratio(recordings, params, kind):
    """The channel table's similarity score against its definition, from
    the table's own columns: |r| times |amplitude ratio|, for every channel
    (the ratios lie far from 1, so a ratio divided instead would show)."""
    func = refs.ECG_meg_qc if kind == "ECG" else refs.EOG_meg_qc
    derivs, *_ = _run(func, recordings["meg"], params, kind)
    table = _table(derivs, f"{kind}s")
    r, ratio, score = (table[f"{kind.lower()}_{c}"].astype(float)
                       for c in ("corr_coeff", "amplitude_ratio", "similarity_score"))
    assert len(table) == 18 and (ratio.abs() - 1).abs().max() > 0.5
    np.testing.assert_allclose(score, r.abs() * ratio.abs(), rtol=1e-12)


@pytest.mark.parametrize("kind, made, events", [("ECG", "meg_no_ecg", "heartbeats"), ("EOG", "meg_no_eog", "blinks")])
def test_a_plugin_reference_leaves_a_flat_channel_unranked_and_says_so(recordings, params, tmp_path, kind, made,
                                                                       events):
    """One flat magnetometer in a type that varies, a plugin's reference
    standing in: the channel is not ranked, its place in the ranking says
    why, and the text says it in the plugin reference's words (ECG or EOG,
    heartbeats or blinks)."""
    raw = mne.io.read_raw_fif(recordings[made], preload=True, verbose=False)
    flat = synth.meg_names()[0][1]
    raw._data[raw.ch_names.index(flat)] = 1e-13
    path = str(tmp_path / f"one_flat_{Path(recordings[made]).name}")
    raw.save(path, verbose=False)
    func = refs.ECG_meg_qc if kind == "ECG" else refs.EOG_meg_qc
    _d, simple, text, _a = _run(func, path, params, kind, references=[_Plugin("fallback")])
    assert simple["reference_source"] == "fake"
    sentence = (f"{flat} is not ranked against the mean {kind} wave: flat at the {events} (the average over them "
                f"does not vary, so it has no correlation with the wave).")
    assert f"<br><br>{sentence}" in text
    block = simple[f"all_channels_ranked_by_{kind}_contamination_level"]["mag"]
    assert block["not_ranked"] == {flat: ee.NOT_RANKED_FLAT} and flat not in block["details"]
    assert len(block["details"]) == 5
