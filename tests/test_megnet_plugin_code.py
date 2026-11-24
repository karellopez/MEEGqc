"""The MEGnet plugin without running MEGnet: which recordings it applies to,
its settings, how it picks components, and how MEEGqc sees it.

It is part of MEEGqc (``meg_qc/plugins/megnet``); these tests need neither
MEGnet's libraries nor test data.
"""
from __future__ import annotations

import mne
import numpy as np
import pytest

import meg_qc.plugins.megnet as meegqc_megnet
from meg_qc.plugins.megnet.applies import MIN_SECONDS, why_not
from meg_qc.plugins.megnet.run import compose_signal, pick_components


# ── which recordings ──────────────────────────────────────────────────────

def _raw(kinds, *, sfreq=1000.0, seconds=MIN_SECONDS + 5, coil=None, n=40):
    names = [f"{k.upper()}{i:03d}" for k in kinds for i in range(n)]
    types = [k for k in kinds for _ in range(n)]
    info = mne.create_info(names, sfreq, types)
    rng = np.random.default_rng(0)
    for ch in info["chs"]:
        ch["loc"][:3] = rng.normal(size=3)
        if coil is not None:
            ch["coil_type"] = coil
    return mne.io.RawArray(np.zeros((len(names), int(seconds * sfreq))), info, verbose=False)


def test_a_megin_recording_long_enough_applies():
    assert why_not(_raw(["mag", "grad"])) is None


@pytest.mark.parametrize("coil, system", [(5001, "CTF"), (4001, "4D"), (6001, "KIT")])
def test_the_other_trained_systems_apply(coil, system):
    assert why_not(_raw(["mag"], coil=coil)) is None


@pytest.mark.parametrize("coil", [8001, 8101, 8201, 2, 2000, 7001, 9001])
def test_systems_it_was_never_trained_on_are_refused(coil):
    reason = why_not(_raw(["mag"], coil=coil))
    assert reason and "trained on" in reason and str(coil) in reason


def test_an_eeg_recording_is_refused():
    assert why_not(_raw(["eeg"])) == "it needs MEG channels and this recording has none"


def test_a_short_recording_is_refused_with_its_length():
    reason = why_not(_raw(["mag", "grad"], seconds=60))
    assert "at least 105 s" in reason and "60.0 s" in reason


def test_a_low_sampling_rate_is_refused():
    assert "250 Hz" in why_not(_raw(["mag", "grad"], sfreq=200.0))


def test_too_few_magnetometers_are_refused():
    assert "at least 20" in why_not(_raw(["mag", "grad"], n=10))


def test_missing_sensor_positions_are_refused():
    raw = _raw(["mag", "grad"])
    raw.info["chs"][0]["loc"][:3] = 0
    assert "sensor positions" in why_not(raw)


def test_gradiometers_alone_are_refused():
    assert "magnetometers" in why_not(_raw(["grad"]))


# ── settings ──────────────────────────────────────────────────────────────

def test_the_plugin_describes_itself():
    p = meegqc_megnet.plugin()
    assert (p.name, p.label, p.settings_section) == ("megnet", "MEGnet", "MEGNET")
    assert p.default_settings.startswith("[MEGNET]")
    assert p.reference_provider is not None


def test_the_default_settings_parse_to_the_documented_defaults():
    import configparser
    cfg = configparser.ConfigParser()
    cfg.read_string(meegqc_megnet.plugin().default_settings)
    section = dict(cfg["MEGNET"])
    assert section["ecg"] == section["eog"] == "independent"
    assert (section["ecg_lowpass_h_freq"], section["eog_lowpass_h_freq"]) == ("40", "20")
    params = meegqc_megnet.parse_settings(section)
    assert params == {"probability_threshold": 0.9, "combine_components": False,
                      "max_components_per_class": 2}
    # MEGnet's classes are fixed by its trained model: not settings.
    for dead in ("megnet_ecg_class", "megnet_eog_primary_class", "megnet_eog_secondary_class",
                 "megnet_optional_dependency", "save_full_ica_timeseries",
                 "megnet_component_strategy"):
        assert dead not in section


@pytest.mark.parametrize("bad", [{"probability_threshold": "9.0"},
                                 {"probability_threshold": "-0.1"},
                                 {"max_components_per_class": "0"}])
def test_impossible_settings_are_refused(bad):
    """A threshold above 1 (the shipped default was 9.0 for a while) silently
    used one component; now the plugin refuses it, and MEEGqc says so."""
    with pytest.raises(ValueError):
        meegqc_megnet.parse_settings(bad)


def test_a_run_says_when_megnet_settings_cannot_be_read(capsys):
    import configparser
    from meg_qc.plugins.registry import settings_for_run
    if meegqc_megnet.plugin().name not in {p.name for p in __import__(
            "meg_qc.plugins.registry", fromlist=["plugins"]).plugins()}:
        pytest.skip("MEGnet's libraries (megnet-neuro) are not installed here")
    cfg = configparser.ConfigParser()
    cfg.read_string("[MEGNET]\nprobability_threshold = 9\n")
    assert "megnet" not in settings_for_run(cfg)
    assert "could not be read" in capsys.readouterr().out


def test_meegqc_loads_the_installed_plugin():
    from meg_qc.plugins.registry import discover
    named = [f for f in discover(refresh=True) if f.name == "megnet"]
    if not named:
        pytest.skip("MEGnet's libraries (megnet-neuro) are not installed here")
    # The old separate package (meegqc-megnet), if still installed, is listed
    # beside it with a note to remove it; the built-in plugin is the one loaded.
    assert any(f.plugin is not None for f in named), [f.error for f in named]


# ── component choice ──────────────────────────────────────────────────────

def _probs(values, class_id=2):
    classes = np.full(len(values), class_id)
    probs = np.zeros((len(values), 4))
    probs[:, class_id] = values
    return classes, probs


def test_combining_uses_the_components_that_reach_the_threshold():
    classes, probs = _probs([0.95, 0.92, 0.40])
    idx, _ = pick_components(classes, probs, 2, {
        "probability_threshold": 0.9, "combine_components": True, "max_components_per_class": 3})
    assert list(idx) == [0, 1]


def test_the_most_likely_component_is_used_when_none_reaches_it():
    classes, probs = _probs([0.6, 0.3])
    idx, _ = pick_components(classes, probs, 2, {
        "probability_threshold": 0.9, "combine_components": True, "max_components_per_class": 3})
    assert list(idx) == [0]


def test_without_combining_only_the_most_likely_is_used():
    classes, probs = _probs([0.95, 0.94])
    assert list(pick_components(classes, probs, 2, {"probability_threshold": 0.9})[0]) == [0]


def test_combined_components_are_weighted_by_probability():
    """Each component counts at unit variance, weighted by its probability."""
    ts = np.array([[1.0, -1.0, 1.0, -1.0], [2.0, 0.0, 2.0, 0.0]])
    out = compose_signal(ts, np.array([0, 1]), np.array([1.0, 3.0]))
    assert np.allclose(out, [1.0, -1.0, 1.0, -1.0])
    assert compose_signal(ts, np.array([], dtype=int), np.array([])).size == 0


def test_combined_components_of_opposite_sign_do_not_cancel():
    """ICA gives a component either sign; two carrying the same heartbeat with
    opposite signs used to cancel out."""
    beat = np.sin(np.linspace(0, 20, 400))
    ts = np.vstack([beat, -3.0 * beat])
    out = compose_signal(ts, np.array([0, 1]), np.array([0.9, 0.9]))
    assert np.corrcoef(out, beat)[0, 1] > 0.999


def test_one_component_is_used_as_it_is():
    ts = np.array([[1.0, 5.0, -2.0]])
    assert compose_signal(ts, np.array([0]), np.array([0.7])).tolist() == [1.0, 5.0, -2.0]


# ── the windows MEGnet classifies ─────────────────────────────────────────

from meg_qc.plugins.megnet.run import OVERLAP, WINDOW, classify, prepare_input, vote_windows


def test_the_first_window_is_used_and_the_last_ends_at_the_end():
    """megnet-neuro 0.3.6 never used the window starting at 0 s."""
    starts, weights = vote_windows(26250)          # 105 s at 250 Hz
    assert starts == [0, 11250] and np.allclose(weights, [0.5, 0.5])
    starts, weights = vote_windows(700000)          # 2800 s
    assert starts[0] == 0 and starts[-1] + WINDOW == 700000
    assert all(b - a == WINDOW - OVERLAP for a, b in zip(starts[:-2], starts[1:-1]))
    assert np.isclose(weights.sum(), 1.0) and np.all(weights > 0)


def test_a_recording_shorter_than_one_window_is_one_window():
    starts, weights = vote_windows(10000)
    assert starts == [0] and weights.tolist() == [1.0]


class _Model:
    """Says what the scaled windows looked like: class 2 for the component
    whose window has the largest mean (none after scaling: all zero)."""

    def __init__(self):
        self.calls = []

    def predict(self, inputs, verbose=0):
        maps, ts = inputs
        self.calls.append(ts.copy())
        out = np.full((ts.shape[0], 4), 0.1)
        out[:, 2] += np.abs(ts).max(axis=1) / 4.0
        return out


def test_every_window_is_scaled_like_megnet_scales_it_and_weighted():
    rng = np.random.default_rng(0)
    ts = rng.normal(size=(3, 30000))
    model = _Model()
    probs = classify(model, ts, np.zeros((3, 120, 120, 3)))
    assert len(model.calls) == len(vote_windows(30000)[0])
    for win in model.calls:
        assert win.shape == (3, WINDOW)
        assert np.allclose(win.mean(axis=1), 0.0, atol=1e-9)
        assert np.allclose(win.max(axis=1) - win.min(axis=1), 8.0)
    assert probs.shape == (3, 4) and np.allclose(probs.sum(axis=1), 1.0)


def test_megnet_input_is_made_a_piece_at_a_time_and_equals_the_whole():
    """The recording is never held at its own sampling rate: each minute is
    resampled to 250 Hz, and the pieces join to what resampling it all at once
    gives."""
    from scipy.signal import firwin, resample_poly
    from meg_qc.plugins.megnet.run import _ratio
    sfreq, seconds = 1200.0, 130
    info = mne.create_info([f"MEG{i:03d}" for i in range(4)], sfreq, "mag")
    rng = np.random.default_rng(1)
    data = rng.normal(size=(4, int(sfreq * seconds))) * 1e-12
    raw = mne.io.RawArray(data, info, verbose=False)
    prepared = prepare_input(raw, chunk_seconds=20.0, log=lambda m: None)
    assert prepared.info["sfreq"] == 250.0
    up, down = _ratio(sfreq)
    half = 10 * max(up, down)
    whole = resample_poly(data, up, down, axis=-1,
                          window=firwin(2 * half + 1, 1.0 / max(up, down), window=("kaiser", 5.0)),
                          padtype="line")
    assert prepared.get_data().shape == whole.shape
    assert np.max(np.abs(prepared.get_data() - whole)) < 1e-3 * np.std(whole)
