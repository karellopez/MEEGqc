"""Parts of the ECG and EOG analysis on synthetic recordings and arrays:
the mean-threshold method (kept in the package; no setting selects it), the
alignment and grouping helpers, the simple metric of each method, and the
ECG channel an EEG-only recording names ECG under a projector."""
from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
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


@pytest.fixture(scope="module")
def meg(tmp_path_factory):
    path = synth.recording(str(tmp_path_factory.mktemp("parts") / "sub-01_task-x_meg.fif"))
    settings, internal = synth.settings()
    channels, lobes = synth.prepared(path)
    raw = mne.io.read_raw_fif(path, preload=True, verbose=False)
    return SimpleNamespace(raw=raw, channels=channels, lobes=lobes, settings=settings, internal=internal)


def _artifacts(meg, kind, m_or_g="mag"):
    """Every channel's average artifact at the reference's events, as the
    measures make them."""
    internal = meg.internal[kind]
    tmin, tmax = internal[f"{kind.lower()}_epoch_tmin"], internal[f"{kind.lower()}_epoch_tmax"]
    picks = meg.channels[m_or_g]
    if kind == "ECG":
        epochs = mne.preprocessing.create_ecg_epochs(meg.raw, ch_name="ECG063", picks=picks, tmin=tmin, tmax=tmax,
                                                     verbose=False)
    else:
        events = ee.blinks.rank_raw_channels(meg.raw, ["EOG061"])[0].events
        epochs = refs._epochs_at(meg.raw, events, picks, tmin, tmax)
    with contextlib.redirect_stdout(io.StringIO()):
        return ee.calculate_artifacts_on_channels(
            epochs, picks, chs_by_lobe=copy.deepcopy(meg.lobes[m_or_g]),
            thresh_lvl_peakfinder=meg.settings[kind]["thresh_lvl_peakfinder"], tmin=tmin, tmax=tmax,
            params_internal=internal, gaussian_sigma=meg.settings[kind]["gaussian_sigma"]), tmin, tmax


@pytest.mark.parametrize("kind, carriers", [("ECG", lambda k: k % 3), ("EOG", lambda k: k % 2)])
def test_the_mean_threshold_method_flags_the_channels_that_carry_the_artifact(meg, kind, carriers):
    artif, tmin, tmax = _artifacts(meg, kind)
    internal, settings = meg.internal[kind], meg.settings[kind]
    flipped, times = ee.flip_channels(artif, tmin, tmax, meg.raw.info["sfreq"], internal)
    # np.arange of a float step can end one sample past tmax (0.402 s for EOG at 500 Hz).
    assert times[0] == pytest.approx(tmin) and 0 <= len(times) - len(flipped[0].artif_data) <= 1
    with contextlib.redirect_stdout(io.StringIO()):
        affected, derivs, bad_str, overall = ee.find_affected_over_mean(
            flipped, kind, internal, settings["thresh_lvl_peakfinder"], m_or_g="mag", norm_lvl=settings["norm_lvl"],
            flip_data=True, gaussian_sigma=settings["gaussian_sigma"], artif_time_vector=times)
    assert overall.name == f"Mean_{kind}_overall" and derivs == []
    names = synth.meg_names()[0]
    flagged = {ch.name for ch in affected if ch.artif_over_threshold}
    assert flagged and flagged <= {name for k, name in enumerate(names) if carriers(k)}
    assert "GOOD" in bad_str or bad_str == ""
    # Ranked as the method ranks them: by the main peak's magnitude.
    ranked = ee.make_dict_global_ECG_EOG([ch for ch in affected if ch.artif_over_threshold], "mean_threshold")
    magnitudes = list(ranked["details"].values())
    assert magnitudes == sorted(magnitudes, reverse=True)


def test_the_mean_threshold_method_on_an_average_without_a_wave_says_so(meg):
    artif, tmin, tmax = _artifacts(meg, "ECG")
    for ch in artif:
        ch.artif_data = np.zeros_like(ch.artif_data)
        ch.artif_data_smoothed = np.zeros_like(ch.artif_data)
    times = np.round(np.arange(tmin, tmax + 1 / meg.raw.info["sfreq"], 1 / meg.raw.info["sfreq"]), 3)
    with contextlib.redirect_stdout(io.StringIO()):
        affected, _derivs, bad_str, overall = ee.find_affected_over_mean(
            artif, "ECG", meg.internal["ECG"], 1.0, m_or_g="grad", norm_lvl=1.0, flip_data=False, gaussian_sigma=4,
            artif_time_vector=times)
    assert affected == [] and "can not be estimated" in bad_str.lower() or "BAD" in bad_str


def test_the_simple_metric_of_each_method_says_how_it_ranks():
    channels = [SimpleNamespace(name="A", corr_coef=0.2, p_value=0.5, main_peak_magnitude=3.0),
                SimpleNamespace(name="B", corr_coef=-0.9, p_value=0.01, main_peak_magnitude=7.0)]
    assert list(ee.make_dict_global_ECG_EOG(channels, "mean_threshold")["details"]) == ["B", "A"]
    assert ee.make_dict_global_ECG_EOG([], "mean_threshold") == {"details": None}
    metric = ee.make_simple_metric_ECG_EOG({"mag": channels, "grad": [], "eeg": []}, ["mag", "grad"], "ECG",
                                           {"mag": "", "grad": "no gradiometer artifact", "eeg": ""},
                                           "mean_threshold")
    block = metric["all_channels_ranked_by_ECG_contamination_level"]
    assert "above the threshold" in block["description"] and block["mag"]["details"] == {"B": 7.0, "A": 3.0}
    assert block["grad"] == "no gradiometer artifact"
    with pytest.raises(ValueError, match="nope"):
        ee.make_dict_global_ECG_EOG(channels, "nope")


def test_a_channel_wave_is_aligned_with_the_mean_wave_in_the_orientation_that_fits():
    t = np.arange(100)
    mean_wave = np.exp(-0.5 * ((t - 40) / 3.0) ** 2)
    turned = -np.roll(mean_wave, 7) + 0.05 * np.exp(-0.5 * ((t - 80) / 3.0) ** 2)
    aligned, shift, corr = ee.align_artif_data(turned, mean_wave)
    assert corr > 0.95 and shift == -7 and np.argmax(aligned) == 40


def test_channels_are_split_into_thirds_by_their_correlation():
    chs = [SimpleNamespace(name=str(k), corr_coef=c) for k, c in enumerate([0.1, -0.9, 0.5, 0.3, -0.7, 0.05])]
    most, middle, least, top, mid, low = ee.split_correlated_artifacts_into_3_groups(chs)
    assert [c.name for c in most] == ["1", "4"] and [c.name for c in middle] == ["2", "3"]
    assert [c.name for c in least] == ["0", "5"] and (top, mid, low) == (0.9, 0.5, 0.1)


def test_an_average_artifact_says_what_it_holds():
    avg = ee.Avg_artif(name="MEG0111", artif_data=np.array([0.0, 1.0, 0.0]))
    text = repr(avg)
    assert "MEG0111" in text


def test_an_eeg_only_ecg_channel_under_a_projector_is_retyped(tmp_path, capsys):
    """Q1.6 (d): an ECG channel an EEG-only recording names ECG, held by an
    average reference projector: the projector is removed (MNE refuses the
    retyping otherwise) and the channel used; up to 1.2.0 the projectors were
    assigned away, which MNE refuses, and the ECG metric failed."""
    path = synth.recording(str(tmp_path / "sub-01_task-x_eeg.fif"), meg=False, ecg=False, eeg_ecg_name="ECG")
    raw = mne.io.read_raw_fif(path, preload=True, verbose=False)
    raw.set_eeg_reference(projection=True, verbose=False)
    settings, _internal = synth.settings()
    method, text, name, data, events = ee.get_ECG_data_choose_method(raw, settings["ECG"])
    out = capsys.readouterr().out
    assert 'Removing projector "Average EEG reference" that contains ECG channel ECG.' in out
    assert (method, name) == ("correlation_recorded", "ECG") and raw.get_channel_types(picks=["ECG"]) == ["ecg"]
    assert raw.info["projs"] == [] and len(events) > 60


def test_an_applied_projector_keeps_the_channel_and_the_metric_is_skipped(tmp_path, capsys):
    path = synth.recording(str(tmp_path / "sub-01_task-x_eeg.fif"), meg=False, ecg=False, eeg_ecg_name="ECG")
    raw = mne.io.read_raw_fif(path, preload=True, verbose=False)
    raw.set_eeg_reference(projection=True, verbose=False).apply_proj(verbose=False)
    settings, _internal = synth.settings()
    method, text, name, _data, _events = ee.get_ECG_data_choose_method(raw, settings["ECG"])
    assert method == "no_ecg" and "cannot be retyped due to projector conflict" in text
    assert "Still cannot retype ECG" in capsys.readouterr().out


# ── the checks of a reference channel ──────────────────────────────────────

def _beats(times, sfreq=500.0, seconds=60.0, heights=None):
    t = np.arange(int(sfreq * seconds)) / sfreq
    sig = np.zeros_like(t)
    for k, b in enumerate(times):
        sig += (heights[k] if heights is not None else 1.0) * np.exp(-0.5 * ((t - b) / 0.01) ** 2)
    return sig


def _checked(signal, kind="ECG", sfreq=500.0):
    with contextlib.redirect_stdout(io.StringIO()) as said:
        out, peaks = ee.check_3_conditions(signal, sfreq, kind, 3, 0.05, 0.6)
    return out, peaks, said.getvalue()


def test_a_regular_heartbeat_passes_the_three_checks():
    out, peaks, said = _checked(_beats(np.arange(0.5, 59.5, 0.8)))
    assert out == {"similar_ampl": True, "no_breaks": True, "no_bursts": True} and len(peaks) == 74
    assert "Peaks have similar amplitudes" in said


def test_beats_of_unlike_heights_with_breaks_and_bursts_fail_them():
    # Four beats, a 4 s pause, again: breaks; then beats 0.55 s apart: bursts.
    times = [s + k * 0.8 for s in np.arange(0.5, 30.0, 6.4) for k in range(4)] + list(np.arange(31.0, 59.0, 0.55))
    heights = np.random.default_rng(0).uniform(0.3, 1.0, len(times))
    out, _peaks, said = _checked(_beats(times, heights=heights))
    assert out == {"similar_ampl": False, "no_breaks": False, "no_bursts": False}
    assert "Peaks do not have similar amplitudes" in said and "more than 2 breaks" in said and "bursts" in said


def test_blinks_are_checked_against_a_blink_s_rate():
    out, peaks, _said = _checked(_beats(np.arange(1.0, 59.0, 4.0)), kind="EOG")
    assert out["no_breaks"] and out["no_bursts"] and len(peaks) == 15


# ── an average artifact's peaks ────────────────────────────────────────────

def test_an_average_artifact_with_too_many_peaks_or_none_has_no_wave_shape():
    t = np.linspace(-0.1, 0.1, 101)
    wavy = ee.Avg_artif(name="A", artif_data=np.sin(2 * np.pi * 40 * t))
    wavy.get_peaks_wave(max_n_peaks_allowed=3, thresh_lvl_peakfinder=5)
    wavy.get_peaks_wave_smoothed(gaussian_sigma=1, max_n_peaks_allowed=3, thresh_lvl_peakfinder=5)
    assert wavy.wave_shape is False and wavy.wave_shape_smoothed is False and len(wavy.peak_loc) > 3
    flat = ee.Avg_artif(name="B", artif_data=np.zeros(101))
    flat.get_peaks_wave(max_n_peaks_allowed=3, thresh_lvl_peakfinder=5)
    flat.get_peaks_wave_smoothed(gaussian_sigma=1, max_n_peaks_allowed=3, thresh_lvl_peakfinder=5)
    assert flat.wave_shape is False and flat.wave_shape_smoothed is False


def test_the_main_peak_is_the_highest_inside_the_window_or_none():
    t = np.linspace(-0.1, 0.1, 101)
    one = ee.Avg_artif(name="A", artif_data=np.exp(-0.5 * (t / 0.005) ** 2))
    one.get_highest_peak(t, before_t0=-0.02, after_t0=0.02)
    assert one.main_peak_loc is None and one.main_peak_magnitude is None      # no peaks looked for yet
    one.get_peaks_wave(max_n_peaks_allowed=3, thresh_lvl_peakfinder=5)
    one.get_highest_peak(t, before_t0=-0.02, after_t0=0.02)
    assert one.main_peak_loc == 50 and one.main_peak_magnitude == pytest.approx(1.0)
    one.get_highest_peak(t, before_t0=0.05, after_t0=0.09)
    assert one.main_peak_loc is None and one.main_peak_magnitude is None
    one.get_peaks_wave_smoothed(gaussian_sigma=1, max_n_peaks_allowed=3, thresh_lvl_peakfinder=5)
    one.get_highest_peak_smoothed(t, -0.02, 0.02)
    assert one.main_peak_loc_smoothed == 50
    one.get_highest_peak_smoothed(t, 0.05, 0.09)
    assert one.main_peak_loc_smoothed is None
    none = ee.Avg_artif(name="C", artif_data=np.zeros(101))
    none.get_highest_peak_smoothed(t, -0.02, 0.02)
    assert none.main_peak_magnitude_smoothed is None


def test_an_epoch_s_peaks_both_ways_and_their_magnitudes():
    pos, neg, up, down = ee.find_epoch_peaks(np.array([0.0, 1.0, 0.0, -2.0, 0.0, 1.5, 0.0]), 10)
    assert list(pos) == [1, 5] and list(neg) == [3] and list(up) == [1.0, 1.5] and list(down) == [-2.0]


def test_a_mean_wave_of_another_length_is_compared_on_their_common_part(capsys):
    t = np.linspace(-0.1, 0.1, 101)
    wave = np.exp(-0.5 * (t / 0.01) ** 2)
    chs = [ee.Avg_artif(name="A", artif_data=wave, artif_data_smoothed=wave),
           ee.Avg_artif(name="B", artif_data=wave, artif_data_smoothed=None)]
    out = ee.find_affected_by_correlation(wave[:90], chs)
    assert "have different length" in capsys.readouterr().out
    assert out[0].corr_coef == pytest.approx(1.0) and np.isnan(out[1].corr_coef)


def test_t0_of_a_wave_without_peaks_is_its_maximum_and_of_one_with_both_the_larger():
    assert ee.find_t0_mean(np.ones(50)) == [0]
    t = np.linspace(-1, 1, 201)
    down = -2 * np.exp(-0.5 * ((t - 0.3) / 0.05) ** 2) + np.exp(-0.5 * ((t + 0.3) / 0.05) ** 2)
    assert ee.find_t0_highest(down) == int(np.argmin(down))
    assert ee.find_t0_highest(-down) == int(np.argmax(-down))


def test_artifacts_get_their_channel_s_brain_area(capsys):
    lobes = {"Left Frontal": [SimpleNamespace(name="A", lobe="Left Frontal", lobe_color="#111")]}
    chs = [ee.Avg_artif(name="A", artif_data=np.zeros(3)), ee.Avg_artif(name="Z", artif_data=np.zeros(3))]
    ee.assign_lobe_to_artifacts(chs, lobes)
    assert (chs[0].lobe, chs[0].color) == ("Left Frontal", "#111")
    assert "Channel  Z  has not been assigned a lobe" in capsys.readouterr().out
    assert ee.rms_amplitude(np.array([3.0, -3.0])) == pytest.approx(3.0)
    assert ee.minmax_amplitude(np.array([3.0, -1.0])) == pytest.approx(4.0)


# ── what the main analyses do when a step finds nothing ────────────────────

def _main_inputs(meg, kind):
    return (meg.settings[kind], meg.internal[kind], meg.channels, copy.deepcopy(meg.lobes), ["mag", "grad"], [])


def test_a_mean_heartbeat_that_fails_its_shape_check_is_shown_for_inspection(meg, monkeypatch):
    monkeypatch.setattr(refs, "check_mean_wave", lambda *a: (False, "bad shape. ", np.zeros(5), np.zeros(5)))
    with contextlib.redirect_stdout(io.StringIO()):
        derivs, simple, text, avg, ref, own = refs._ecg_main(meg.raw.copy(), *_main_inputs(meg, "ECG"))
    assert [d.name for d in derivs] == ["ECGchannel"] and simple["mean_waveform_ok"] is False
    assert "ECG events were detected, but the averaged R-wave did not pass the expected shape check" in text
    assert (avg, ref) == ([], None) and len(own[0]) == simple["n_events"] > 0


def test_a_heartbeat_without_events_says_so(meg, monkeypatch):
    raw = meg.raw.copy()
    monkeypatch.setattr(refs, "get_ECG_data_choose_method", lambda raw, params, reconstruct: (
        "correlation_recorded", "ECG063 is used. ", "ECG063", raw.get_data(picks=["ECG063"])[0], np.array([], int)))
    monkeypatch.setattr(refs, "check_mean_wave", lambda *a: (False, "", np.zeros(5), np.zeros(5)))
    with contextlib.redirect_stdout(io.StringIO()):
        _d, simple, text, *_ = refs._ecg_main(raw, *_main_inputs(meg, "ECG"))
    assert "No heartbeat events were detected on the ECG channel" in text and simple["n_events"] == 0


def test_a_mean_blink_that_fails_its_shape_check_is_shown_for_inspection(meg, monkeypatch):
    monkeypatch.setattr(refs, "check_mean_wave", lambda *a: (False, "bad shape. ", np.zeros(5), np.zeros(5)))
    with contextlib.redirect_stdout(io.StringIO()) as said:
        derivs, simple, text, avg, ref, own = refs._eog_main(meg.raw.copy(), *_main_inputs(meg, "EOG"))
    assert [d.name for d in derivs] == ["EOGchannel"] and simple["mean_waveform_ok"] is False
    assert "blinks were found on EOG061, but the averaged blink did not pass" in text
    assert "The mean blink on EOG061 does not have the shape of a blink." in said.getvalue()


@pytest.mark.xfail(strict=True, raises=ValueError,
                   reason="reported in Q1: find_t0_channels takes the maximum of no peak when every channel of a "
                          "type is flat, and the ECG metric fails")
def test_a_type_whose_every_channel_is_flat(meg):
    raw = meg.raw.copy()
    raw._data[mne.pick_types(raw.info, meg=True)] = 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        refs._ecg_main(raw, *_main_inputs(meg, "ECG"))


def test_a_plugin_reference_without_epochs_ranks_no_channel(meg):
    raw = meg.raw.copy().crop(0, 0.5)
    with contextlib.redirect_stdout(io.StringIO()):
        ranked, shifted = refs._rank_against(
            raw, "EOG", np.array([200], int), np.zeros(10), channels=meg.channels, chs_by_lobe=meg.lobes,
            m_or_g_chosen=["mag"], tmin=-0.2, tmax=0.4, params_internal=meg.internal["EOG"],
            thresh_lvl_peakfinder=meg.settings["EOG"]["thresh_lvl_peakfinder"], gaussian_sigma=6)
    assert ranked == {"mag": []} and list(shifted) == [0.0] * 10
