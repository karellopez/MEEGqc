"""Parts of the ECG and EOG analysis on synthetic recordings and arrays:
the mean-threshold method (kept in the package; no setting selects it), the
alignment and grouping helpers, the simple metric of each method, and the
ECG channel an EEG-only recording names ECG under a projector."""
from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
import json
import warnings
from pathlib import Path
from types import SimpleNamespace

import mne
import numpy as np
import pytest
from scipy import stats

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
    method, text, name, data, events, problems = ee.get_ECG_data_choose_method(raw, settings["ECG"])
    out = capsys.readouterr().out
    assert problems == []
    assert 'Removing projector "Average EEG reference" that contains ECG channel ECG.' in out
    assert (method, name) == ("correlation_recorded", "ECG") and raw.get_channel_types(picks=["ECG"]) == ["ecg"]
    assert raw.info["projs"] == [] and len(events) > 60


def test_an_applied_projector_keeps_the_channel_and_the_metric_is_skipped(tmp_path, capsys):
    path = synth.recording(str(tmp_path / "sub-01_task-x_eeg.fif"), meg=False, ecg=False, eeg_ecg_name="ECG")
    raw = mne.io.read_raw_fif(path, preload=True, verbose=False)
    raw.set_eeg_reference(projection=True, verbose=False).apply_proj(verbose=False)
    settings, _internal = synth.settings()
    method, text, name, _data, _events, problems = ee.get_ECG_data_choose_method(raw, settings["ECG"])
    assert method == "no_ecg" and "cannot be retyped due to projector conflict" in text and problems == []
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
    # B has no smoothed average: zeros, flat, so no correlation (C3.2: was NaN, which reached the JSON file).
    assert out[0].corr_coef == pytest.approx(1.0) and (out[1].corr_coef, out[1].p_value) == (None, None)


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
        "correlation_recorded", "ECG063 is used. ", "ECG063", raw.get_data(picks=["ECG063"])[0], np.array([], int),
        []))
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


@pytest.mark.parametrize("flat", ["mag", "grad", "meg"])
@pytest.mark.parametrize("kind", ["ECG", "EOG"])
def test_a_type_whose_every_channel_is_flat_is_said_and_the_others_ranked_as_before(meg, kind, flat):
    """Every channel of a type flat (C2.1): the metric goes on, the type said
    in the notes, the log and its place in the ranking; the other types
    ranked exactly as when none is flat. Before, the ECG metric failed in
    find_t0_channels (the maximum of no peak), and EOG ranked the flat
    channels with correlations of NaN."""
    main = refs._ecg_main if kind == "ECG" else refs._eog_main
    raw = meg.raw.copy()
    raw._data[mne.pick_types(raw.info, meg=True if flat == "meg" else flat)] = 0.0
    with contextlib.redirect_stdout(io.StringIO()) as said:
        _d, simple, text, *_ = main(raw, *_main_inputs(meg, kind))
    with contextlib.redirect_stdout(io.StringIO()):
        _d, whole, _text, *_ = main(meg.raw.copy(), *_main_inputs(meg, kind))
    block, before = (s[f"all_channels_ranked_by_{kind}_contamination_level"] for s in (simple, whole))
    events = "heartbeats" if kind == "ECG" else "blinks"
    sentences = []
    for m_or_g, word in (("mag", "magnetometer"), ("grad", "gradiometer")):
        if flat in (m_or_g, "meg"):
            sentence = (f"No {word} is ranked against the mean {kind} wave: every one is flat at the {events} "
                        f"(its average over them does not vary).")
            sentences.append(sentence)
            assert block[m_or_g] == sentence and f"___MEGqc___: {sentence}" in said.getvalue()
        else:
            assert block[m_or_g] == before[m_or_g] and len(block[m_or_g]["details"]) == len(meg.channels[m_or_g])
    # The text ends with each sentence after a blank line, in the order of the types.
    assert text.endswith("".join(f"<br><br>{s}" for s in sentences))


def test_no_peak_on_any_channel_leaves_the_mean_heartbeat_as_it_is():
    """find_t0_channels has nothing to align with when no channel's average
    shows a peak (each rising throughout): None, and the mean wave is tried
    as it is."""
    ramp = np.linspace(0.0, 1.0, 41)
    chs = [ee.Avg_artif(name=n, artif_data=ramp, artif_data_smoothed=ramp) for n in "AB"]
    wave = np.exp(-0.5 * (np.linspace(-1, 1, 41) / 0.1) ** 2)
    assert ee.find_t0_channels(chs, -0.08, 0.08) == []
    shifted = ee.align_mean_rwave(wave, chs, -0.08, 0.08)
    assert len(shifted) == 1 and np.array_equal(shifted[0], wave)


_T = np.linspace(-0.08, 0.08, 81)


def _bump(at, size, width=0.005):
    wave = size * np.exp(-0.5 * ((_T - at) / width) ** 2)
    return ee.Avg_artif(name=f"{at}_{size}", artif_data=wave, artif_data_smoothed=wave)


def test_every_peak_of_the_ten_strongest_channels_is_a_point_to_align_with():
    """C2.2's cause: one point was chosen to align the mean ECG wave to; when
    the ten channels with the largest peaks do not peak within 10 ms, the
    latest of their peaks (the maximum of their indexes), which a channel
    without the heartbeat gave (here at 0.05 s). Every peak of the ten is now
    a candidate, with their mean when they lie together (the point used
    before), and the correlation chooses: the wave is aligned on the channels
    carrying the heartbeat."""
    chs = [_bump(0.0, 4.0), _bump(0.0, 3.0), _bump(0.0, 2.0), _bump(0.05, 0.1)]
    assert ee.find_t0_channels(chs, -0.08, 0.08) == [40, 65]
    assert ee.find_t0_channels([_bump(0.0, 4.0), _bump(0.004, 3.0)], -0.08, 0.08) == [40, 41, 42]
    wave = np.exp(-0.5 * (_T / 0.005) ** 2) - 0.3 * np.exp(-0.5 * ((_T - 0.03) / 0.01) ** 2)
    with contextlib.redirect_stdout(io.StringIO()):
        ranked, shifted = refs._ranked_type("ECG", copy.deepcopy(chs), wave, -0.08, 0.08)
    assert int(np.argmax(shifted)) == 40
    assert all(abs(ch.corr_coef) > 0.9 for ch in ranked if ch.name.startswith("0.0_"))


@pytest.mark.parametrize("seed", range(12))
def test_the_alignment_chosen_fits_the_channels_at_least_as_well_as_the_one_used_before(seed):
    """Channels peaking at two or three places of the window (some far from
    the others, some small): the median |r| of the channels with the wave as
    aligned is never below that of the alignment chosen before (on one point,
    the mean of the ten peaks when close, else the latest, by the ten best
    channels' mean |r|)."""
    rng = np.random.default_rng(seed)
    chs = [_bump(rng.choice([-0.02, 0.0, 0.03]) + rng.normal(0, 0.003), rng.uniform(0.1, 4.0),
                 rng.uniform(0.004, 0.012)) for _ in range(14)]
    for ch in chs:
        ch.artif_data_smoothed = ch.artif_data + 0.02 * rng.normal(size=_T.size)
    wave = np.exp(-0.5 * ((_T + 0.01) / 0.006) ** 2) - 0.4 * np.exp(-0.5 * ((_T - 0.02) / 0.01) ** 2)

    def corrs(shifted):
        return np.abs([c.corr_coef for c in ee.find_affected_by_correlation(shifted, copy.deepcopy(chs))])

    peaks = [ee.find_t0_highest(c.artif_data_smoothed) for c in chs]
    ten = np.array(peaks)[np.argsort([abs(c.artif_data_smoothed[p]) for c, p in zip(chs, peaks)])][-10:]
    point = int(np.mean(ten)) if _T[ten.max()] - _T[ten.min()] < 0.01 else int(ten.max())
    before = max((ee.shift_mean_wave(wave, point, m) for m in ee.find_t0_mean(wave)),
                 key=lambda shifted: np.mean(np.sort(corrs(shifted))[-10:]))
    with contextlib.redirect_stdout(io.StringIO()):
        _ranked, after = refs._ranked_type("ECG", copy.deepcopy(chs), wave, -0.08, 0.08)
    assert np.median(corrs(after)) >= np.median(corrs(before)) - 1e-12
    assert ee.alignment_score(ee.find_affected_by_correlation(after, copy.deepcopy(chs))) == \
        pytest.approx(np.median(corrs(after)))


def test_a_plugin_reference_without_epochs_ranks_no_channel(meg):
    raw = meg.raw.copy().crop(0, 0.5)
    with contextlib.redirect_stdout(io.StringIO()):
        ranked, shifted, notes = refs._rank_against(
            raw, "EOG", np.array([200], int), np.zeros(10), channels=meg.channels, chs_by_lobe=meg.lobes,
            m_or_g_chosen=["mag"], tmin=-0.2, tmax=0.4, params_internal=meg.internal["EOG"],
            thresh_lvl_peakfinder=meg.settings["EOG"]["thresh_lvl_peakfinder"], gaussian_sigma=6)
    assert ranked == {"mag": []} and list(shifted) == [0.0] * 10 and notes == {}


# ── a wave of a heartbeat outside the data, at an end (C2.6) ───────────────

def _ecg_with_t_waves(first_beat: float, seconds: float = 60.0, sfreq: float = 500.0):
    """An ECG with R waves (1 mV, 9 ms wide at half height) a second apart
    from ``first_beat`` (negative: before the data) and T waves 0.3 s after
    each (0.25 mV, 94 ms), and its R peaks that lie in the data."""
    t = np.arange(int(seconds * sfreq)) / sfreq
    beats = np.arange(first_beat, seconds, 1.0)
    sig = np.zeros_like(t)
    for b in beats:
        sig += 1e-3 * np.exp(-0.5 * ((t - b) / 0.004) ** 2) + 0.25e-3 * np.exp(-0.5 * ((t - b - 0.3) / 0.04) ** 2)
    sig += 5e-6 * np.random.default_rng(0).normal(size=t.size)
    inside = beats[(beats >= 0) & (beats <= t[-1])]
    return sig, np.round(inside * sfreq).astype(int), sfreq


@pytest.mark.parametrize("offset", [0.0, 5e-3])
@pytest.mark.parametrize("first_beat, t_wave_at_start", [(-0.28, True), (0.2, False), (-0.6, False)])
def test_a_t_wave_at_the_start_is_no_heartbeat_and_a_heartbeat_at_an_end_is_kept(first_beat, t_wave_at_start,
                                                                                   offset, capsys):
    """The recording starts just after an R peak (-0.28 s): find_peaks finds
    the T wave at 0.02 s, which no taller R within 0.5 s removes because that
    R lies before the data (ds_camcan CC320904). It is left out, said; an R
    near an end (0.2 s) is kept; a T wave whose R lies 0.6 s before the data
    lies at -0.3 s, outside it, and nothing is left out."""
    sig, r_peaks, sfreq = _ecg_with_t_waves(first_beat)
    sig = sig + offset                      # an ECG lead with a direct current offset of 5 mV: heights from its median
    _ecg_eval, peaks = ee.check_3_conditions(sig, sfreq, "ECG", 3, 0.14, 0.6)
    np.testing.assert_allclose(np.asarray(peaks), r_peaks, atol=1)
    said = capsys.readouterr().out
    assert ("1 peak(s) within 250 samples of an end of the data left out (at samples [" in said) is t_wave_at_start
    # The same at the end (the signal reversed): a wave whose R peak lies after the data.
    reverse = sig[::-1].copy()
    _ecg_eval, peaks = ee.check_3_conditions(reverse, sfreq, "ECG", 3, 0.14, 0.6)
    np.testing.assert_allclose(np.sort(np.asarray(peaks)), np.sort(len(sig) - 1 - r_peaks), atol=1)


def test_a_narrow_r_wave_at_an_end_made_smaller_is_kept():
    """An R wave at an end at a third of the others' height (a filter's edge;
    ds004837 2221A's reconstructed ECG, 0.088 s before its end) is as narrow
    as the others: a heartbeat, kept."""
    sig, r_peaks, sfreq = _ecg_with_t_waves(0.5, seconds=10.2)
    last = r_peaks[-1]
    sig[last - 20:] *= 0.33
    assert ee.without_edge_waves(sig, r_peaks, 250).tolist() == r_peaks.tolist()
    assert ee.without_edge_waves(sig, np.array([], int), 250).tolist() == []


def test_the_alignment_score_is_the_median_correlation_of_the_type_s_channels():
    """Ten channels fitting a shift do not decide it for the rest of the type
    (C2.2): the score is the median |r|, a flat channel's NaN left out."""
    chs = [ee.Avg_artif(name=str(k), artif_data=np.zeros(3), corr_coef=r)
           for k, r in enumerate([0.9, -0.8, 0.1, float("nan"), -0.2])]
    assert ee.alignment_score(chs) == pytest.approx(np.median([0.9, 0.8, 0.1, 0.2]))
    assert np.isnan(ee.alignment_score([ee.Avg_artif(name="a", artif_data=np.zeros(3), corr_coef=float("nan"))]))


def test_the_width_at_half_height_is_the_run_above_half_the_peak():
    """Each peak's run of samples above half its height over the baseline:
    stopped by the first sample at or below that level on each side, by the
    reach and by the ends of the data."""
    w = ee._widths_at_half
    # Above half of 4 over a baseline of 1 (3): 4, 5, 4; a sample at exactly 3 is not above it.
    assert w(np.array([1, 2.6, 4, 5, 4, 2.6, 1.0]), np.array([3]), 1.0, 5).tolist() == [3]
    assert w(np.array([1, 2.6, 3, 5, 3, 2.6, 1.0]), np.array([3]), 1.0, 5).tolist() == [1]
    # The run reaches the first sample: from 0.
    assert w(np.array([4, 4, 5, 1, 1, 1.0]), np.array([2]), 0.0, 4).tolist() == [3]
    # The reach cuts a run longer than it on both sides: 5 + 1 + 5.
    wide = np.full(40, 2.0)
    wide[20] = 3.0
    assert w(wide, np.array([20]), 0.0, 5).tolist() == [11]
    # A peak inside the data with its run inside the window: 1.
    lone = np.zeros(30)
    lone[14:17] = [3.0, 6.0, 3.0]
    assert w(lone, np.array([15]), 0.0, 5).tolist() == [1]
    lone[10:21] = [0, 0, 1, 4, 5, 6, 5, 4, 1, 0, 0]
    assert w(lone, np.array([15]), 0.0, 5).tolist() == [5]


def _edge_case(height, width):
    """R peaks 4 high and 2 samples wide at half height over a median of 0;
    a plateau of ``height`` and ``width`` samples from sample 1."""
    data = np.zeros(200)
    for r in (60, 100, 140):
        data[r:r + 2] = 4.0
    data[1:1 + width] = height
    return data, np.array([1 + width // 2, 60, 100, 140])


@pytest.mark.parametrize("height, width, kept", [
    (2.0, 5, True),     # exactly half as high: not lower than half
    (1.0, 4, True),     # exactly twice as wide: not wider than twice
    (1.0, 5, False),    # lower than half and wider than twice: a wave of a heartbeat outside the data
    (3.0, 5, True),     # wide but more than half as high: a heartbeat
    (1.0, 2, True),     # low but as narrow as the heartbeats: an R wave made smaller
    (1.0, 3, True),     # low, wider but not twice as wide
])
def test_an_edge_peak_is_left_out_only_when_both_lower_than_half_and_wider_than_twice(height, width, kept):
    data, peaks = _edge_case(height, width)
    out = ee.without_edge_waves(data, peaks, 20)
    assert (int(peaks[0]) in out.tolist()) is kept and out.dtype.kind == "i"
    assert {60, 100, 140} <= set(out.tolist())


@pytest.mark.parametrize("at, kept", [(20, True), (19, False), (280, False), (279, True)])
def test_the_ends_are_within_the_distance(at, kept):
    """"Within the distance": a sample number below it from the start, at or
    above the length less it from the end; a broad heartbeat in between, as
    high as the others, is not looked at."""
    data = np.zeros(300)
    for r in (100, 200):
        data[r] = 4.0
    data[148:153] = [3.0, 3.0, 4.0, 3.0, 3.0]
    data[at - 4:at + 5] = 1.0
    out = ee.without_edge_waves(data, np.array(sorted({at, 100, 150, 200})), 20)
    assert (at in out.tolist()) is kept and {100, 150, 200} <= set(out.tolist())
    assert ee.without_edge_waves(data, [], 20).dtype.kind == "i"


def test_a_type_s_name_is_said_as_given_when_the_words_do_not_know_it(capsys):
    flat = [ee.Avg_artif(name="a", artif_data=np.zeros(5))]
    assert ee.unranked_type_note("csd", "EOG", flat).startswith("No csd is ranked against the mean EOG wave")
    assert ee.with_type_notes("T", {"mag": "A.", "grad": "", "eeg": "B."}) == "T<br><br>A.<br><br>B."


def test_the_alignment_score_of_no_correlation_is_nan_without_a_warning():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isnan(ee.alignment_score([ee.Avg_artif(name="a", artif_data=np.zeros(3), corr_coef=float("nan"))]))


def test_every_shift_between_a_channel_point_and_a_wave_peak_is_tried_once():
    """The channels peaking at 40 and 50 (samples), the wave at 40 and 50 (and
    the dip between them): every difference of a point and a peak, once."""
    chs = [_bump(0.0, 4.0), _bump(0.02, 3.0)]
    wave = np.exp(-0.5 * (_T / 0.004) ** 2) + 0.9 * np.exp(-0.5 * ((_T - 0.02) / 0.004) ** 2)
    shifted = ee.align_mean_rwave(wave, chs, -0.08, 0.08)
    found = [next(k for k in range(-40, 41) if np.array_equal(np.roll(wave, k), s)) for s in shifted]
    points, peaks = ee.find_t0_channels(chs, -0.08, 0.08), ee.find_t0_mean(wave)
    assert points == [40, 50] and 40 in peaks and 50 in peaks
    # Two pairs give one sum and two shifts (40 on 50: -10, 50 on 40: +10): each shift is there, once.
    assert sorted(found) == sorted({c - m for c in points for m in peaks}) and 10 in found and -10 in found


@pytest.mark.parametrize("kind", ["ECG", "EOG"])
def test_a_plugin_s_mean_wave_is_aligned_for_ecg_and_left_as_given_for_eog(meg, kind):
    """A plugin's ECG mean wave given 10 samples off the heartbeat is
    shifted back onto it, the channels carrying it correlating above 0.9;
    an EOG mean wave is used as given."""
    with contextlib.redirect_stdout(io.StringIO()):
        use, _s, _n, data, beats, _p = ee.get_ECG_data_choose_method(meg.raw, meg.settings["ECG"], reconstruct=False)
        internal = meg.internal["ECG"]
        tmin, tmax = internal["ecg_epoch_tmin"], internal["ecg_epoch_tmax"]
        _good, _w, wave, _t = ee.check_mean_wave(data, "ECG", beats, tmin, tmax, meg.raw.info["sfreq"], internal,
                                                 meg.settings["ECG"]["thresh_lvl_peakfinder"])
        given = np.roll(wave, 10)
        ranked, shifted, notes = refs._rank_against(
            meg.raw, kind, beats, given, channels=meg.channels, chs_by_lobe=copy.deepcopy(meg.lobes),
            m_or_g_chosen=["mag"], tmin=tmin, tmax=tmax, params_internal=internal,
            thresh_lvl_peakfinder=meg.settings["ECG"]["thresh_lvl_peakfinder"], gaussian_sigma=4)
    with_heart = {name for k, name in enumerate(synth.meg_names()[0]) if k % 3}
    carriers = [c for c in ranked["mag"] if c.name in with_heart]
    assert len(carriers) == len(with_heart)
    if kind == "ECG":
        assert abs(int(np.argmax(shifted)) - int(np.argmax(wave))) <= 1
        assert all(abs(c.corr_coef) > 0.9 for c in carriers)
    else:
        assert np.array_equal(shifted, given) and notes == {"mag": ""}


# ── one flat channel in a type that varies (C3.2) ──────────────────────────

def _without(meg, name):
    """The fixture's channels and areas without the channel ``name``."""
    channels = {k: [n for n in v if n != name] for k, v in meg.channels.items()}
    lobes = copy.deepcopy(meg.lobes)
    for kind in lobes:
        lobes[kind] = {area: [ch for ch in chs if ch.name != name] for area, chs in lobes[kind].items()}
    return channels, lobes


@pytest.mark.parametrize("m_or_g", ["mag", "grad"])
@pytest.mark.parametrize("kind", ["ECG", "EOG"])
def test_one_flat_channel_is_not_ranked_said_and_the_others_ranked_as_without_it(meg, kind, m_or_g):
    """A flat channel in a type that varies has no correlation (scipy's r is
    NaN, with a ConstantInputWarning, and the NaN reached the SimpleMetrics
    JSON): it is not ranked, its place in the ranking block says why, the
    notes and the log say it, and the other channels are ranked exactly as
    when the channel is not there."""
    main = refs._ecg_main if kind == "ECG" else refs._eog_main
    flat = meg.channels[m_or_g][1]
    raw = meg.raw.copy()
    raw._data[raw.ch_names.index(flat)] = 1e-13
    with warnings.catch_warnings():
        warnings.simplefilter("error", stats.ConstantInputWarning)
        warnings.filterwarnings("error", "invalid value", RuntimeWarning)
        with contextlib.redirect_stdout(io.StringIO()) as said:
            derivs, simple, text, *_ = main(raw, *_main_inputs(meg, kind))
    channels, lobes = _without(meg, flat)
    with contextlib.redirect_stdout(io.StringIO()):
        _d, without, *_ = main(meg.raw.copy(), meg.settings[kind], meg.internal[kind], channels, lobes,
                               ["mag", "grad"], [])
    key = f"all_channels_ranked_by_{kind}_contamination_level"
    block, other = simple[key][m_or_g], without[key][m_or_g]
    assert block["details"] == other["details"] and list(block["details"]) == list(other["details"])
    assert block["not_ranked"] == {flat: ee.NOT_RANKED_FLAT} and "not_ranked" not in other
    json.dumps(simple[key], allow_nan=False)                           # no NaN left for the JSON file
    events = "heartbeats" if kind == "ECG" else "blinks"
    sentence = (f"{flat} is not ranked against the mean {kind} wave: flat at the {events} (the average over them "
                f"does not vary, so it has no correlation with the wave).")
    assert text.endswith(f"<br><br>{sentence}") and f"___MEGqc___: {sentence}" in said.getvalue()
    table = next(d.content for d in derivs if d.name == f"{kind}s")
    row = table[table["Name"] == flat].iloc[0]
    assert row[f"{kind.lower()}_corr_coeff"] is None and row[f"{kind.lower()}_similarity_score"] is None
    assert row[f"{kind.lower()}_amplitude_ratio"] == 0.0


def test_flat_channels_are_named_together_and_a_varying_type_has_no_sentence():
    wave = np.sin(np.linspace(0, 3, 9))
    chs = [ee.Avg_artif(name=n, artif_data=np.full(9, 2.0) if n != "C" else wave) for n in "ABC"]
    assert ee.flat_channels_note("ECG", chs).startswith("A and B are not ranked against the mean ECG wave: flat at "
                                                        "the heartbeats")
    assert ee.flat_channels_note("EOG", chs[2:]) == ""
    three = [ee.Avg_artif(name=n, artif_data=np.zeros(9)) for n in "XYZ"] + chs[2:]
    assert ee.flat_channels_note("EOG", three).startswith("X, Y and Z are not ranked against the mean EOG wave: "
                                                          "flat at the blinks")
    assert ee.is_flat(np.full(4, 3.0)) and not ee.is_flat([0.0, 1e-30]) and ee.is_flat([1.0, np.nan])


def test_the_ranking_block_ranks_by_the_size_of_r_and_leaves_the_flat_out():
    def ch(name, r):
        return SimpleNamespace(name=name, corr_coef=r, p_value=None if r is None else 0.01)
    block = ee.make_dict_global_ECG_EOG([ch("A", 0.2), ch("F", None), ch("B", -0.9), ch("G", None)],
                                        "correlation_recorded")
    assert list(block["details"].items()) == [("B", [-0.9, 0.01]), ("A", [0.2, 0.01])]
    assert block["not_ranked"] == {"F": ee.NOT_RANKED_FLAT, "G": ee.NOT_RANKED_FLAT}
    assert "not_ranked" not in ee.make_dict_global_ECG_EOG([ch("A", 0.2)], "correlation_megnet")


# ── an ECG channel without a heartbeat (C3.3) ──────────────────────────────

@pytest.mark.parametrize("signal", [np.zeros(5000), np.r_[np.full(4990, 1.0), np.linspace(1.0, 0.0, 10)]],
                         ids=["flat", "no peak above the threshold"])
def test_a_channel_without_a_peak_is_said_without_numpy_warnings(signal):
    """No peak above the mean + 0.6 std: the conditions are about peaks, so
    none is judged (before, np.std of no peaks warned three times and gave
    NaN, and a flat channel's scaling divided 0 by 0)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with contextlib.redirect_stdout(io.StringIO()) as said:
            ecg_eval, peaks = ee.check_3_conditions(signal, 500, "ECG", 3, 0.05, 0.6)
    assert len(peaks) == 0 and ecg_eval == {"similar_ampl": None, "no_breaks": None, "no_bursts": None}
    assert "No peak rises above the mean + 0.6 standard deviations of the channel." in said.getvalue()
    assert ee.conditions_words(ecg_eval, "ECG", 0, 0.6) == (
        " \n - No heartbeat found: no peak rises above the mean + 0.6 standard deviations of the channel, so the "
        "amplitudes of its peaks, breaks and bursts are not judged.\n")
    assert "No blink found" in ee.conditions_words(ecg_eval, "EOG", 0, 0.6)


def test_the_conditions_of_a_channel_with_peaks_are_said_as_before():
    found = {"similar_ampl": True, "no_breaks": False, "no_bursts": True}
    assert ee.conditions_words(found, "ECG", 3, 0.6) == (
        " \n - Peaks have similar amplitude: True \n - No breaks (too long distances between peaks): False \n - "
        "No bursts (too short distances between peaks): True\n")


def _lead_raw(values, name="ECG1", kind="ecg", meg=False):
    names, types, data = [name], [kind], [values]
    if meg:
        names, types = names + ["MEG0111"], types + ["mag"]
        data = data + [np.random.default_rng(0).normal(size=len(values)) * 1e-12]
    return mne.io.RawArray(np.array(data), mne.create_info(names, 500.0, types), verbose=False)


@pytest.mark.parametrize("drop", [True, False])
def test_a_recorded_ecg_without_a_heartbeat_says_so_and_is_dropped_or_kept_as_a_noisy_one(drop):
    raw = _lead_raw(np.zeros(5000), meg=True)
    params = {"n_breaks_bursts_allowed_per_10min": 3, "allowed_range_of_peaks_stds": 0.05, "height_multiplier": 0.6,
              "drop_bad_ch": drop}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with contextlib.redirect_stdout(io.StringIO()):
            method, text, name, _data, events, words, problems = ee._recorded_ecg(raw, params, ["ECG1"])
    assert name == "ECG1" and len(events) == 0 and "No heartbeat found" in words
    assert problems == [ee.LEAD_WITHOUT_HEARTBEAT]
    if drop:      # dropped, the ECG then reconstructed from the magnetometers, as for a noisy channel
        assert method == "correlation_reconstructed" and "ECG1" not in raw.ch_names
        assert text.startswith(ee.NO_HEARTBEAT + ": it was dropped from the analysis.")
    else:
        assert method == "correlation_recorded" and "ECG1" in raw.ch_names
        assert text.startswith(ee.NO_HEARTBEAT + ", but drop_bad_ch=False so recorded ECG is still used")
    assert "too noisy" not in text


def test_an_eeg_recording_s_ecg_found_by_name_without_a_heartbeat_says_so():
    raw = _lead_raw(np.zeros(5000), name="EKG1", kind="eeg")
    params = {"n_breaks_bursts_allowed_per_10min": 3, "allowed_range_of_peaks_stds": 0.05, "height_multiplier": 0.6}
    with contextlib.redirect_stdout(io.StringIO()):
        method, text, *_ = ee._ecg_by_common_name(raw, params)
    assert method == "no_ecg" and text.startswith("ECG channel EKG1 was found by name but no heartbeat was found in "
                                                  "it. ECG metric cannot be computed")
    noisy = _lead_raw(np.random.default_rng(1).normal(size=5000), name="EKG1", kind="eeg")
    with contextlib.redirect_stdout(io.StringIO()):
        assert "was found by name but is too noisy." in ee._ecg_by_common_name(noisy, params)[1]


def test_gqi1_judges_an_ecg_without_a_heartbeat_as_the_noisy_one_it_was_called_before():
    from meg_qc.calculation.metrics.summary_report_GQI import _is_noisy
    assert _is_noisy((ee.NO_HEARTBEAT + ": it was dropped").lower())
    assert _is_noisy("ecg channel ekg1 was found by name but no heartbeat was found in it.")


# ── MNE's ECG filter fitted to the data (C3.5) ─────────────────────────────

@pytest.mark.parametrize("sfreq", [250.0, 600.0, 800.0, 1000.0, 1200.0, 2000.0])
def test_the_ecg_filter_is_mne_s_own_and_never_longer_than_the_data(sfreq):
    """MNE's find_ecg_events filters with "10s", forward and back, which it
    makes the next power of two of 10 s of samples: kept for data at least
    that long, cut to the data's length below it."""
    with mne.utils.use_log_level("ERROR"):
        mne_s = len(mne.filter.create_filter(np.zeros((1, 2 ** 17)), sfreq, 5.0, 35.0, filter_length="10s",
                                             l_trans_bandwidth=0.5, h_trans_bandwidth=0.5, phase="zero-double",
                                             fir_window="hann", fir_design="firwin2"))
    assert ee.physio_leads.ecg_filter_length(10 ** 7, sfreq) == mne_s
    assert ee.physio_leads.ecg_filter_length(int(10 * sfreq) + 1, sfreq) == int(10 * sfreq) + 1


def test_heartbeat_epochs_are_mne_s_ecg_epochs_where_its_filter_fits(meg):
    """On data longer than MNE's filter (60 s here) the epochs are
    create_ecg_epochs' own, event for event and value for value."""
    picks, (tmin, tmax) = meg.channels["mag"], (-0.04, 0.04)
    ours = refs.heartbeat_epochs(meg.raw, "ECG063", picks, tmin, tmax)
    with mne.utils.use_log_level("ERROR"):
        theirs = mne.preprocessing.create_ecg_epochs(meg.raw, ch_name="ECG063", picks=picks, tmin=tmin, tmax=tmax)
    np.testing.assert_array_equal(ours.events, theirs.events)
    np.testing.assert_array_equal(ours.get_data(), theirs.get_data())
    assert ours.ch_names == theirs.ch_names


def test_a_ten_second_recording_s_heartbeats_are_found_without_mne_s_filter_warning(meg):
    """A 10 s recording (the golden G1 and G5): MNE's 16,384-tap filter at
    1,000 Hz (8,192 here at 500 Hz) is longer than its 5,000 samples, and MNE
    warned "distortion is likely"; the filter now fits the data, and the
    heartbeats are still found."""
    short = meg.raw.copy().crop(0, 9.998)
    assert short.n_times < ee.physio_leads.ecg_filter_length(10 ** 7, short.info["sfreq"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with contextlib.redirect_stdout(io.StringIO()):
            epochs = refs.heartbeat_epochs(short, "ECG063", meg.channels["mag"], -0.04, 0.04)
            name, _bad, data, peaks, _words, problems = ee.reconstruct_ecg_and_check(short, 3, 0.14, 0.6)
            events, _sign = refs._reference_events(short.get_data(picks=["ECG063"])[0], "ECG", 500.0)
    assert len(epochs) >= 8 and len(data) == short.n_times and len(peaks) >= 8 and len(events) >= 8
    assert problems == []
    with pytest.warns(RuntimeWarning, match="longer than the signal"):           # MNE's own length
        mne.preprocessing.find_ecg_events(short, ch_name="ECG063", verbose=False)


def test_without_heartbeats_heartbeat_epochs_say_so_as_mne_does(meg):
    raw = meg.raw.copy()
    raw._data[raw.ch_names.index("ECG063")] = 0.0
    with pytest.raises(ValueError, match="^No ECG events could be found.$"):
        refs.heartbeat_epochs(raw, "ECG063", meg.channels["mag"], -0.04, 0.04)


# ── what the report says of the ECG lead and its reconstruction, word for word (C3b) ──

_LEAD_SETTINGS = {"n_breaks_bursts_allowed_per_10min": 3, "allowed_range_of_peaks_stds": 0.05,
                  "height_multiplier": 0.6}
#: A lead's three conditions as the report says them, and the words for a lead without a peak.
_CONDITIONS = (" \n - Peaks have similar amplitude: {} \n - No breaks (too long distances between peaks): {} \n - "
               "No bursts (too short distances between peaks): {}\n")
_NO_PEAK = (" \n - No {} found: no peak rises above the mean + 0.6 standard deviations of the channel, so the "
            "amplitudes of its peaks, breaks and bursts are not judged.\n")


def _lead(kind):
    """A lead's signal in volts: regular heartbeats, heartbeats of unlike
    heights with breaks and bursts (noisy), or no peak at all."""
    if kind == "regular":
        return 1e-3 * _beats(np.arange(0.5, 59.5, 0.8))
    if kind == "noisy":
        times = [s + k * 0.8 for s in np.arange(0.5, 30.0, 6.4) for k in range(4)] + list(np.arange(31.0, 59.0, 0.55))
        return 1e-3 * _beats(times, heights=np.random.default_rng(0).uniform(0.3, 1.0, len(times)))
    return np.zeros(30000)


@pytest.mark.parametrize("signal, kind, words", [
    ("regular", "ECG", "Overall good ECG channel: ECG1:" + _CONDITIONS.format(True, True, True)),
    ("noisy", "ECG", "Overall bad ECG channel: ECG1:" + _CONDITIONS.format(False, False, False)),
    ("flat", "ECG", "Overall bad ECG channel: ECG1:" + _NO_PEAK.format("heartbeat")),
    ("noisy", "EOG", "Overall bad EOG channel: EOG1:" + _CONDITIONS.format(False, True, False)),
    ("flat", "EOG", "Overall bad EOG channel: EOG1:" + _NO_PEAK.format("blink")),
])
def test_the_check_of_a_recorded_lead_is_said_word_for_word(signal, kind, words):
    """The words of a lead's check, which the report shows after the ECG
    text: its verdict, then its three conditions, or for a lead without a
    peak that none was found above the mean + height_multiplier standard
    deviations (no blink for an EOG lead, which the check also takes)."""
    raw = _lead_raw(_lead(signal), name=f"{kind}1", kind=kind.lower())
    with contextlib.redirect_stdout(io.StringIO()):
        bad, _data, peaks, said = ee.detect_noisy_ecg(raw, f"{kind}1", kind, 3, 0.05, 0.6)
    assert said == words and bad == {f"{kind}1": "good" if signal == "regular" else "bad"}
    assert (len(peaks) == 0) == (signal == "flat")


_DROPPED = " dropped from the analysis. Consider checking the quality of the ECG channel on your recording device. <br>"
_KEPT = ", but drop_bad_ch=False so recorded ECG is still used for heartbeat detection. <br>"


@pytest.mark.parametrize("signal, drop, said", [
    ("regular", True, "ECG1 is used to identify heartbeats. <br>Overall good ECG channel: ECG1:"
     + _CONDITIONS.format(True, True, True).replace("\n", "<br>")),
    ("noisy", False, "ECG channel data is noisy" + _KEPT + "Overall bad ECG channel: ECG1:"
     + _CONDITIONS.format(False, False, False).replace("\n", "<br>")),
    ("flat", False, "No heartbeat was found in the ECG channel" + _KEPT + "Overall bad ECG channel: ECG1:"
     + _NO_PEAK.format("heartbeat").replace("\n", "<br>")),
    ("noisy", True, "ECG channel data is too noisy and was" + _DROPPED),
    ("flat", True, "No heartbeat was found in the ECG channel: it was" + _DROPPED),
])
def test_the_report_says_what_became_of_the_recorded_ecg_word_for_word(signal, drop, said):
    """The ECG text of the report for a recorded lead: used; kept although
    noisy or without a heartbeat (drop_bad_ch=False), with its check; or
    dropped, which the reconstruction's own words then follow."""
    raw = _lead_raw(_lead(signal), meg=True)
    with contextlib.redirect_stdout(io.StringIO()):
        method, text, *_ = ee.get_ECG_data_choose_method(raw, dict(_LEAD_SETTINGS, drop_bad_ch=drop))
    if drop and signal != "regular":
        assert text.startswith(said + "The ECG is reconstructed from the magnetometers. <br>Overall ")
        assert method in ("correlation_reconstructed", "reconstructed-bad") and "ECG1" not in raw.ch_names
    else:
        assert text == said and method == "correlation_recorded"


_FLAT_SOURCE = (" \n - No heartbeat: the {} it is reconstructed from are flat (their average does not vary), so it "
                "holds only the rounding of the filter; its peaks, breaks and bursts are not judged.\n")


@pytest.mark.parametrize("flat", [None, 0.0, 3e-12], ids=["heartbeats", "MEG channels at zero",
                                                           "MEG channels held at one value"])
def test_the_report_says_the_check_of_the_reconstructed_ecg_word_for_word(meg, flat):
    """MNE's ECG reconstructed from the magnetometers, with its check: the
    synthetic heartbeats pass it. Magnetometers that are flat give an ECG
    without a heartbeat, said so (C4.3): held at one value other than zero
    they gave an ECG made of the filter's rounding, whose "peaks" the three
    conditions judged (the verdict bad, but the words those of peaks)."""
    raw = meg.raw.copy().drop_channels(["ECG063", "EOG061"])
    if flat is not None:
        raw._data[:] = flat
    with contextlib.redirect_stdout(io.StringIO()):
        method, text, name, _data, events, problems = ee._reconstructed_ecg(raw, _LEAD_SETTINGS)
    words = _CONDITIONS.format(True, True, True) if flat is None else _FLAT_SOURCE.format("magnetometers")
    assert name == "Reconstructed_ECG_ch" and (len(events) == 0) == (flat is not None)
    assert method == ("correlation_reconstructed" if flat is None else "reconstructed-bad")
    assert text == ("The ECG is reconstructed from the magnetometers. <br>Overall "
                    + ("good" if flat is None else "bad") + " Reconstructed_ECG_ch :" + words.replace("\n", "<br>"))
    assert problems == ([] if flat is None else [ee.RECONSTRUCTION_FLAT])


def test_an_ecg_reconstructed_from_flat_gradiometers_says_so_and_names_them(meg):
    """Without magnetometers MNE reconstructs from the gradiometers, and the
    words name them."""
    raw = meg.raw.copy().pick(meg.channels["grad"])
    raw._data[:] = 2e-11
    with contextlib.redirect_stdout(io.StringIO()):
        method, text, _name, _data, events, problems = ee._reconstructed_ecg(raw, _LEAD_SETTINGS)
    assert method == "reconstructed-bad" and len(events) == 0 and problems == [ee.RECONSTRUCTION_FLAT]
    assert text == ("The ECG is reconstructed from the gradiometers. <br>Overall bad Reconstructed_ECG_ch :"
                    + _FLAT_SOURCE.format("gradiometers").replace("\n", "<br>"))
    assert ee.reconstruction_source(raw)[0] == "grad" and ee.reconstruction_source(meg.raw)[0] == "mag"


def test_a_reconstruction_that_fails_its_conditions_is_recorded_as_such(meg, monkeypatch):
    monkeypatch.setattr(ee, "check_3_conditions", lambda *a: (
        {"similar_ampl": False, "no_breaks": True, "no_bursts": True}, np.array([100, 600])))
    raw = meg.raw.copy().drop_channels(["ECG063", "EOG061"])
    with contextlib.redirect_stdout(io.StringIO()):
        method, text, _name, _data, events, problems = ee._reconstructed_ecg(raw, _LEAD_SETTINGS)
    assert method == "reconstructed-bad" and list(events) == [100, 600]
    assert problems == [ee.RECONSTRUCTION_FAILED] and "Peaks have similar amplitude: False" in text


def test_the_flat_average_is_that_of_the_channels_mne_reconstructs_from_over_the_data_it_reads(meg):
    """One magnetometer varying makes the average vary; the gradiometers and
    the bad channels MNE leaves out do not; nor does a span marked bad."""
    raw = meg.raw.copy()
    mags = mne.pick_types(raw.info, meg="mag")
    raw._data[mags] = 1e-12
    kind, picks = ee.reconstruction_source(raw)
    assert kind == "mag" and list(picks) == list(mags) and ee.flat_average(raw, picks)
    raw._data[mne.pick_types(raw.info, meg="grad")[0], :100] = 5e-11          # a gradiometer: not read
    assert ee.flat_average(raw, ee.reconstruction_source(raw)[1])
    raw._data[mags[0], :100] = 3e-12                                         # a span of one magnetometer ...
    assert not ee.flat_average(raw, ee.reconstruction_source(raw)[1])
    raw.set_annotations(mne.Annotations([0.0], [1.0], ["BAD_span"]))          # ... marked bad
    assert ee.flat_average(raw, ee.reconstruction_source(raw)[1])
    raw.set_annotations(None)
    raw.info["bads"] = [raw.ch_names[mags[0]]]                              # ... a bad channel
    assert ee.flat_average(raw, ee.reconstruction_source(raw)[1])


# ── the heartbeat epochs as MNE makes them, on what a recording can hold (C3b) ──

def test_heartbeat_epochs_are_mne_s_with_a_projector_not_applied_and_a_bad_mark(meg):
    """create_ecg_epochs' epochs on a recording with an SSP projector it has
    not applied and a BAD mark, event for event and value for value: the
    data as recorded (an unapplied projector stays unapplied; [GENERAL]
    apply_projectors applies it to the recording before every measure when
    asked, decision 20 (1)), and no epoch that touches the mark."""
    raw, mags = meg.raw.copy(), meg.channels["mag"]
    raw.add_proj([mne.Projection(data=dict(nrow=1, ncol=len(mags), row_names=None, col_names=mags,
                                           data=np.ones((1, len(mags))) / np.sqrt(len(mags))),
                                 active=False, desc="test", kind=1, explained_var=None)])
    raw.set_annotations(mne.Annotations([20.0], [10.0], ["BAD_test"]))
    with mne.utils.use_log_level("ERROR"):
        ours = refs.heartbeat_epochs(raw, "ECG063", mags, -0.5, 0.5)
        theirs = mne.preprocessing.create_ecg_epochs(raw, ch_name="ECG063", picks=mags, tmin=-0.5, tmax=0.5)
    assert ours.drop_log == theirs.drop_log and sum("BAD_test" in d for d in ours.drop_log) >= 2
    np.testing.assert_array_equal(ours.events, theirs.events)
    np.testing.assert_array_equal(ours.get_data(), theirs.get_data())
    assert not ours.info["projs"][0]["active"]
    projected = ours.copy().apply_proj().get_data()
    assert np.max(np.abs(projected - ours.get_data())) > 0.1 * np.max(np.abs(ours.get_data()))


def test_the_heartbeat_epochs_hold_only_the_channels_of_the_type_ranked(meg, monkeypatch):
    """Each type's epochs at the heartbeats hold that type's channels only:
    epochs of every channel, made once per type, would hold three times a
    MEGIN recording's magnetometers (306 channels for 102) and spend the
    memory for nothing (MEEGqc keeps a memory guard)."""
    original, held = refs.heartbeat_epochs, []

    def spy(*args, **kwargs):
        epochs = original(*args, **kwargs)
        held.append(epochs.ch_names)
        return epochs

    monkeypatch.setattr(refs, "heartbeat_epochs", spy)
    with contextlib.redirect_stdout(io.StringIO()):
        refs._ecg_main(meg.raw.copy(), *_main_inputs(meg, "ECG"))
    assert held == [meg.channels["mag"], meg.channels["grad"]]


def test_a_plugin_reference_s_heartbeats_are_found_without_mne_s_lines_in_the_log():
    """MNE logs at INFO unless told otherwise, and MEEGqc's calculation log
    keeps what is printed: the heartbeats of a plugin's reference are found
    with MNE's warnings only, not its 'Using channel ECG' and filter lines."""
    sfreq = 250.0
    signal = synth.heartbeat(np.arange(int(60 * sfreq)) / sfreq)[0]
    with mne.utils.use_log_level("INFO"), mne.utils.catch_logging() as log:
        events, sign = refs._reference_events(signal, "ECG", sfreq)
    assert abs(len(events) - 71) <= 1 and sign == 1.0 and log.getvalue() == ""
