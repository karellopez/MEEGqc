"""What went wrong in finding an ECG or EOG reference, as its record lists
it (``reference_problems``, step C4.4), and GQI 1 reading that record.

Up to C4 GQI 1 judged a reference noisy by words in the SimpleMetrics
block's description (``summary_report_GQI._is_noisy``), so any rewording
changed GQI 1 silently. Every path of the ECG and EOG analyses is run here
on a synthetic recording: each writes its problems, and GQI 1's verdict
from them is the verdict the words of the description the same path
writes give (the word test stays for records written before the key)."""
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
from meg_qc.calculation.metrics import summary_report_GQI as gqi

_spec = importlib.util.spec_from_file_location("synthetic_meeg", Path(__file__).parent / "fixtures" / "synthetic_meeg.py")
synth = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(synth)

KEY = ee.REFERENCE_PROBLEMS


@pytest.fixture(scope="module")
def meg(tmp_path_factory):
    path = synth.recording(str(tmp_path_factory.mktemp("problems") / "sub-01_task-x_meg.fif"))
    settings, internal = synth.settings()
    channels, lobes = synth.prepared(path)
    raw = mne.io.read_raw_fif(path, preload=True, verbose=False)
    return SimpleNamespace(raw=raw, channels=channels, lobes=lobes, settings=settings, internal=internal)


class _Plugin:
    """A plugin's reference (as meg_qc.calculation.references.SyntheticReference
    offers it): ``signal`` its ECG and EOG, standing in when needed."""

    source, label, lowpass_h_freq = "fake", "Fake", {"ECG": 40.0, "EOG": 20.0}

    def __init__(self, signal, use="fallback"):
        self._signal, self.use = signal, {"ECG": use, "EOG": use}
        self.status, self.reason = "not run", ""

    def requested(self, kind):
        return True

    def stands_in(self, kind):
        return True

    def beside(self, kind):
        return self.use[kind] == "always"

    @property
    def computed(self):
        return self.status != "not run"

    def ensure(self):
        self.status = "ok"
        return self

    def signal(self, kind):
        return SimpleNamespace(signal=self._signal, component_ids=[0], component_probs=[0.9],
                               description="component 0") if self.computed else None

    def channel_name(self, kind):
        return f"{self.label}_{kind}"

    @property
    def method(self):
        return f"correlation_{self.source}"


def _measured(meg, raw, kind, references=(), **settings):
    """The ECG or EOG analysis of ``raw`` as the calculation runs it: its
    SimpleMetrics block."""
    main = refs._ecg_main if kind == "ECG" else refs._eog_main
    with contextlib.redirect_stdout(io.StringIO()):
        return refs._measured_with_references(
            main, raw, kind, dict(meg.settings[kind], **settings), meg.internal[kind], meg.channels,
            copy.deepcopy(meg.lobes), ["mag", "grad"], list(references))[1]


def _with(meg, *, ecg=None, eog=None, mags=None, drop=()):
    """The recording with its ECG, EOG or magnetometers replaced, or channels dropped."""
    raw = meg.raw.copy()
    for name, values in (("ECG063", ecg), ("EOG061", eog)):
        if values is not None:
            raw._data[raw.ch_names.index(name)] = values
    if mags is not None:
        raw._data[mne.pick_types(raw.info, meg="mag")] = mags
    return raw.drop_channels(list(drop)) if drop else raw


def _noisy(n):
    """A lead with heartbeats of unlike heights, breaks and bursts (fails the three conditions)."""
    t = np.arange(n) / 500.0
    times = [s + k * 0.8 for s in np.arange(0.5, 30.0, 6.4) for k in range(4)] + list(np.arange(31.0, 59.0, 0.55))
    heights = np.random.default_rng(0).uniform(0.3, 1.0, len(times))
    return 1e-3 * sum(h * np.exp(-0.5 * ((t - b) / 0.01) ** 2) for h, b in zip(heights, times))


def _verdicts(block, kind):
    """GQI 1's verdict from the record, and the verdict the words of its description give."""
    return gqi.noisy_reference(block, kind), gqi._is_noisy(str(block.get("description", "")).lower())


def _ecg_cases(meg):
    n = meg.raw.n_times
    heart = meg.raw.get_data(picks=["ECG063"])[0]
    return {
        "recorded": (_with(meg), {}, (), []),
        "noisy lead dropped, reconstructed": (_with(meg, ecg=_noisy(n)), {}, (), [ee.LEAD_TOO_NOISY]),
        "lead without heartbeat dropped, reconstructed": (_with(meg, ecg=np.zeros(n)), {}, (),
                                                          [ee.LEAD_WITHOUT_HEARTBEAT]),
        "noisy lead used": (_with(meg, ecg=_noisy(n)), {"drop_bad_ch": False}, (), None),
        "lead without heartbeat used": (_with(meg, ecg=np.zeros(n)), {"drop_bad_ch": False}, (),
                                        [ee.LEAD_WITHOUT_HEARTBEAT]),
        "no lead, reconstructed": (_with(meg, drop=["ECG063"]), {}, (), []),
        "no lead, flat magnetometers": (_with(meg, mags=2e-12, drop=["ECG063"]), {}, (), [ee.RECONSTRUCTION_FLAT]),
        "noisy lead, flat magnetometers": (_with(meg, ecg=_noisy(n), mags=2e-12), {}, (),
                                           [ee.LEAD_TOO_NOISY, ee.RECONSTRUCTION_FLAT]),
        "noisy lead, a plugin stands in": (_with(meg, ecg=_noisy(n)), {}, (_Plugin(heart),), [ee.LEAD_TOO_NOISY]),
        "no lead, a plugin stands in": (_with(meg, drop=["ECG063"]), {}, (_Plugin(heart),), []),
        "noisy lead, the plugin fails, reconstructed": (_with(meg, ecg=_noisy(n)), {}, (_Plugin(np.zeros(n)),),
                                                        [ee.LEAD_TOO_NOISY, ee.PLUGIN_FAILED]),
        "noisy lead, the plugin fails, flat magnetometers": (
            _with(meg, ecg=_noisy(n), mags=2e-12), {}, (_Plugin(np.zeros(n)),),
            [ee.LEAD_TOO_NOISY, ee.PLUGIN_FAILED, ee.RECONSTRUCTION_FLAT]),
    }


_ECG_NOISY = {"lead without heartbeat used": True, "noisy lead, flat magnetometers": True,
              "noisy lead, a plugin stands in": True, "noisy lead, the plugin fails, flat magnetometers": True}


@pytest.mark.parametrize("case", list(_ECG_NOISY) + [
    "recorded", "noisy lead dropped, reconstructed", "lead without heartbeat dropped, reconstructed",
    "noisy lead used", "no lead, reconstructed", "no lead, flat magnetometers", "no lead, a plugin stands in",
    "noisy lead, the plugin fails, reconstructed"])
def test_every_ecg_path_records_its_problems_and_gqi1_judges_them_as_its_words(meg, case):
    raw, settings, plugins, problems = _ecg_cases(meg)[case]
    block = _measured(meg, raw, "ECG", plugins, **settings)
    if problems is not None:
        assert block[KEY] == problems
    else:         # noisy and used: its mean heartbeat may fail its shape check too
        assert block[KEY][0] == ee.LEAD_NOISY_USED and set(block[KEY][1:]) <= {ee.MEAN_WAVE_SHAPE}
    record, words = _verdicts(block, "ECG")
    assert record == words == (_ECG_NOISY.get(case, False) or block[KEY][1:] == [ee.MEAN_WAVE_SHAPE])


def test_a_mean_heartbeat_of_an_unexpected_shape_is_recorded_and_noisy(meg, monkeypatch):
    monkeypatch.setattr(refs, "check_mean_wave", lambda *a: (False, " Mean events of ECG channel does not have "
                                                                     "expected shape.", np.zeros(5), np.zeros(5)))
    block = _measured(meg, _with(meg), "ECG")
    assert block[KEY] == [ee.MEAN_WAVE_SHAPE] and _verdicts(block, "ECG") == (True, True)


@pytest.fixture(scope="module")
def eeg(tmp_path_factory):
    """An EEG recording whose channel named ECG (typed EEG) carries the heartbeats, and one without it."""
    folder = tmp_path_factory.mktemp("problems_eeg")
    out = {}
    for name in ("ECG", None):
        path = synth.recording(str(folder / f"sub-{name or 'none'}_task-x_eeg.fif"), meg=False, ecg=False,
                               eeg_ecg_name=name)
        channels, lobes = synth.prepared(path)
        out[name] = SimpleNamespace(raw=mne.io.read_raw_fif(path, preload=True, verbose=False), channels=channels,
                                    lobes=lobes)
    return out


@pytest.mark.parametrize("lead, problems, noisy", [
    ("regular", [], False), ("noisy", [ee.LEAD_TOO_NOISY], True), ("flat", [ee.LEAD_WITHOUT_HEARTBEAT], True),
    ("none", [], False)])
def test_an_eeg_recording_s_ecg_found_by_its_name(meg, eeg, lead, problems, noisy):
    """An EEG recording: its ECG found by its name, used when good; too
    noisy or without a heartbeat it is left unused, and no ECG can be
    reconstructed (no MEG channel)."""
    rec = eeg[None if lead == "none" else "ECG"]
    raw = rec.raw.copy()
    if lead in ("noisy", "flat"):
        raw._data[raw.ch_names.index("ECG")] = _noisy(raw.n_times) if lead == "noisy" else 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        block = refs._measured_with_references(refs._ecg_main, raw, "ECG", meg.settings["ECG"], meg.internal["ECG"],
                                               rec.channels, copy.deepcopy(rec.lobes), ["eeg"], [])[1]
    assert block[KEY] == problems and _verdicts(block, "ECG") == (noisy, noisy)


def _eog_cases(meg):
    n = meg.raw.n_times
    blinks = meg.raw.get_data(picks=["EOG061"])[0]
    return {
        "recorded": (_with(meg), (), [], False),
        "no EOG channel": (_with(meg, drop=["EOG061"]), (), [ee.NO_EOG_CHANNEL], True),
        "no EOG channel, a plugin stands in": (_with(meg, drop=["EOG061"]), (_Plugin(blinks),), [ee.NO_EOG_CHANNEL],
                                               True),
        "no EOG channel, the plugin fails": (_with(meg, drop=["EOG061"]), (_Plugin(np.zeros(n)),),
                                             [ee.NO_EOG_CHANNEL, ee.PLUGIN_FAILED], True),
        "an EOG channel without blinks": (_with(meg, eog=np.zeros(n)), (), [ee.EOG_WITHOUT_BLINKS], False),
        "blinks too small, a mean blink of their shape": (_with(meg, eog=_small_blinks(meg)), (),
                                                          [ee.EOG_WITHOUT_BLINKS], False),
        "blinks too small, a plugin stands in": (_with(meg, eog=_small_blinks(meg)), (_Plugin(blinks),),
                                                 [ee.EOG_WITHOUT_BLINKS], False),
    }


def _small_blinks(meg):
    """Blinks of 0.2 microvolts, one every 4 s: blink-shaped peaks far above the channel's noise, too small for
    blinks (blinks.MIN_AMPLITUDE_V), whose mean has the shape of a blink (C4's synthetic probe)."""
    shape, _ = synth.blinks(meg.raw.times, every=4.0)
    return 2e-7 * shape


@pytest.mark.parametrize("case", ["recorded", "no EOG channel", "no EOG channel, a plugin stands in",
                                  "no EOG channel, the plugin fails", "an EOG channel without blinks",
                                  "blinks too small, a mean blink of their shape",
                                  "blinks too small, a plugin stands in"])
def test_every_eog_path_records_its_problems_and_gqi1_judges_them_as_its_words(meg, case):
    raw, plugins, problems, noisy = _eog_cases(meg)[case]
    block = _measured(meg, raw, "EOG", plugins)
    assert block[KEY] == problems and _verdicts(block, "EOG") == (noisy, noisy)


def test_blinks_too_small_are_no_reference_even_when_their_mean_has_the_shape(meg):
    """C5.2: no EOG channel carries blinks, but the mean of the best one's peaks has the shape of a blink: the
    metric ranked the channels at the blinks of no channel (``_eog_ranked(ctx, None)``: AttributeError) and
    failed. Now it says what is true, shows the channel for inspection and ranks nothing."""
    raw = _with(meg, eog=_small_blinks(meg))
    assert not ee.blinks.rank_raw_channels(raw, ["EOG061"])[0].usable
    with contextlib.redirect_stdout(io.StringIO()):
        derivs, block, text = refs._eog_main(raw, meg.settings["EOG"], meg.internal["EOG"], meg.channels,
                                             copy.deepcopy(meg.lobes), ["mag", "grad"], [])[:3]
    assert block[KEY] == [ee.EOG_WITHOUT_BLINKS] and block["mean_waveform_ok"] is True
    assert "Mean event of EOG channel has expected shape." in text and text == block["description"]
    assert text.endswith("<b>Note:</b> no EOG channel carries blinks (the peaks are 0.2 µV, too small for blinks (at "
                         "least 20 µV) on EOG061). The raw EOG signal and the peaks found on it are displayed for "
                         "inspection.")
    assert [d.name for d in derivs] == ["EOGchannel"] and not derivs[0].content["carries_blinks"].iloc[0]
    assert "all_channels_ranked_by_EOG_contamination_level" not in block and block["n_events"] == 15


def test_a_plugin_stands_in_for_blinks_too_small_and_says_why(meg):
    blinks = meg.raw.get_data(picks=["EOG061"])[0]
    block = _measured(meg, _with(meg, eog=_small_blinks(meg)), "EOG", (_Plugin(blinks),))
    assert block["reference_source"] == "fake" and block[KEY] == [ee.EOG_WITHOUT_BLINKS]
    assert "No recorded EOG channel carries blinks. Fake stands in for it (fallback)." in block["description"]


class _OnlyFor(_Plugin):
    """A plugin's reference for one kind only (MEGnet's settings can ask it to stand in for the ECG and not the
    EOG): asked for another kind, it neither stands in nor has a signal."""

    def __init__(self, signal, kind):
        super().__init__(signal)
        self.kind = kind

    def stands_in(self, kind):
        return kind == self.kind

    def signal(self, kind):
        return super().signal(kind) if kind == self.kind else None


@pytest.mark.parametrize("kind, source", [("EOG", "fake"), ("ECG", "recorded")])
def test_only_a_plugin_asked_to_stand_in_for_the_eog_stands_in_for_it(meg, kind, source):
    """The EOG asks the plugins for an EOG reference (C5.2's line: the kind asked)."""
    blinks = meg.raw.get_data(picks=["EOG061"])[0]
    block = _measured(meg, _with(meg, eog=_small_blinks(meg)), "EOG", (_OnlyFor(blinks, kind),))
    assert block["reference_source"] == source and block[KEY] == [ee.EOG_WITHOUT_BLINKS]


@pytest.mark.parametrize("problem, good, n_events, problems", [
    ("", True, 5, []), ("", False, 5, [ee.MEAN_WAVE_SHAPE]), ("too small", True, 5, [ee.EOG_WITHOUT_BLINKS]),
    ("too small", False, 5, [ee.EOG_WITHOUT_BLINKS, ee.MEAN_WAVE_SHAPE]),
    ("no blink-shaped peaks", False, 0, [ee.EOG_WITHOUT_BLINKS]), ("", None, 5, [ee.MEAN_WAVE_SHAPE])])
def test_the_record_says_when_no_channel_carries_blinks_then_the_mean_blink_s_shape(problem, good, n_events,
                                                                                  problems):
    assert refs._blink_problems(ee.blinks.ChannelBlinks("EOG061", problem=problem), good, n_events) == problems


def test_a_mean_blink_of_an_unexpected_shape_is_recorded_and_noisy(meg, monkeypatch):
    monkeypatch.setattr(refs, "check_mean_wave", lambda *a: (False, " Mean events of EOG channel does not have "
                                                                     "expected shape.", np.zeros(5), np.zeros(5)))
    block = _measured(meg, _with(meg), "EOG")
    assert block[KEY] == [ee.MEAN_WAVE_SHAPE] and _verdicts(block, "EOG") == (True, True)


# ── GQI 1 reading the record ────────────────────────────────────────────────

def test_gqi1_reads_the_record_first_and_the_words_only_of_a_record_without_it():
    """A record written before C4 (no reference_problems) is judged by its
    words, as before; with the key the words do not count."""
    old = {"description": "ECG channel data is too noisy and was dropped from the analysis."}
    assert gqi.noisy_reference(old, "ECG") is True
    assert gqi.noisy_reference(dict(old, **{KEY: []}), "ECG") is False
    assert gqi.noisy_reference({"description": "Reworded entirely.", KEY: [ee.LEAD_TOO_NOISY]}, "ECG") is True
    assert gqi.noisy_reference({}, "EOG") is False


@pytest.mark.parametrize("source, ranked, noisy", [
    ("recorded", True, False), ("mne_reconstructed", True, False), ("megnet", True, True),
    ("mne_reconstructed", False, True), ("none", False, True)])
def test_a_problem_before_the_recording_s_own_ranked_reference_does_not_count(source, ranked, noisy):
    """As GQI 1 always judged: the record of a reference the channels were
    ranked against, the recording's own recorded or reconstructed one, had no
    description to hold the words; a plugin's had."""
    block = {KEY: [ee.LEAD_TOO_NOISY], "reference_source": source}
    if ranked:
        block["all_channels_ranked_by_ECG_contamination_level"] = {"mag": None}
    assert gqi.noisy_reference(block, "ECG") is noisy
    assert gqi.noisy_reference(dict(block, **{KEY: []}), "ECG") is False


def test_the_problems_gqi1_counts_are_the_calculation_s_own_codes():
    codes = {ee.LEAD_TOO_NOISY, ee.LEAD_NOISY_USED, ee.LEAD_WITHOUT_HEARTBEAT, ee.RECONSTRUCTION_FAILED,
             ee.RECONSTRUCTION_FLAT, ee.PLUGIN_FAILED, ee.MEAN_WAVE_SHAPE, ee.NO_EOG_CHANNEL, ee.EOG_WITHOUT_BLINKS}
    assert gqi.NOISY_REFERENCE_PROBLEMS == {ee.LEAD_TOO_NOISY, ee.LEAD_WITHOUT_HEARTBEAT, ee.MEAN_WAVE_SHAPE,
                                            ee.NO_EOG_CHANNEL} and gqi.NOISY_REFERENCE_PROBLEMS <= codes
    assert len(codes) == 9 and KEY == "reference_problems"


@pytest.mark.parametrize("good, n_events, problems", [(True, 5, []), (False, 5, [ee.MEAN_WAVE_SHAPE]),
                                                      (None, 5, [ee.MEAN_WAVE_SHAPE]), (False, 0, [])])
def test_a_mean_wave_s_problem_is_its_shape_when_it_had_events(good, n_events, problems):
    """check_mean_wave says "does not have expected shape" only of an average
    of events (none: "No expected wave shape was detected")."""
    assert ee.mean_wave_problems(good, n_events) == problems


@pytest.mark.parametrize("kind", ["ECG", "EOG"])
def test_a_plugin_standing_in_for_a_mean_wave_that_failed_keeps_the_problem_in_its_record(meg, monkeypatch, kind):
    """The recorded reference's mean wave fails its shape check and a
    plugin's reference stands in: its record lists the recorded one's
    problem first, and GQI 1 judges it as the words its description is led
    by."""
    real, calls = refs.check_mean_wave, []

    def first_fails(*args):
        calls.append(args[1])
        if len(calls) == 1:
            return False, f" Mean events of {kind} channel does not have expected shape.", np.zeros(5), np.zeros(5)
        return real(*args)
    monkeypatch.setattr(refs, "check_mean_wave", first_fails)
    signal = meg.raw.get_data(picks=["ECG063" if kind == "ECG" else "EOG061"])[0]
    block = _measured(meg, _with(meg), kind, (_Plugin(signal),))
    assert block["reference_source"] == "fake" and calls[0] == kind
    assert block[KEY] == [ee.MEAN_WAVE_SHAPE] and _verdicts(block, kind) == (True, True)
    assert f"The recorded {kind} failed its checks. Fake stands in for it (fallback)." in block["description"]


def _simple_metrics(tmp_path, ecg: dict, eog: dict):
    """A recording's SimpleMetrics as the GQI reads them: an ECG ranking of which a quarter of the channels lie
    above 0.8, an EOG ranking with none (``ecg`` and ``eog`` added to their blocks)."""
    from meg_qc.outputs import Found, recording_from_raw

    def ranked(kind, coefs):
        return {f"all_channels_ranked_by_{kind}_contamination_level": {
            "mag": {"details": {f"MEG{i:04d}": [c, 0.0] for i, c in enumerate(coefs)}}}}
    data = {
        "STD": {"STD_all_time_series": {"mag": {"percent_of_noisy_ch": 10.0, "percent_of_flat_ch": 0.0}}},
        "PTP_MANUAL": {"ptp_manual_all": {"mag": {"percent_of_noisy_ch": 10.0, "percent_of_flat_ch": 0.0}}},
        "PSD": {"PSD_global": {"mag": {"details": {"50.0": {
            "percent_of_this_noise_ampl_relative_to_all_signal_global": 5.0}}}}},
        "ECG": dict(ranked("ECG", [0.9, 0.1, 0.2, 0.3]), **ecg),
        "EOG": dict(ranked("EOG", [0.1, 0.2, 0.3, 0.1]), **eog),
        "MUSCLE": {},
    }
    path = tmp_path / "sub-01_task-rest_desc-SimpleMetrics_meg.json"
    path.write_text(__import__("json").dumps(data))
    found = Found("simple_metrics", path, path.name, recording_from_raw("sub-01_task-rest_meg.fif"), (), "meegqc",
                  "1.3.0")
    settings = {"compute_gqi": True, "include_ecg_eog": True, "ch": {"start": 0, "end": 100, "weight": 0.35},
                "corr": {"start": 0, "end": 100, "weight": 0.3}, "mus": {"start": 0, "end": 100, "weight": 0.2},
                "psd": {"start": 0, "end": 100, "weight": 0.15}}
    return gqi.create_summary_report(found, "summary.json", settings)["GQI_penalties"]["corr"]


@pytest.mark.parametrize("kind", ["ECG", "EOG"])
def test_gqi1_s_correlation_part_follows_each_reference_s_record(tmp_path, kind):
    """A quarter of the magnetometers above 0.8 for ECG, none for EOG: GQI 1 averages the shares of the three
    types (8.3 %, the recording lacking two), ECG's quality 0.917 (penalty 100 x 0.15 x 0.083 = 1.25), EOG's 1; a
    reference judged noisy: 0.5 (7.5 each). A problem before a ranking against the recording's own reference does
    not count; before a plugin's it does; the record of the other reference is not read for it."""
    clean = {"ECG": {"reference_source": "recorded", KEY: []}, "EOG": {"reference_source": "recorded", KEY: []}}
    base = _simple_metrics(tmp_path, clean["ECG"], clean["EOG"])
    assert base == pytest.approx(1.25)
    problem = {"ECG": ee.LEAD_TOO_NOISY, "EOG": ee.NO_EOG_CHANNEL}[kind]
    own = dict(clean, **{kind: {"reference_source": "recorded", KEY: [problem]}})
    assert _simple_metrics(tmp_path, own["ECG"], own["EOG"]) == pytest.approx(base)
    plugin = dict(clean, **{kind: {"reference_source": "megnet", KEY: [problem]}})
    noisy = {"ECG": 7.5, "EOG": 1.25 + 7.5}[kind]
    assert _simple_metrics(tmp_path, plugin["ECG"], plugin["EOG"]) == pytest.approx(noisy)


def test_a_record_without_problems_or_description_is_not_noisy():
    """Without the key and without a description: no words, nothing noisy (as a record that names none)."""
    assert gqi.noisy_reference({"reference_source": "megnet"}, "ECG") is False


def test_the_codes_are_the_words_the_records_hold():
    """The codes are what the outputs hold, read back by GQI 1 and by anyone reading the records."""
    assert (ee.LEAD_TOO_NOISY, ee.LEAD_NOISY_USED, ee.LEAD_WITHOUT_HEARTBEAT, ee.RECONSTRUCTION_FAILED,
            ee.RECONSTRUCTION_FLAT, ee.PLUGIN_FAILED, ee.MEAN_WAVE_SHAPE, ee.NO_EOG_CHANNEL,
            ee.EOG_WITHOUT_BLINKS) == (
        "lead_too_noisy", "lead_noisy_used", "lead_without_heartbeat", "reconstruction_failed_checks",
        "reconstruction_from_flat_channels", "plugin_failed_checks", "mean_wave_unexpected_shape", "no_eog_channel",
        "eog_without_blinks")


def test_the_reconstruction_s_source_is_mne_s_magnetometers_without_eeg_or_reference_sensors():
    names = ["MEG0111", "MEG0112", "EEG001", "REF001", "STI101"]
    info = mne.create_info(names, 500.0, ["mag", "grad", "eeg", "ref_meg", "stim"])
    raw = mne.io.RawArray(np.zeros((5, 100)), info, verbose=False)
    assert [(kind, list(picks)) for kind, picks in [ee.reconstruction_source(raw)]] == [("mag", [0])]
    raw.info["bads"] = ["MEG0111"]
    assert list(ee.reconstruction_source(raw)[1]) == []
    no_mag = raw.copy().drop_channels(["MEG0111"])
    assert [(kind, list(picks)) for kind, picks in [ee.reconstruction_source(no_mag)]] == [("grad", [0])]


def test_the_flat_average_is_over_the_channels_at_each_moment(meg):
    """Magnetometers each held at its own value are flat together: their average does not vary in time, though
    their values differ from one another."""
    raw = meg.raw.copy()
    mags = mne.pick_types(raw.info, meg="mag")
    raw._data[mags] = np.linspace(1e-12, 5e-12, len(mags))[:, None]
    assert ee.flat_average(raw, mags)
    with contextlib.redirect_stdout(io.StringIO()):
        method, _text, _name, _data, events, problems = ee._reconstructed_ecg(
            raw.copy().drop_channels(["ECG063"]), meg.settings["ECG"])
    assert method == "reconstructed-bad" and len(events) == 0 and problems == [ee.RECONSTRUCTION_FLAT]


def test_the_choice_of_the_ecg_returns_the_lead_s_and_the_reconstruction_s_problems(meg):
    raw = _with(meg, ecg=_noisy(meg.raw.n_times), mags=2e-12)
    with contextlib.redirect_stdout(io.StringIO()):
        method, _text, _name, _data, _events, problems = ee.get_ECG_data_choose_method(raw, meg.settings["ECG"])
    assert method == "reconstructed-bad" and problems == [ee.LEAD_TOO_NOISY, ee.RECONSTRUCTION_FLAT]


# ── the words and values on the lines that now carry the problems (C4's mutation survivors) ──

def test_an_eeg_recording_s_noisy_ecg_lead_is_dropped_and_none_can_be_reconstructed(eeg):
    """An ECG-typed lead of an EEG recording, too noisy, dropped: MNE reconstructs an ECG from MEG channels only."""
    raw = eeg[None].raw.copy()
    raw.add_channels([mne.io.RawArray(_noisy(raw.n_times)[None], mne.create_info(["ECG"], raw.info["sfreq"], ["ecg"]),
                                      verbose=False)], force_update_info=True)
    settings, _internal = synth.settings()
    with contextlib.redirect_stdout(io.StringIO()):
        method, text, name, data, events, problems = ee.get_ECG_data_choose_method(raw, settings["ECG"])
    assert (method, name, data.size, events.size, problems) == ("no_ecg", "", 0, 0, [ee.LEAD_TOO_NOISY])
    assert text.endswith("<br>The ECG cannot be reconstructed: MNE makes it from MEG channels, which this recording "
                         "has none of. <br>")
    with contextlib.redirect_stdout(io.StringIO()):
        alone = ee._reconstructed_ecg(raw, settings["ECG"])
    assert alone[:3] == ("no_ecg", "The ECG cannot be reconstructed: MNE makes it from MEG channels, which this "
                                   "recording has none of. <br>", "")
    assert alone[3].size == alone[4].size == 0 and alone[5] == []


def test_the_choice_of_the_ecg_of_a_meg_recording_without_one_names_nothing_yet(meg):
    with contextlib.redirect_stdout(io.StringIO()):
        out = ee.get_ECG_data_choose_method(_with(meg, drop=["ECG063"]), meg.settings["ECG"], reconstruct=False)
    assert out[:3] == ("needs_reconstruction", "No ECG channel found. <br>", "")
    assert out[3].size == out[4].size == 0 and out[5] == []


def test_an_eeg_recording_s_noisy_ecg_found_by_its_name_returns_no_channel(eeg):
    raw = eeg["ECG"].raw.copy()
    raw._data[raw.ch_names.index("ECG")] = _noisy(raw.n_times)
    settings, _internal = synth.settings()
    with contextlib.redirect_stdout(io.StringIO()):
        method, text, name, data, events, problems = ee.get_ECG_data_choose_method(raw, settings["ECG"])
    assert (method, name, data.size, events.size, problems) == ("no_ecg", "", 0, 0, [ee.LEAD_TOO_NOISY])
    assert text.startswith("ECG channel ECG was found by name but is too noisy.")


def test_the_flat_reconstruction_is_said_in_the_log(meg):
    raw = _with(meg, mags=2e-12, drop=["ECG063"])
    with contextlib.redirect_stdout(io.StringIO()) as said:
        ee._reconstructed_ecg(raw, meg.settings["ECG"])
    log = said.getvalue()
    assert "___MEGqc___:  The ECG is reconstructed from the magnetometers.\n" in log
    assert ("___MEGqc___: Reconstructed_ECG_ch satisfied conditions for a good channel:  {'similar_ampl': None, "
            "'no_breaks': None, 'no_bursts': None}\n") in log


def test_a_reconstruction_from_channels_that_vary_without_a_peak_says_so(meg, monkeypatch):
    """Channels that are not flat but give no peak above the mean + 0.6 standard deviations: no heartbeat found,
    in the three conditions' own words (the flat case has its own)."""
    monkeypatch.setattr(ee, "flat_average", lambda raw, picks: False)
    raw = _with(meg, mags=0.0, drop=["ECG063"])
    with contextlib.redirect_stdout(io.StringIO()):
        method, text, _name, _data, events, problems = ee._reconstructed_ecg(raw, meg.settings["ECG"])
    assert method == "reconstructed-bad" and len(events) == 0 and problems == [ee.RECONSTRUCTION_FAILED]
    assert text == ("The ECG is reconstructed from the magnetometers. <br>Overall bad Reconstructed_ECG_ch : <br> - No "
                    "heartbeat found: no peak rises above the mean + 0.6 standard deviations of the channel, so the "
                    "amplitudes of its peaks, breaks and bursts are not judged.<br>")


def test_a_plugin_s_own_mean_wave_of_an_unexpected_shape_is_in_its_record(meg, monkeypatch):
    monkeypatch.setattr(refs, "check_mean_wave", lambda *a: (False, " Mean events of EOG channel does not have "
                                                                     "expected shape.", np.zeros(5), np.zeros(5)))
    blinks = meg.raw.get_data(picks=["EOG061"])[0]
    block = _measured(meg, _with(meg, drop=["EOG061"]), "EOG", (_Plugin(blinks),))
    assert block[KEY] == [ee.NO_EOG_CHANNEL, ee.MEAN_WAVE_SHAPE, ee.PLUGIN_FAILED]


def test_after_a_plugin_failed_the_reconstruction_s_failed_mean_wave_is_not_handed_back_to_it(meg, monkeypatch):
    """The plugin is tried once: when MNE's reconstruction after it fails its mean wave's check too, the
    reconstruction is shown for inspection, its table named after it."""
    monkeypatch.setattr(refs, "check_mean_wave", lambda *a: (False, " Mean events of ECG channel does not have "
                                                                     "expected shape.", np.zeros(5), np.zeros(5)))
    heart = meg.raw.get_data(picks=["ECG063"])[0]
    raw = _with(meg, drop=["ECG063"])
    with contextlib.redirect_stdout(io.StringIO()):
        derivs, block, *_ = refs._measured_with_references(
            refs._ecg_main, raw, "ECG", meg.settings["ECG"], meg.internal["ECG"], meg.channels,
            copy.deepcopy(meg.lobes), ["mag", "grad"], [_Plugin(heart)])
    assert block["reference_source"] == "mne_reconstructed" and block[KEY] == [ee.PLUGIN_FAILED, ee.MEAN_WAVE_SHAPE]
    table = next(d.content for d in derivs if d.name == "ECGchannel")
    assert table.columns[0] == "Reconstructed_ECG_ch"


def test_a_failed_mean_heartbeat_s_table_holds_its_wave_and_times(meg, monkeypatch):
    times = np.linspace(-0.04, 0.04, 5)
    monkeypatch.setattr(refs, "check_mean_wave", lambda *a: (False, " bad shape.", np.arange(5.0), times))
    with contextlib.redirect_stdout(io.StringIO()):
        derivs, *_ = refs._ecg_main(_with(meg), meg.settings["ECG"], meg.internal["ECG"], meg.channels,
                                    copy.deepcopy(meg.lobes), ["mag"], [])
    table = derivs[0].content
    assert table["mean_rwave"].iloc[:5].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert np.allclose(table["mean_rwave_time"].iloc[:5].astype(float), times)


def test_a_failed_mean_blink_counts_its_blinks(meg, monkeypatch):
    monkeypatch.setattr(refs, "check_mean_wave", lambda *a: (False, " bad shape.", np.zeros(5), np.zeros(5)))
    raw = _with(meg)
    n = len(ee.blinks.rank_raw_channels(raw, ["EOG061"])[0].events)
    with contextlib.redirect_stdout(io.StringIO()):
        _derivs, simple, text, *_ = refs._eog_main(raw, meg.settings["EOG"], meg.internal["EOG"], meg.channels,
                                                   copy.deepcopy(meg.lobes), ["mag"], [])
    assert n > 5 and simple["n_events"] == n and f"{n} blinks were found on EOG061" in text


def test_a_span_marked_bad_is_left_out_of_the_flat_average_not_made_a_gap(meg):
    """MNE leaves the bad spans out of what it reconstructs the ECG from; read with them as gaps (NaN) the average
    of any recording with a bad span would look flat."""
    raw = meg.raw.copy()
    raw.set_annotations(mne.Annotations([5.0], [1.0], ["BAD_span"]))
    assert not ee.flat_average(raw, ee.reconstruction_source(raw)[1])
