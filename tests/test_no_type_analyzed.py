"""A recording with none of the channel types ``[GENERAL] ch_types`` names
(step C5.1): every measure says so plainly and none fails.

C4 found the peak-to-peak measure failing with UnboundLocalError on an EEG
recording analyzed with ``ch_types = mag, grad``: it set ``metric_local``
inside its loop over the types analyzed, so with none it never set it. The
same case made the drift fail (MNE refuses to read no channel), GQI 2's
family measures fail as a whole (Line noise pooled no array), the muscle
measure say the recording had no MEG or EEG channel at all, and STD, PSD,
ECG and EOG say nothing of it. Head motion reads no channel of those types.
Synthetic recordings, no data needed."""
from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
from pathlib import Path
from types import SimpleNamespace

import mne
import pytest

from meg_qc.calculation import meg_qc_pipeline as pipe
from meg_qc.calculation import objects
from meg_qc.calculation.gqi2 import measures as gqi2_measures
from meg_qc.calculation.metrics import ECG_EOG_references as refs
from meg_qc.calculation.metrics import muscle_meg_qc
from meg_qc.calculation.metrics.drift_meg_qc import DRIFT_meg_qc
from meg_qc.calculation.metrics.Peaks_manual_meg_qc import PP_manual_meg_qc
from meg_qc.calculation.metrics.PSD_meg_qc import PSD_meg_qc
from meg_qc.calculation.metrics.STD_meg_qc import STD_meg_qc
from meg_qc.outputs import Analysis, recording_from_raw

_spec = importlib.util.spec_from_file_location("synthetic_meeg", Path(__file__).parent / "fixtures" / "synthetic_meeg.py")
synth = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(synth)

NONE = "the recording has none of the channel types [GENERAL] ch_types names"


def said(measure: str) -> str:
    return f"{measure} not measured: {NONE}."


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    monkeypatch.setattr(muscle_meg_qc.time, "sleep", lambda seconds: None)


@pytest.fixture(scope="module")
def meg(tmp_path_factory):
    path = synth.recording(str(tmp_path_factory.mktemp("none") / "sub-01_task-x_meg.fif"), seconds=40.0,
                           line=50.0)
    settings, internal = synth.settings()
    channels, lobes = synth.prepared(path)
    raw = mne.io.read_raw_fif(path, preload=True, verbose=False)
    epochs = mne.make_fixed_length_epochs(raw, duration=2.0, preload=True, verbose=False)
    by_type = {"mag": epochs.copy().pick("mag"), "grad": epochs.copy().pick("grad"), "eeg": None}
    return SimpleNamespace(path=path, raw=raw, channels=channels, lobes=lobes, settings=settings, internal=internal,
                           epochs=by_type, no_epochs={"mag": None, "grad": None, "eeg": None})


def _quiet(call, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        result = call(*args, **kwargs)
    return result, out.getvalue()


# ── the words, once ─────────────────────────────────────────────────────────

def test_the_sentence_names_the_setting_as_the_settings_file_names_it():
    assert objects.NONE_OF_THE_TYPES == "none of the channel types [GENERAL] ch_types names"
    assert objects.not_measured("STD") == said("STD")


def test_a_measure_keeps_its_own_note_while_a_type_is_analyzed_and_says_it_otherwise(capsys):
    assert objects.measure_note("STD", ["mag"], "its own") == "its own"
    assert objects.measure_note("STD", ["eeg"], "") == "" and capsys.readouterr().out == ""
    assert objects.measure_note("STD", [], "its own") == said("STD")
    assert capsys.readouterr().out == f"___MEGqc___: {said('STD')}\n"


# ── each measure ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("epochs", ["epochs", "no_epochs"])
def test_peak_to_peak_goes_on_without_a_type_and_says_it(meg, epochs):
    """It raised UnboundLocalError ('metric_local') with epochs and no type."""
    (derivs, simple, text), _ = _quiet(PP_manual_meg_qc, meg.settings["PTP_manual"], meg.channels,
                                       copy.deepcopy(meg.lobes), getattr(meg, epochs), meg.path, [])
    assert text == said("Peak-to-peak amplitude")
    assert simple["ptp_manual_all"]["mag"] is None and simple["ptp_manual_all"]["eeg"] is None
    local = simple["ptp_manual_epoch"]["description"]
    assert (local == "Not calculated. No epochs found") is (epochs == "no_epochs")
    assert [d.name for d in derivs] == ["PtPsManual"]


def test_peak_to_peak_with_a_type_keeps_its_epochs_and_its_words(meg):
    (_derivs, simple, text), _ = _quiet(PP_manual_meg_qc, meg.settings["PTP_manual"], meg.channels,
                                        copy.deepcopy(meg.lobes), meg.epochs, meg.path, ["mag"])
    assert text == "" and simple["ptp_manual_epoch"]["mag"]["total_num_noisy_ep"] is not None
    (_derivs, _simple, text), _ = _quiet(PP_manual_meg_qc, meg.settings["PTP_manual"], meg.channels,
                                         copy.deepcopy(meg.lobes), meg.no_epochs, meg.path, ["mag"])
    assert text.startswith("Peak-to-Peak amplitude per epoch can not be calculated because no events")


@pytest.mark.parametrize("epochs", ["epochs", "no_epochs"])
def test_std_says_it_measured_nothing(meg, epochs):
    (_derivs, simple, text), _ = _quiet(STD_meg_qc, meg.settings["STD"], meg.channels, copy.deepcopy(meg.lobes),
                                        getattr(meg, epochs), meg.path, [])
    assert text == said("STD") and simple["STD_all_time_series"]["grad"] is None


def test_std_with_a_type_keeps_its_words(meg):
    (_derivs, _simple, text), _ = _quiet(STD_meg_qc, meg.settings["STD"], meg.channels, copy.deepcopy(meg.lobes),
                                         meg.no_epochs, meg.path, ["grad"])
    assert text.startswith("STD per epoch can not be calculated because no events are present.")


def test_psd_says_it_measured_nothing(meg):
    (_derivs, simple, text, noisy), _ = _quiet(PSD_meg_qc, meg.settings["PSD"], meg.internal["PSD"], meg.channels,
                                               copy.deepcopy(meg.lobes), meg.path, [], False)
    assert text == said("PSD") and noisy == {} and simple["PSD_global"]["mag"] is None
    (_derivs, _simple, text, _noisy), _ = _quiet(PSD_meg_qc, meg.settings["PSD"], meg.internal["PSD"],
                                                 meg.channels, copy.deepcopy(meg.lobes), meg.path, ["mag"], False)
    assert text == ""


def test_the_drift_goes_on_without_a_type_and_says_it(meg):
    """MNE refused to read no channel: the drift failed ("No appropriate channels found")."""
    (derivs, simple, text), out = _quiet(DRIFT_meg_qc, meg.settings["Drift"], meg.channels, copy.deepcopy(meg.lobes),
                                         meg.raw, [])
    assert (derivs, simple, text) == ([], {"description": said("Drift")}, said("Drift"))
    assert out == f"___MEGqc___: {said('Drift')}\n"


def test_the_drift_of_a_short_recording_with_a_type_says_its_length(meg):
    short = meg.raw.copy().crop(0, 10)
    (_derivs, _simple, text), _ = _quiet(DRIFT_meg_qc, meg.settings["Drift"], meg.channels,
                                         copy.deepcopy(meg.lobes), short, ["mag"])
    assert text.startswith("Drift not measured: the recording is 10.0 s long, shorter than three periods")


def test_muscle_says_the_types_are_missing_not_the_channels(meg):
    """It said "No magnetometers, gradiometers or EEG channels found in data", untrue of a recording with
    channels of types the settings do not name."""
    out, _ = _quiet(muscle_meg_qc.MUSCLE_meg_qc, meg.settings["Muscle"], meg.settings["PSD"], meg.internal["PSD"],
                    meg.channels, meg.path, {}, [], None, None)
    assert out == ([], {"description": said("Muscle artifacts")}, said("Muscle artifacts"), None)


@pytest.mark.parametrize("kind", ["ECG", "EOG"])
def test_the_reference_is_analyzed_and_no_channel_ranked_said(meg, kind):
    main = refs._ecg_main if kind == "ECG" else refs._eog_main
    out, _ = _quiet(refs._measured_with_references, main, meg.raw, kind, meg.settings[kind], meg.internal[kind],
                    meg.channels, copy.deepcopy(meg.lobes), [], [])
    _derivs, simple, text = out[:3]
    assert text.endswith(f"<br><br>No channel is ranked against the {kind}: {NONE}.")
    assert simple["reference_source"] == "recorded" and simple["reference_problems"] == []
    ranked = simple[f"all_channels_ranked_by_{kind}_contamination_level"]
    assert ranked["mag"] is None and ranked["grad"] is None


@pytest.mark.parametrize("chosen, words", [(["mag"], "joined"), ([], "said")])
def test_the_notes_of_the_types_or_the_missing_types(chosen, words):
    text = refs._with_notes("Lead.", {"mag": "flat"}, chosen, "EOG")
    assert text == {"joined": "Lead.<br><br>flat", "said": f"Lead.<br><br>No channel is ranked against the EOG: {NONE}."}[
        words]


def test_a_plugin_s_reference_ranks_no_channel_and_says_it(meg):
    heart = SimpleNamespace(signal=meg.raw.get_data(picks=["ECG063"])[0], component_ids=[0], component_probs=[0.9],
                            description="component 0")
    plugin = SimpleNamespace(signal=lambda kind: heart, lowpass_h_freq={"ECG": 40.0}, source="fake", label="Fake",
                             method="correlation_fake", channel_name=lambda kind: f"Fake_{kind}")
    with contextlib.redirect_stdout(io.StringIO()):
        _derivs, simple, text, ok = refs._analyze_plugin_reference(
            meg.raw, "ECG", plugin, params=meg.settings["ECG"], params_internal=meg.internal["ECG"],
            channels=meg.channels, chs_by_lobe=meg.lobes, m_or_g_chosen=[], as_main=True)
    assert ok and text.endswith(f"No channel is ranked against the ECG: {NONE}.") and simple["description"] == text


# ── GQI 2's family measures ─────────────────────────────────────────────────

def _family_run(meg, chosen, *, eeg=False, head=False):
    settings = copy.deepcopy(meg.settings)
    settings["default"].update(run_Head=head, run_ECG=True, run_EOG=True, run_Muscle=True)
    ini = SimpleNamespace(channels=meg.channels, m_or_g_chosen=chosen, meg_system="EEG" if eeg else "Triux",
                          raw_cropped_filtered_resampled=meg.path, raw_cropped_filtered=meg.path,
                          raw_cropped=meg.path)
    return SimpleNamespace(initial=ini, all_qc_params=settings, data_file=meg.path)


@pytest.mark.parametrize("eeg", [False, True])
def test_every_family_of_channels_is_missing_and_says_why(meg, eeg):
    """Line noise pooled no array (np.concatenate of none) and the whole record failed; the Channels family
    was missing without a reason; the usable time read 100 %."""
    record = gqi2_measures.family_measures(_family_run(meg, [], eeg=eeg), {}, {"CHPI": {}, "PSD": {}})
    families = record["families"]
    for family in ("channels", "segments", "line_noise", "cardiac", "ocular", "muscle"):
        assert (families[family]["status"], families[family]["why"]) == ("missing", NONE)
    head = families["head_motion"]
    assert (head["status"], head["why"]) == (("not_applicable", "head motion is a MEG family (head localization)")
                                             if eeg else ("missing", "the head motion measure is off ([GENERAL] Head "
                                                                     "= False)"))
    assert record["channel_types"] == [] and "error" not in record
    assert record["usable"] == {"percent_time": None, "percent_channels": None, "n_channels": 0,
                                "duration_s": 40.0}


def test_with_a_type_the_families_are_measured(meg):
    record = gqi2_measures.family_measures(_family_run(meg, ["mag"]), {}, {"CHPI": {}, "PSD": {}})
    assert record["families"]["channels"]["status"] == "measured" and record["usable"]["percent_time"] == 100.0
    assert record["families"]["line_noise"]["status"] == "measured"


# ── the whole recording, as the calculation runs it ────────────────────────

@pytest.fixture
def dataset(tmp_path):
    def make(meg: bool):
        folder = tmp_path / "ds" / "sub-01" / ("meg" if meg else "eeg")
        path = synth.recording(str(folder / f"sub-01_task-rest_{'meg' if meg else 'eeg'}.fif"), meg=meg,
                               seconds=30.0, with_stim=True, line=50.0)
        analysis = Analysis(root=tmp_path / "out", source=tmp_path / "out", dataset=tmp_path / "ds")
        settings, internal = synth.settings()
        for switch in ("run_STD", "run_PSD", "run_PTP_manual", "run_ECG", "run_EOG", "run_Muscle", "run_Drift"):
            settings["default"][switch] = True
        settings["default"]["m_or_g_chosen"] = ["eeg"] if meg else ["mag", "grad"]
        return path, analysis, settings, internal
    return make


@pytest.mark.parametrize("meg, named", [(True, "EEG channels"), (False, "magnetometers, gradiometers")])
def test_a_recording_with_none_of_the_types_named_is_computed_and_every_measure_says_it(dataset, meg, named):
    path, analysis, settings, internal = dataset(meg)
    with contextlib.redirect_stdout(io.StringIO()):
        out = pipe._compute_one_recording(path, recording=recording_from_raw(path), analysis=analysis,
                                          all_qc_params=settings, internal_qc_params=internal)
    assert out["ok"] and out["metric_errors"] == []
    texts = next(d.content for d in out["QC_derivs"]["Report_strings"])
    assert "METRIC_ERRORS" not in texts
    assert texts["INITIAL_INFO"].startswith(f"The recording has {objects.NONE_OF_THE_TYPES} ({named}): none of its "
                                            "channels is analyzed.")
    for key, measure in (("STD", "STD"), ("PSD", "PSD"), ("PTP_MANUAL", "Peak-to-peak amplitude"),
                         ("MUSCLE", "Muscle artifacts"), ("DRIFT", "Drift")):
        assert texts[key] == said(measure), key
    record = out["QC_derivs"]["GQI 2 family measures"][0].content
    assert "error" not in record and record["families"]["line_noise"]["why"] == NONE
