"""One recording's family measures record (meg_qc.calculation.gqi2.measures),
from copies and metric results made for the test: every family measured or
missing with the reason (a metric off, no reference, too few events, no
trace, no head positions), head motion not applicable on EEG, a CTF
recording's gradiometers judged as fields, the crop of the recording as
recorded, and the usable time and channels."""
from __future__ import annotations

import importlib.util
import types
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest

from meg_qc.calculation.gqi2 import amplitude as A
from meg_qc.calculation.gqi2 import definitions as D
from meg_qc.calculation.gqi2 import measures as M
from meg_qc.calculation.gqi2 import physiology as P
from meg_qc.calculation.metrics.ECG_EOG_references import _build_reference_df
from meg_qc.calculation.objects import QC_derivative
from meg_qc.timing import StageTimer

_spec = importlib.util.spec_from_file_location("synthetic_meeg", Path(__file__).parent / "fixtures" / "synthetic_meeg.py")
synth = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(synth)

SFREQ, SECONDS = 250.0, 40.0


def _run(tmp_path, meg=True, system="Triux", crop=None, switches=None, line=50.0):
    path = synth.recording(str(tmp_path / f"r_{'meg' if meg else 'eeg'}.fif"), sfreq=SFREQ, seconds=SECONDS,
                           meg=meg, line=line, n_mag=10)
    raw = mne.io.read_raw_fif(path, verbose=False)
    channels = {kind: [n for n, k in zip(raw.ch_names, raw.get_channel_types()) if k == kind]
                for kind in ("mag", "grad", "eeg")}
    settings, _internal = synth.settings()
    for switch in ("run_ECG", "run_EOG", "run_Muscle", "run_Head"):
        settings["default"][switch] = True
    settings["default"].update(switches or {})
    if crop:
        settings["default"]["crop_tmin"], settings["default"]["crop_tmax"] = crop
    initial = types.SimpleNamespace(raw_cropped_filtered_resampled=path, raw_cropped_filtered=path, raw_cropped=path,
                                    channels=channels, m_or_g_chosen=["mag", "grad", "eeg"],
                                    meg_system=system if meg else "EEG")
    return types.SimpleNamespace(data_file=path, initial=initial, all_qc_params=settings, timer=StageTimer())


def _reference(kind: str, every: float, start: float = 1.0, count=None, source="recorded") -> QC_derivative:
    events = (np.arange(start, SECONDS - 1.0, every) * SFREQ).astype(int)[:count]
    times = np.round(np.arange(-0.2, 0.4, 1 / SFREQ), 3)
    wave = np.exp(-0.5 * (times / 0.05) ** 2)
    df = _build_reference_df(f"{kind}061", np.zeros(int(SFREQ * SECONDS)), events, SFREQ, wave, times, source)
    return QC_derivative(df, f"{kind}channel", "df")


def _results(muscle=True, head=None, ecg=None, eog=None):
    t = np.arange(int(SFREQ * SECONDS)) / SFREQ
    scores = np.where((t > 10) & (t < 11), 9.0, 0.0)
    derivs = {"ECG": [ecg or _reference("ECG", 60 / synth.HEART_RATE, 0.4)],
              "EOG": [eog or _reference("EOG", synth.BLINK_EVERY, 1.5)],
              "High frequency (Muscle) artifacts": ([QC_derivative(pd.DataFrame({"data_times": t, "scores_muscle": scores}),
                                                                   "Muscle", "df")] if muscle else []),
              "Head movement artifacts": []}
    simple = {"HEAD": head or {"description": "Head positions not estimated. No coils.", "skipped": True},
              "PSD": {"PSD_aperiodic": {"line_frequency": 50.0},
                      "PSD_global": {"mag": {"details": {"10.0": {}, "50.0": {}}}}},
              "CHPI": {"frequencies": []}}
    return derivs, simple


def test_a_meg_recording_s_record_has_every_family_measured_or_missing_with_why(tmp_path):
    run = _run(tmp_path)
    record = M.family_measures(run, *_results())
    families = record["families"]
    assert record["modality"] == "meg" and record["channel_types"] == ["mag", "grad"]
    assert record["definition"] == list(D.FAMILIES) and record["duration_s"] == pytest.approx(SECONDS, abs=0.01)
    assert record["settings"]["displacement_threshold_mm"] == 5.0 and record["settings"]["environmental_frequencies"] == []
    for family in ("channels", "segments", "line_noise", "cardiac", "ocular", "muscle"):
        assert families[family]["status"] == D.MEASURED, family
        assert families[family]["unit"] == D.UNITS[D.SCORED[family][0]]
    assert families["head_motion"] == {"status": D.MISSING, "value": None,
                                       "why": "Head positions not estimated. No coils.",
                                       "measures": {"head_motion": None}, "unit": "percent of time"}
    assert families["line_noise"]["other_peaks"] == {"mag": [10.0]}
    assert families["line_noise"]["line_frequency_from"] == "the PSD measure"
    assert families["muscle"]["value"] == pytest.approx(100 / SECONDS, abs=0.05)
    assert families["cardiac"]["n_events"] > 40 and families["ocular"]["n_events"] == 10
    assert families["ocular"]["blink_time_percent"] > 0 and len(families["ocular"]["intervals_s"]) == 10
    usable = record["usable"]
    assert usable["n_channels"] == 30 and usable["percent_channels"] == 100.0
    assert 0 < usable["percent_time"] < 100


def test_missing_families_say_why(tmp_path):
    run = _run(tmp_path, switches={"run_ECG": False, "run_Muscle": False, "run_Head": False}, line=None)
    eog = _reference("EOG", synth.BLINK_EVERY, 1.5, count=3)
    derivs, simple = _results(eog=eog)
    simple["PSD"] = {}
    families = M.family_measures(run, derivs, simple)["families"]
    assert families["cardiac"]["why"] == "the ECG measure is off ([GENERAL] ECG = False)"
    assert families["ocular"]["why"] == "fewer than 5 EOG reference events"
    assert families["muscle"]["why"] == "the muscle measure is off ([GENERAL] Muscle = False)"
    assert families["head_motion"]["why"] == "the head motion measure is off ([GENERAL] Head = False)"
    assert families["line_noise"]["why"] == "no line frequency is known and none stands out of the spectrum"
    run = _run(tmp_path / "b")
    empty = _reference("ECG", 1.0, count=0)
    late = _reference("EOG", 0.02, start=0.05, count=6)             # windows before the start
    derivs, simple = _results(muscle=False, ecg=empty, eog=late)
    families = M.family_measures(run, derivs, simple)["families"]
    assert families["cardiac"]["why"] == "the ECG measure found no reference events"
    assert families["ocular"]["why"].startswith("fewer than 5 reference events with a whole window")
    assert families["muscle"]["why"].startswith("the muscle measure has no z-score trace")


def _no_blink_reference(carries) -> QC_derivative:
    """An EOG reference table as the calculation writes it when the best EOG channel's peaks are shown for
    inspection: ``carries`` is its first ``carries_blinks`` (False: no EOG channel carries blinks), the peaks
    regular, ten of them."""
    reference = _reference("EOG", synth.BLINK_EVERY, 1.5)
    reference.content["carries_blinks"] = [carries] + [None] * (len(reference.content) - 1)
    return reference


def test_the_ocular_family_is_missing_when_no_eog_channel_carries_blinks(tmp_path):
    # The peaks of an EOG channel carrying no blink are not blinks (meg_qc.reference_tables, as the BIDS
    # layout's events file reads them): the family is missing and says so, and costs no usable time.
    derivs, simple = _results(eog=_no_blink_reference(False))
    record = M.family_measures(_run(tmp_path), derivs, simple)
    ocular = record["families"]["ocular"]
    assert ocular == {"status": D.MISSING, "value": None,
                      "why": "no EOG channel carries blinks: the peaks found on the EOG are not blinks",
                      "measures": {"ocular": None}, "unit": "percent of variance"}
    assert record["families"]["cardiac"]["status"] == D.MEASURED
    carried = M.family_measures(_run(tmp_path / "b"), *_results(eog=_no_blink_reference(True)))
    assert carried["families"]["ocular"]["status"] == D.MEASURED and carried["families"]["ocular"]["n_events"] == 10
    assert record["usable"]["percent_time"] > carried["usable"]["percent_time"]   # no blink intervals counted
    assert P.reference_of(derivs["EOG"], "EOG")["no_blinks"] is True
    assert P.reference_of(derivs["ECG"], "ECG")["no_blinks"] is False


def test_head_motion_measured_and_a_synthetic_reference_said(tmp_path):
    run = _run(tmp_path)
    head = {"percent_time_above_displacement": 12.5, "max_displacement_mm": 6.0, "fd_mean_mm": 0.2,
            "displacement_threshold_mm": 5.0, "coverage_percent": 100.0, "source": "cHPI coils fitted by MNE"}
    derivs, simple = _results(head=head, ecg=_reference("ECG", 60 / synth.HEART_RATE, 0.4, source="megnet"))
    families = M.family_measures(run, derivs, simple)["families"]
    assert families["head_motion"]["status"] == D.MEASURED and families["head_motion"]["value"] == 12.5
    assert families["cardiac"]["reference_source"] == "megnet" and families["cardiac"]["synthetic"] is True


def test_an_eeg_recording_and_a_ctf_one(tmp_path):
    record = M.family_measures(_run(tmp_path, meg=False), *_results())
    assert record["modality"] == "eeg" and record["families"]["head_motion"]["status"] == D.NOT_APPLICABLE
    assert record["families"]["channels"]["types"]["eeg"]["flat_floor"] == 1e-7
    # A CTF recording's gradiometers (typed grad, T/m in the header) are judged as fields (T).
    ctf = M.family_measures(_run(tmp_path / "c", system="CTF"), *_results())
    assert ctf["families"]["channels"]["types"]["grad"]["flat_floor"] == 1e-14
    meg = M.family_measures(_run(tmp_path / "d"), *_results())
    assert meg["families"]["channels"]["types"]["grad"]["flat_floor"] == 1e-12


def test_the_recording_as_recorded_is_cropped_as_analyzed(tmp_path):
    run = _run(tmp_path, crop=(5.0, 25.0))
    raw = M._original(run)
    assert raw.times[-1] == pytest.approx(20.0, abs=0.01)
    run = _run(tmp_path / "b", crop=(0, 500.0))                  # past the end: the whole recording
    assert M._original(run).times[-1] == pytest.approx(SECONDS - 1 / SFREQ, abs=1e-6)


def test_no_whole_segment_and_no_working_channel_are_said(tmp_path):
    run = _run(tmp_path)
    rec = M._Recording(run, *_results())
    rec.settings = dict(rec.settings, segment_length=100.0)      # longer than the recording
    M._windows(rec)
    segments = M._segments(rec)
    assert segments["status"] == D.MISSING and segments["why"] == "no whole segment, or no working channel"
    assert rec.working("mag") == rec.types["mag"]                # before the Channels family ran: every channel


def test_a_failure_s_record(tmp_path):
    run = _run(tmp_path, meg=False)
    record = M.failed_record(run, ValueError("no data"))
    assert record["modality"] == "eeg" and record["error"] == "ValueError: no data"
    assert record["families"]["head_motion"]["status"] == D.NOT_APPLICABLE
    assert record["families"]["cardiac"]["why"].endswith("(ValueError: no data)")


def _run_at(tmp_path, sfreq, seconds, dead=None, **settings):
    """A MEG recording at ``sfreq`` for ``seconds`` (its channels' names), one
    channel dead (all zeros) when ``dead`` names it."""
    path = synth.recording(str(tmp_path / "r_meg.fif"), sfreq=sfreq, seconds=seconds, meg=True, line=50.0, n_mag=10)
    if dead:
        raw = mne.io.read_raw_fif(path, preload=True, verbose=False)
        raw._data[raw.ch_names.index(dead)] = 0.0
        raw.save(path, overwrite=True, verbose=False)
    run = _run(tmp_path / "x")
    for name in ("raw_cropped_filtered_resampled", "raw_cropped_filtered", "raw_cropped"):
        setattr(run.initial, name, path)
    run.data_file = path
    run.all_qc_params["PSD"]["freq_max"] = settings.get("freq_max", 140.0)
    return run


def test_the_record_exactly_its_keys_rounding_and_settings(tmp_path):
    run = _run_at(tmp_path, 300.0, 40.004, dead="MEG0021")     # 12,001 samples: 40.0033 s
    derivs, simple = _results()
    record = M.family_measures(run, derivs, simple)
    assert set(record) == {"description", "meegqc_version", "measures_version", "modality", "channel_types",
                           "definition", "duration_s", "settings", "families", "usable"}
    assert record["duration_s"] == 40.003 and record["measures_version"] == D.MEASURES_VERSION
    assert "Channels: percent of channels flat" in record["description"] and record["meegqc_version"]
    assert set(record["settings"]) == set(D.MEASURE_SETTINGS) | {"threshold_muscle", "displacement_threshold_mm"}
    assert record["settings"]["threshold_muscle"] == 5.0
    families = record["families"]
    channels = families["channels"]
    assert channels["value"] == 3.3333 and channels["measures"] == {"channels": 3.3333}
    assert channels["types"]["mag"]["flat"] == ["MEG0021"] and set(channels) == {"status", "value", "types",
                                                                                   "measures", "unit"}
    segments = families["segments"]
    lost = sorted({k for t in segments["types"].values() for k in t.get("lost", [])})
    assert segments["lost"] == lost and segments["segment_length_s"] == 2.0
    assert segments["value"] == round(100.0 * len(lost) / segments["types"]["mag"]["n_segments"], 4)
    muscle = families["muscle"]
    assert set(muscle) == {"status", "value", "seconds", "threshold_z", "min_length_good_s", "intervals_s",
                           "measures", "unit"}
    ocular = families["ocular"]
    assert ocular["band_hz"] == [1.0, 10.0] and ocular["window_s"] == [-0.2, 0.4]
    assert families["cardiac"]["band_hz"] == [5.0, 35.0] and set(families["cardiac"]["types"]) == {"mag", "grad"}
    usable = record["usable"]
    assert usable == {"percent_time": usable["percent_time"], "percent_channels": 96.6667, "n_channels": 30,
                      "duration_s": 40.003}
    from meg_qc.calculation.gqi2 import timeline as T
    expected = T.usable_time(40.0033333, [[[k * 2.0, (k + 1) * 2.0] for k in lost], muscle["intervals_s"],
                                         ocular["intervals_s"], []])
    assert usable["percent_time"] == expected


def test_the_line_noise_record_at_a_low_rate_with_head_localization_coils(tmp_path):
    run = _run_at(tmp_path, 200.0, 40.0)                        # Nyquist 100: 100 Hz is beyond the fit
    derivs, simple = _results()
    simple["CHPI"] = {"frequencies": [83.0, 200.0]}
    line = M.family_measures(run, derivs, simple)["families"]["line_noise"]
    assert set(line) == {"status", "value", "measures", "types", "other_peaks", "line_frequency",
                         "line_frequency_from", "chpi_frequencies", "frequencies", "piece_length_s", "unit"}
    assert line["frequencies"] == [50.0] and line["chpi_frequencies"] == [83.0] and line["piece_length_s"] == 10.0
    assert line["measures"] == {"line_noise": line["value"], "line_noise_extent": line["measures"]["line_noise_extent"]}
    assert set(line["types"]["mag"]["chpi_db"]) == {"83"} and line["line_frequency"] == 50.0
    # Without the PSD measure's: the recording's own, else its spectrum's peak.
    simple["PSD"] = {}
    assert M.family_measures(run, derivs, simple)["families"]["line_noise"]["line_frequency_from"] == (
        "the peak of the median spectrum")


def test_the_ocular_intervals_and_head_motion_exactly(tmp_path):
    run = _run(tmp_path)
    head = {"percent_time_above_displacement": 2.5, "displacement_threshold_mm": 5.0}
    table = pd.DataFrame({"t": [0.0, 1.0], "displacement": [0.0, 6.0]})
    derivs, simple = _results(head=head)
    derivs["Head movement artifacts"] = [QC_derivative(table, "HeadMotion", "df")]
    record = M.family_measures(run, derivs, simple)
    families = record["families"]
    eog = P.reference_of(derivs["EOG"], "EOG")
    width = P.half_height_width(eog["mean_wave"], eog["mean_wave_times"])
    events = P.usable_events(eog, SFREQ, int(SFREQ * SECONDS), "ocular")
    assert families["ocular"]["intervals_s"] == [[round(e / SFREQ - width / 2, 3), round(e / SFREQ + width / 2, 3)]
                                                 for e in events]
    assert families["head_motion"]["intervals_s"] == [[1.0, 2.0]] and families["head_motion"]["value"] == 2.5
    derivs, simple = _results(head={"skipped": True})
    assert M.family_measures(run, derivs, simple)["families"]["head_motion"]["why"] == "no head positions"
    eeg = M.family_measures(_run(tmp_path / "e", meg=False), *_results())["families"]["head_motion"]
    assert eeg == {"status": D.NOT_APPLICABLE, "value": None,
                   "why": "head motion is a MEG family (head localization)", "measures": {"head_motion": None},
                   "unit": "percent of time"}


def test_the_crop_of_the_recording_as_recorded_at_its_bounds(tmp_path):
    run = _run(tmp_path, crop=(5.0, None))
    assert M._original(run).times[-1] == pytest.approx(SECONDS - 5.0 - 1 / SFREQ, abs=1e-6)
    run = _run(tmp_path / "b", crop=(0, SECONDS - 1 / SFREQ))  # the end exactly: no crop
    assert M._original(run).n_times == int(SFREQ * SECONDS)


def test_the_working_channels_leave_the_broken_out(tmp_path):
    run = _run_at(tmp_path, 250.0, 40.0, dead="MEG0011")
    rec = M._Recording(run, *_results())
    M._windows(rec)
    M._channels(rec)
    assert "MEG0011" not in rec.working("mag") and len(rec.working("mag")) == 9 and rec.working("grad") == rec.types["grad"]
    assert M._measured(None) == {"status": D.MISSING, "value": None}


def test_a_failure_s_record_exactly(tmp_path):
    run = _run(tmp_path)
    record = M.failed_record(run, KeyError("x"))
    assert set(record) == {"description", "meegqc_version", "measures_version", "modality", "families", "usable",
                           "error"}
    assert record["modality"] == "meg" and record["usable"] == {} and record["error"] == "KeyError: 'x'"
    assert record["measures_version"] == D.MEASURES_VERSION and record["meegqc_version"]
    assert record["families"]["head_motion"]["status"] == D.MISSING
    run.initial = types.SimpleNamespace()
    assert M.failed_record(run, KeyError("x"))["modality"] == "meg"
    eeg = M.failed_record(_run(tmp_path / "e", meg=False), KeyError("x"))
    assert eeg["families"]["head_motion"] == {"status": D.NOT_APPLICABLE, "value": None,
                                              "why": "head motion is a MEG family", "measures": {"head_motion": None},
                                              "unit": "percent of time"}


def test_the_families_from_segments_and_channels_flagged_and_their_usable_time_exactly(tmp_path):
    """The record's Channels and Segments from known segments, and the usable
    time and channels from the families' intervals, worked out by hand."""
    run = _run(tmp_path)
    rec = M._Recording(run, *_results())
    rng = np.random.default_rng(15)
    std = 1.0 + 0.05 * rng.normal(size=(10, 30))
    step = 2.0 + 0.1 * rng.normal(size=(10, 30))
    std[:6, 4] *= 4.0                                   # segment 4 lost on the magnetometers
    win = A.Windows([f"M{k}" for k in range(10)], std, step, std.mean(axis=1), [112] * 10, 2.0,
                    robust=1e-13 * (1.0 + 0.05 * rng.normal(size=(10, 1))))
    win.robust[8] = 1e-16                               # flat
    win.robust[9] = 50e-13                              # unusually variable
    rec.windows = {"mag": win}
    rec.types = {"mag": win.names}
    rec.settings = dict(D.MEASURE_SETTINGS)
    channels = M._channels(rec)
    assert channels["value"] == 20.0 and channels["types"]["mag"]["flat"] == ["M8"]
    assert channels["types"]["mag"]["unusually_variable"] == ["M9"]
    segments = M._segments(rec)
    assert segments["lost"] == [4] and segments["value"] == 3.3333 and segments["types"]["mag"]["lost"] == [4]
    rec.duration_s = 60.0
    families = {"channels": channels, "segments": segments, "muscle": {"intervals_s": [[10.0, 11.0]]},
                "ocular": {"intervals_s": [[20.0, 20.5]]}, "head_motion": {"intervals_s": [[30.0, 31.0]]}}
    assert M._usable(rec, families) == {"percent_time": 92.5, "percent_channels": 80.0, "n_channels": 10,
                                        "duration_s": 60.0}
    # No whole segment: missing, with each type's record and the segments' length.
    rec.windows = {"mag": A.Windows(win.names, np.zeros((10, 0)), np.zeros((10, 0)), win.whole_std, [112] * 10, 2.0)}
    none = M._segments(rec)
    assert none["status"] == D.MISSING and none["segment_length_s"] == 2.0 and set(none["types"]) == {"mag"}


def test_head_localization_frequencies_near_the_top_of_the_band_are_left_out(tmp_path):
    run = _run(tmp_path)                                 # 250 Hz: the band up to 125 Hz
    derivs, simple = _results()
    simple["CHPI"] = {"frequencies": [120.0, 121.0]}
    run.all_qc_params["GQI2"]["measures"]["environmental_frequencies"] = [119.5]    # within 1 Hz of a cHPI coil's
    line = M.family_measures(run, derivs, simple)["families"]["line_noise"]
    assert line["chpi_frequencies"] == [120.0] and line["frequencies"] == [50.0, 100.0]
    assert line["measures"]["line_noise"] == line["value"] != line["measures"]["line_noise_extent"]
    simple.pop("CHPI")                                   # no head localization measure at all
    assert M.family_measures(run, derivs, simple)["families"]["line_noise"]["chpi_frequencies"] == []


def test_the_line_frequency_is_the_recording_s_when_the_psd_measure_has_none(tmp_path):
    run = _run(tmp_path)
    raw = mne.io.read_raw_fif(run.initial.raw_cropped_filtered, preload=True, verbose=False)
    raw.info["line_freq"] = 60.0
    path = str(tmp_path / "r60_meg.fif")
    raw.save(path, verbose=False)
    run.initial.raw_cropped_filtered = path
    derivs, simple = _results()
    simple["PSD"] = {}
    line = M.family_measures(run, derivs, simple)["families"]["line_noise"]
    assert line["line_frequency"] == 60.0 and line["line_frequency_from"] == "the recording"


def test_a_crop_starting_within_the_first_second_and_ending_past_the_recording(tmp_path):
    run = _run(tmp_path, crop=(0.5, 500.0))
    assert M._original(run).times[-1] == pytest.approx(SECONDS - 0.5 - 1 / SFREQ, abs=1e-6)



def test_the_hook_times_its_stage_and_the_headline_reads_a_missing_segments_record(tmp_path):
    run = _run(tmp_path)
    derived = M.family_measures_derivs(run, *_results())
    assert derived[0].name == "FamilyMeasures" and [s.name for s in run.timer.stages] == ["family_measures"]
    rec = M._Recording(run, *_results())
    rec.duration_s = 40.0
    families = {"channels": {"types": {}}, "segments": {"status": D.MISSING, "value": None, "segment_length_s": 2.0},
                "muscle": {"intervals_s": [[0.0, 4.0]]}}
    assert M._usable(rec, families)["percent_time"] == 90.0
