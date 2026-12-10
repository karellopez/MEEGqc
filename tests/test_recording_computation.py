"""One recording computed whole on a synthetic dataset (no data needed):
every metric on, their texts, tables and simple metrics where the pipeline
puts them; a metric that fails is recorded and leaves the others; a
recording that cannot be read is skipped; a write that fails is recorded as
failed (meg_qc.calculation.meg_qc_pipeline)."""
from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
from pathlib import Path

import pytest

from meg_qc.calculation import meg_qc_pipeline as pipe
from meg_qc.calculation.metrics import muscle_meg_qc
from meg_qc.outputs import Analysis, recording_from_raw

_spec = importlib.util.spec_from_file_location("synthetic_meeg", Path(__file__).parent / "fixtures" / "synthetic_meeg.py")
synth = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(synth)


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    monkeypatch.setattr(muscle_meg_qc.time, "sleep", lambda seconds: None)


@pytest.fixture
def case(tmp_path):
    folder = tmp_path / "ds" / "sub-01" / "meg"
    path = synth.recording(str(folder / "sub-01_task-rest_meg.fif"), seconds=30.0, with_stim=True,
                           with_muscle=True, line=50.0)
    (tmp_path / "ds" / "dataset_description.json").write_text('{"Name": "x", "BIDSVersion": "1.9.0"}')
    analysis = Analysis(root=tmp_path / "ds" / "derivatives" / "MEEGqc", source=tmp_path / "ds" / "derivatives" / "MEEGqc",
                        dataset=tmp_path / "ds")
    settings, internal = synth.settings()
    for switch in ("run_STD", "run_PSD", "run_PTP_manual", "run_ECG", "run_EOG", "run_Head", "run_Muscle"):
        settings["default"][switch] = True
    return path, analysis, settings, internal


def _compute(path, analysis, settings, internal):
    with contextlib.redirect_stdout(io.StringIO()) as said:
        out = pipe._compute_one_recording(path, recording=recording_from_raw(path), analysis=analysis,
                                          all_qc_params=copy.deepcopy(settings), internal_qc_params=internal)
    return out, said.getvalue()


def test_every_metric_of_a_recording(case):
    out, said = _compute(*case)
    assert out["ok"] and out["meg_system"] == "Triux"
    derivs = out["QC_derivs"]
    texts = next(d.content for d in derivs["Report_strings"])
    simple = next(d.content for d in derivs["Simple_metrics"])
    for name in ("Starting STD...", "Starting PSD...", "Starting Peak-to-Peak manual...", "Starting ECG...",
                 "Starting EOG...", "Starting Head movement calculation...", "Starting Muscle artifacts calculation...",
                 "REMOVING TRASH: SUCCEEDED"):
        assert name in said
    # Head motion needs continuous head localization, which the synthetic recording has not: said, no failure.
    assert out["metric_errors"] == [] and "METRIC_ERRORS" not in texts
    assert texts["HEAD"].startswith("Head positions not estimated. The recording has no continuous head localization")
    assert simple["ECG"]["reference_source"] == "recorded" and simple["EOG"]["reference_source"] == "recorded"
    assert simple["MUSCLE"]["total_number_of_events"] == len(derivs["High frequency (Muscle) artifacts"][0].content)
    assert "If the data was cropped" not in texts["STIMULUS"]
    assert list(texts)[:10] == ["INITIAL_INFO", "STD", "PSD", "PTP_MANUAL", "ECG", "EOG", "HEAD", "MUSCLE", "DRIFT",
                                "STIMULUS"]


@pytest.mark.parametrize("metric, attribute, label", [
    ("STD", "STD_meg_qc", "STD"), ("PSD", "PSD_meg_qc", "PSD"), ("PTP_MANUAL", "PP_manual_meg_qc", "PTP manual"),
    ("ECG", "ECG_meg_qc", "ECG"), ("EOG", "EOG_meg_qc", "EOG"), ("MUSCLE", "MUSCLE_meg_qc", "Muscle"),
    ("HEAD", "HEAD_movement_meg_qc", "Head"),
])
def test_a_metric_that_fails_is_recorded_and_leaves_the_others(case, monkeypatch, metric, attribute, label):
    def broken(*args, **kwargs):
        raise RuntimeError("broken on purpose")

    monkeypatch.setattr(pipe, attribute, broken)
    path, analysis, settings, internal = case
    settings["default"]["run_Head"] = metric == "HEAD"
    out, said = _compute(path, analysis, settings, internal)
    texts = next(d.content for d in out["QC_derivs"]["Report_strings"])
    assert texts[metric] == f"⚠ {label} metric failed: RuntimeError: broken on purpose"
    assert [e["error_type"] for e in out["metric_errors"]] == ["RuntimeError"]
    assert texts["METRIC_ERRORS"].startswith("⚠ 1 metric(s) failed for this recording (")
    assert "FAILED; the subject will continue without this metric." in said
    others = [m for m in ("STD", "PSD", "PTP_MANUAL", "ECG", "EOG", "MUSCLE", "HEAD") if m != metric]
    assert all(not texts[m].startswith("⚠") for m in others)


def test_only_eog_puts_the_plugins_components_with_the_eog(case, monkeypatch):
    import pandas as pd
    monkeypatch.setattr(pipe, "component_tables", lambda refs: [("megnet", pd.DataFrame({"component": [0]}))])
    path, analysis, settings, internal = case
    for switch in ("run_STD", "run_PSD", "run_PTP_manual", "run_ECG", "run_Head", "run_Muscle"):
        settings["default"][switch] = False
    out, _said = _compute(path, analysis, settings, internal)
    assert [d.name for d in out["QC_derivs"]["EOG"]][-1] == "EOGcomponentsmegnet"
    assert out["QC_derivs"]["ECG"] == []


def test_an_eeg_recording_has_no_head_motion(tmp_path):
    folder = tmp_path / "ds" / "sub-01" / "eeg"
    path = synth.recording(str(folder / "sub-01_task-rest_eeg.fif"), meg=False, seconds=20.0)
    analysis = Analysis(root=tmp_path / "out", source=tmp_path / "out", dataset=tmp_path / "ds")
    settings, internal = synth.settings()
    for switch in ("run_STD", "run_PSD", "run_PTP_manual", "run_ECG", "run_EOG", "run_Muscle"):
        settings["default"][switch] = False
    settings["default"]["run_Head"] = True
    settings["default"]["crop_tmax"] = 10.0
    out, said = _compute(path, analysis, settings, internal)
    texts = next(d.content for d in out["QC_derivs"]["Report_strings"])
    assert texts["HEAD"] == "Head motion metric is not available for EEG data (requires MEG cHPI coils)."
    assert "If the data was cropped for this calculation, the stimulus data is also cropped." in texts["STIMULUS"]


def test_a_recording_that_cannot_be_read_is_skipped(tmp_path):
    path = tmp_path / "ds" / "sub-01" / "meg" / "sub-01_task-rest_meg.fif"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not a FIF file")
    analysis = Analysis(root=tmp_path / "out", source=tmp_path / "out", dataset=tmp_path / "ds")
    settings, internal = synth.settings()
    out, said = _compute(str(path), analysis, settings, internal)
    assert out["ok"] is False and out["skip"]["metric"] == "initial_processing"
    assert "SKIPPING file (could not be loaded): sub-01_task-rest_meg.fif" in said
    result = pipe.process_one_recording("01", str(path), analysis, settings, internal)
    assert result["status"] == "skipped" and result["errors"][0]["file"] == "sub-01_task-rest_meg.fif"


def test_a_write_that_fails_is_recorded_as_failed(case, monkeypatch):
    path, analysis, settings, internal = case
    monkeypatch.setattr(pipe, "_compute_one_recording", lambda *a, **k: {"ok": True, "metric_errors": [],
                                                                          "QC_derivs": {}, "meg_system": "OTHER"})

    def no_disk(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(pipe, "_write_recording", no_disk)
    with contextlib.redirect_stdout(io.StringIO()) as said:
        result = pipe.process_one_recording("01", path, analysis, settings, internal)
    assert result["status"] == "failed" and result["errors"][0]["metric"] == "write_derivative"
    assert result["errors"][0]["error_type"] == "OSError"
    assert "Failed to write derivatives for sub-01_task-rest_meg.fif: OSError: disk full" in said.getvalue()


def test_the_bids_files_of_a_recording_that_cannot_be_written_are_said(case, monkeypatch, capsys):
    path, analysis, _settings, _internal = case
    monkeypatch.setattr(pipe.bids_files, "write_files", lambda *a, **k: (_ for _ in ()).throw(ValueError("no")))
    pipe._write_bids_files([], analysis, {})
    assert capsys.readouterr().out == ""

    class Written:
        recording = recording_from_raw(path)

    pipe._write_bids_files([Written()], analysis, {})
    assert "The BIDS-defined files of this recording could not be written (ValueError: no)." in capsys.readouterr().out
