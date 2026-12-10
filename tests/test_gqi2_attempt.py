"""GQI 2 in the calculation and in every GQI attempt, beside GQI 1
(meg_qc.calculation.gqi2.measures and .attempt): a recording computed whole
stores its family measures; an attempt scores the stored measures, writes
each recording's GQI 2 and a table per modality with every channel type's own
columns, and a custom GQI 2 beside the standard when the settings make one;
GQI 1's files are the same with GQI 2 written beside them or not; a failure of
the family measures never fails the recording."""
from __future__ import annotations

import configparser
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path

import pandas as pd
import pytest

from meg_qc.calculation import meg_qc_pipeline as pipe
from meg_qc.calculation.gqi2 import attempt as gqi2_attempt
from meg_qc.calculation.gqi2 import definitions as D
from meg_qc.calculation.gqi2 import measures as M
from meg_qc.calculation.metrics import muscle_meg_qc
from meg_qc.calculation.metrics import summary_report_GQI as gqi
from meg_qc.outputs import Analysis, columns, recording_from_raw, scan

SETTINGS = Path(__file__).resolve().parents[1] / "meg_qc" / "settings" / "settings.ini"
_spec = importlib.util.spec_from_file_location("synthetic_meeg", Path(__file__).parent / "fixtures" / "synthetic_meeg.py")
synth = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(synth)


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    monkeypatch.setattr(muscle_meg_qc.time, "sleep", lambda seconds: None)


def _analysis(dataset: Path) -> Analysis:
    root = dataset / "derivatives" / "MEEGqc"
    return Analysis(root=root, source=root, dataset=dataset)


def _computed(tmp_path: Path, meg: bool = True, broken=None):
    """One synthetic recording computed and written whole, as a run does."""
    dataset = tmp_path / "ds"
    folder = dataset / "sub-01" / ("meg" if meg else "eeg")
    path = synth.recording(str(folder / f"sub-01_task-rest_{'meg' if meg else 'eeg'}.fif"), seconds=40.0,
                           with_stim=True, with_muscle=True, line=50.0, meg=meg, n_mag=12)
    (dataset / "dataset_description.json").write_text('{"Name": "x", "BIDSVersion": "1.9.0"}')
    settings, internal = synth.settings()
    for switch in ("run_STD", "run_PSD", "run_PTP_manual", "run_ECG", "run_EOG", "run_Muscle"):
        settings["default"][switch] = True
    analysis = _analysis(dataset)
    with contextlib.redirect_stdout(io.StringIO()) as said:
        out = pipe.process_one_recording(sub="01", data_file=path, analysis=analysis,
                                         all_qc_params=copy.deepcopy(settings), internal_qc_params=internal)
    return analysis, out, said.getvalue()


def _files(analysis: Analysis, pattern: str):
    return sorted(analysis.root.rglob(pattern))


def test_a_recording_stores_its_family_measures_and_an_attempt_scores_them(tmp_path):
    analysis, out, _said = _computed(tmp_path)
    assert out["status"] == "ok"
    stored = _files(analysis, "*_desc-FamilyMeasures_meg.json")
    assert len(stored) == 1
    record = json.loads(stored[0].read_text())
    assert record["modality"] == "meg" and record["channel_types"] == ["mag", "grad"]
    assert record["measures_version"] == D.MEASURES_VERSION and record["meegqc_version"]
    assert set(record["families"]) == set(D.FAMILIES)
    assert record["settings"]["channel_outlier_k"] == 5.0 and record["settings"]["threshold_muscle"] == 5.0
    assert record["families"]["line_noise"]["line_frequency"] == 50.0
    assert record["families"]["line_noise"]["measures"]["line_noise"] > 10     # the synthetic's mains
    assert record["families"]["cardiac"]["reference_source"] == "recorded"
    assert record["families"]["head_motion"]["status"] == D.MISSING           # [GENERAL] Head off by default
    with contextlib.redirect_stdout(io.StringIO()) as said:
        gqi.generate_gqi_summary(analysis, str(SETTINGS))
    assert "GQI 2 of attempt 1: 1 recording(s) scored" in said.getvalue()
    scored = json.loads(_files(analysis, "*_desc-GlobalQualityIndex2Attempt1_meg.json")[0].read_text())
    assert scored["gqi_version"] == 2 and scored["shown_version"] == 1 and scored["custom"] is None
    assert scored["measures_file"] == stored[0].name and scored["standard"]["missing"] == ["head_motion"]
    low, high = scored["standard"]["range"]
    assert low <= scored["standard"]["GQI"] <= high
    table = pd.read_csv(_files(analysis, "desc-GlobalQualityIndex2Attempt1_meg.tsv")[0], sep="\t")
    assert table.loc[0, "GQI2"] == scored["standard"]["GQI"] and table.loc[0, "subject"] == "sub-01"
    for kind in D.CHANNEL_TYPES:
        for column in ("channels_{}_percent", "line_noise_{}_level_db", "cardiac_{}_percent"):
            assert column.format(kind) in table.columns
    assert pd.isna(table.loc[0, "line_noise_eeg_level_db"]) and table.loc[0, "head_motion_status"] == D.MISSING
    assert table.loc[0, "cardiac_reference_source"] == "recorded"
    # Every column is described (meg_qc.outputs.columns), each channel type's too.
    assert columns.undescribed("gqi2_table", list(table.columns)) == []


def test_gqi1_writes_the_same_files_with_gqi2_beside_it_or_not(tmp_path, monkeypatch):
    analysis, _out, _said = _computed(tmp_path)
    with contextlib.redirect_stdout(io.StringIO()):
        gqi.generate_gqi_summary(analysis, str(SETTINGS))
    monkeypatch.setattr(gqi, "write_gqi2_attempt", lambda *a, **k: 0)
    with contextlib.redirect_stdout(io.StringIO()):
        gqi.generate_gqi_summary(analysis, str(SETTINGS))
    for one, two in (("GlobalSummaryReportAttempt1", "GlobalSummaryReportAttempt2"),
                     ("GlobalQualityIndexAttempt1_meg.tsv", "GlobalQualityIndexAttempt2_meg.tsv")):
        first, second = _files(analysis, f"*{one}*")[0], _files(analysis, f"*{two}*")[0]
        text = second.read_text().replace("Attempt2", "Attempt1")
        assert first.read_text() == text
    assert not _files(analysis, "*GlobalQualityIndex2Attempt2*")


def _custom_settings(tmp_path: Path, **values) -> str:
    config = configparser.ConfigParser()
    config.read(SETTINGS)
    for key, value in values.items():
        config["GlobalQualityIndex"][key] = str(value)
    path = tmp_path / "custom.ini"
    with open(path, "w") as fh:
        config.write(fh)
    return str(path)


def test_an_attempt_with_custom_settings_scores_a_custom_gqi2_beside_the_standard(tmp_path):
    analysis, _out, _said = _computed(tmp_path)
    with contextlib.redirect_stdout(io.StringIO()):
        gqi.generate_gqi_summary(analysis, _custom_settings(tmp_path, weight_line_noise=3, version=2))
    scored = json.loads(_files(analysis, "*_desc-GlobalQualityIndex2Attempt1_meg.json")[0].read_text())
    assert scored["shown_version"] == 2 and scored["custom"]["custom_because"] == ["weights other than equal"]
    assert scored["custom"]["GQI"] != scored["standard"]["GQI"]
    table = pd.read_csv(_files(analysis, "desc-GlobalQualityIndex2Attempt1_meg.tsv")[0], sep="\t")
    assert table.loc[0, "custom_GQI2"] == scored["custom"]["GQI"] and table.loc[0, "custom_because"]


def _measures_file(folder: Path, stem: str, modality: str, cardiac_source: str) -> None:
    families = {f: {"status": D.MEASURED, "value": 1.0, "measures": {m: 1.0 for m in D.SCORED[f]}}
                for f in D.DEFINITION[modality]}
    families["cardiac"].update(reference_source=cardiac_source, synthetic=cardiac_source != "recorded")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}_desc-FamilyMeasures_{modality}.json").write_text(json.dumps(
        {"modality": modality, "measures_version": 1, "meegqc_version": "x", "families": families}))
    (folder / f"{stem}_desc-SimpleMetrics_{modality}.json").write_text("{}")


def test_synthetic_references_count_unless_the_settings_leave_them_out(tmp_path):
    dataset = tmp_path / "ds"
    dataset.mkdir()
    (dataset / "dataset_description.json").write_text('{"Name": "x", "BIDSVersion": "1.9.0"}')
    analysis = _analysis(dataset)
    _measures_file(analysis.root / "calculation" / "sub-01" / "meg", "sub-01_task-rest", "meg", "megnet")
    _measures_file(analysis.root / "calculation" / "sub-02" / "eeg", "sub-02_task-rest", "eeg", "recorded")
    (analysis.root / "calculation" / "sub-03" / "meg").mkdir(parents=True)
    (analysis.root / "calculation" / "sub-03" / "meg" / "sub-03_task-rest_desc-SimpleMetrics_meg.json").write_text("{}")
    for exclude, attempt in ((False, 1), (True, 2)):
        with contextlib.redirect_stdout(io.StringIO()) as said:
            gqi.generate_gqi_summary(analysis, _custom_settings(tmp_path, exclude_synthetic_references=exclude))
        assert f"GQI 2 of attempt {attempt}: 2 recording(s) scored; 1 without stored family measures" in said.getvalue()
        meg = pd.read_csv(_files(analysis, f"desc-GlobalQualityIndex2Attempt{attempt}_meg.tsv")[0], sep="\t")
        eeg = pd.read_csv(_files(analysis, f"desc-GlobalQualityIndex2Attempt{attempt}_eeg.tsv")[0], sep="\t")
        assert list(meg["subject"]) == ["sub-01"] and list(eeg["subject"]) == ["sub-02"]
        assert meg.loc[0, "cardiac_status"] == D.MEASURED            # the standard counts every reference
        if exclude:
            scored = json.loads(_files(analysis, "sub-01*GlobalQualityIndex2Attempt2_meg.json")[0].read_text())
            assert scored["custom"]["families"]["cardiac"]["status"] == D.LEFT_OUT
            assert meg.loc[0, "custom_because"] == "exclude_synthetic_references"
            assert "cardiac" in scored["custom"]["missing"]
        else:
            assert pd.isna(meg.loc[0, "custom_GQI2"])


def test_an_eeg_recording_has_no_head_motion_and_a_failure_never_fails_the_recording(tmp_path, monkeypatch):
    analysis, out, _said = _computed(tmp_path, meg=False)
    record = json.loads(_files(analysis, "*_desc-FamilyMeasures_eeg.json")[0].read_text())
    assert record["modality"] == "eeg" and record["channel_types"] == ["eeg"]
    assert record["families"]["head_motion"]["status"] == D.NOT_APPLICABLE
    assert record["definition"] == list(D.DEFINITION["eeg"])

    def broken(*args, **kwargs):
        raise RuntimeError("broken on purpose")

    monkeypatch.setattr(M, "family_measures", broken)
    analysis, out, said = _computed(tmp_path / "again")
    assert out["status"] == "ok" and "GQI 2's family measures could not be computed: RuntimeError" in said
    record = json.loads(_files(analysis, "*_desc-FamilyMeasures_meg.json")[0].read_text())
    assert record["error"] == "RuntimeError: broken on purpose"
    assert {f["status"] for f in record["families"].values()} == {D.MISSING}


def test_the_table_row_has_every_family_and_channel_type_column():
    record = {"modality": "meg", "measures_version": 1, "families": {}, "usable": {"percent_time": 80.0}}
    scored = {"standard": {"GQI": 50.0, "range": [40.0, 60.0], "groups": {}, "families": {}, "missing": ["cardiac"]},
              "custom": None, "anchors": {"provisional": True}}
    row = gqi2_attempt.table_row(recording_from_raw("/x/sub-01/meg/sub-01_ses-a_task-rest_run-02_meg.fif"), scored,
                                 record)
    assert row["task"] == "rest" and row["run"] == "02" and row["session"] == "a" and row["GQI2_low"] == 40.0
    assert row["missing_families"] == "cardiac" and row["usable_time_percent"] == 80.0
    assert {f"{f}_status" for f in D.FAMILIES} <= set(row) and "segments_mag_percent" in row
    assert row["custom_GQI2"] is None and row["custom_because"] == ""


def test_a_table_row_exactly():
    """Every column of a GQI 2 table row, from a scored recording made by hand."""
    families = {
        "channels": {"status": D.MEASURED, "measures": {"channels": 1.5},
                     "types": {"mag": {"percent": 1.0, "percent_flat": 0.5, "percent_unusually_variable": 0.5}}},
        "segments": {"status": D.MEASURED, "measures": {"segments": 2.0}, "types": {"grad": {"percent": 3.0}}},
        "line_noise": {"status": D.MEASURED, "measures": {"line_noise": 4.0, "line_noise_extent": 5.0},
                       "types": {"eeg": {"level_db": 6.0, "extent_percent": 7.0}}, "line_frequency": 50.0},
        "cardiac": {"status": D.MEASURED, "measures": {"cardiac": 8.0}, "reference_source": "megnet",
                    "types": {"mag": {"percent": 9.0}}},
        "ocular": {"status": D.MISSING, "measures": {"ocular": None}, "blink_time_percent": None},
        "muscle": {"status": D.MEASURED, "measures": {"muscle": 10.0}, "seconds": 11.0},
        "head_motion": {"status": D.MEASURED, "measures": {"head_motion": 12.0}, "max_displacement_mm": 13.0,
                        "fd_mean_mm": 14.0},
    }
    record = {"modality": "meg", "measures_version": 1, "families": families,
              "usable": {"percent_time": 15.0, "percent_channels": 16.0}}
    groups = {"signal_integrity": {"score": 17.0, "low": 16.0, "high": 18.0},
              "physiological_artifacts": {"score": 19.0, "low": 18.5, "high": 19.5}}
    standard = {"GQI": 20.0, "range": [19.0, 21.0], "groups": groups, "missing": ["ocular"],
                "families": {f: {"status": r["status"], "score": 50.0 + k} for k, (f, r) in enumerate(families.items())}}
    custom = {"GQI": 22.0, "range": [21.0, 23.0], "groups": groups, "custom_because": ["missing = ignore", "x"]}
    scored = {"standard": standard, "custom": custom, "anchors": {"provisional": True}}
    row = gqi2_attempt.table_row(recording_from_raw("/x/sub-07/meg/sub-07_ses-b_task-tone_run-3_meg.fif"), scored,
                                 record)
    expected = {"task": "tone", "run": "3", "session": "b", "subject": "sub-07", "modality": "meg",
                "GQI2": 20.0, "GQI2_low": 19.0, "GQI2_high": 21.0, "signal_integrity": 17.0,
                "signal_integrity_low": 16.0, "signal_integrity_high": 18.0, "physiological_artifacts": 19.0,
                "physiological_artifacts_low": 18.5, "physiological_artifacts_high": 19.5,
                "missing_families": "ocular", "custom_GQI2": 22.0, "custom_GQI2_low": 21.0, "custom_GQI2_high": 23.0,
                "custom_signal_integrity": 17.0, "custom_signal_integrity_low": 16.0,
                "custom_signal_integrity_high": 18.0, "custom_physiological_artifacts": 19.0,
                "custom_physiological_artifacts_low": 18.5, "custom_physiological_artifacts_high": 19.5,
                "custom_because": "missing = ignore,x",
                "channels_percent": 1.5, "segments_percent": 2.0, "line_noise_level_db": 4.0,
                "line_noise_extent_percent": 5.0, "cardiac_percent": 8.0, "ocular_percent": None,
                "muscle_percent": 10.0, "head_motion_percent": 12.0,
                "line_frequency_hz": 50.0, "cardiac_reference_source": "megnet", "ocular_reference_source": None,
                "ocular_blink_time_percent": None, "muscle_seconds": 11.0, "head_motion_max_displacement_mm": 13.0,
                "head_motion_fd_mean_mm": 14.0, "usable_time_percent": 15.0, "usable_channels_percent": 16.0,
                "anchors_provisional": True, "measures_version": 1}
    for k, (family, rec) in enumerate(families.items()):
        expected[f"{family}_status"] = rec["status"]
        expected[f"{family}_score"] = 50.0 + k
    for kind in D.CHANNEL_TYPES:
        for name in ("channels_{}_percent", "channels_{}_flat_percent", "channels_{}_unusually_variable_percent",
                     "segments_{}_percent", "line_noise_{}_level_db", "line_noise_{}_extent_percent",
                     "cardiac_{}_percent", "ocular_{}_percent"):
            expected[name.format(kind)] = None
    expected.update({"channels_mag_percent": 1.0, "channels_mag_flat_percent": 0.5,
                     "channels_mag_unusually_variable_percent": 0.5, "segments_grad_percent": 3.0,
                     "line_noise_eeg_level_db": 6.0, "line_noise_eeg_extent_percent": 7.0, "cardiac_mag_percent": 9.0})
    assert row == expected
    # The score's status wins over the record's (a synthetic reference left out); missing families joined.
    standard["families"]["cardiac"]["status"] = D.LEFT_OUT
    standard["missing"] = ["ocular", "cardiac"]
    row = gqi2_attempt.table_row(recording_from_raw("/x/sub-07/meg/sub-07_task-tone_meg.fif"), scored, record)
    assert row["cardiac_status"] == D.LEFT_OUT and row["missing_families"] == "ocular,cardiac"
    # A family the score lacks takes the record's status; none at all, empty.
    standard["families"].pop("ocular")
    assert gqi2_attempt.table_row(recording_from_raw("/x/sub-07/meg/sub-07_task-tone_meg.fif"), scored,
                                  record)["ocular_status"] == D.MISSING
    families.pop("ocular")
    assert gqi2_attempt.table_row(recording_from_raw("/x/sub-07/meg/sub-07_task-tone_meg.fif"), scored,
                                  record)["ocular_status"] == ""
    # No run, no session, no task: empty, never a placeholder.
    bare = gqi2_attempt.table_row(recording_from_raw("/x/sub-07/meg/sub-07_meg.fif"), scored, record)
    assert (bare["task"], bare["run"], bare["session"]) == ("", "", "")


def test_an_attempt_without_settings_names_its_files_and_says_only_what_it_scored(tmp_path):
    analysis, _out, _said = _computed(tmp_path)
    with contextlib.redirect_stdout(io.StringIO()) as said:
        assert gqi2_attempt.write_attempt(analysis, scan(analysis), 7) == 1
    assert said.getvalue() == "GQI 2 of attempt 7: 1 recording(s) scored\n"
    path = _files(analysis, "*_desc-GlobalQualityIndex2Attempt7_meg.json")[0]
    stored = json.loads(path.read_text())
    assert stored["file_name"] == path.name and stored["shown_version"] == 1
