"""The Global Quality Index finds, reads and writes its files through
meg_qc.outputs (MEEGQC_NEXT_ROUND_PLAN M2.2, step 4): the recordings and
their modality come from the inventory, never from a folder's name, every
file goes through ``outputs.write``, and the forms released versions wrote
are read."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from meg_qc.calculation.metrics import summary_report_GQI as gqi
from meg_qc.outputs import Analysis, next_attempt

SETTINGS = Path(__file__).resolve().parents[1] / "meg_qc" / "settings" / "settings.ini"


def _metrics(folder: Path, stem: str, modality: str) -> Path:
    chans = {f"CH{i:03d}": [0.1 * i, 0.0] for i in range(4)}
    sensor = "eeg" if modality == "eeg" else "mag"
    data = {
        "STD": {"STD_all_time_series": {sensor: {"percent_of_noisy_ch": 10.0, "percent_of_flat_ch": 0.0}}},
        "PTP_MANUAL": {"ptp_manual_all": {sensor: {"percent_of_noisy_ch": 5.0, "percent_of_flat_ch": 0.0}}},
        "PSD": {"PSD_global": {sensor: {"details": {"50.0": {
            "percent_of_this_noise_ampl_relative_to_all_signal_global": 5.0}}}}},
        "ECG": {"all_channels_ranked_by_ECG_contamination_level": {sensor: chans}, "description": "ECG"},
        "EOG": {"all_channels_ranked_by_EOG_contamination_level": {sensor: chans}, "description": "EOG"},
        "MUSCLE": {},
    }
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stem}_desc-SimpleMetrics_{modality}.json"
    path.write_text(json.dumps(data))
    return path


def _dataset(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "dataset_description.json").write_text(json.dumps({"Name": "Study", "BIDSVersion": "1.9.0"}))
    return path


def _analysis(dataset: Path) -> Analysis:
    root = dataset / "derivatives" / "MEEGqc"
    return Analysis(root=root, source=root, dataset=dataset)


def _table(analysis: Analysis, modality: str, attempt: int = 1) -> pd.DataFrame:
    path = (analysis.root / "summary_reports" / "group_metrics" / modality
            / f"desc-GlobalQualityIndexAttempt{attempt}_{modality}.tsv")
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


@pytest.mark.parametrize("order", ["today", "1.2.0"])
def test_the_modality_is_the_recordings_whatever_the_folders_are_called(tmp_path, order):
    """MEG recordings of a dataset kept in a folder named ``eeg``: the GQI
    used to test ``'/eeg/' in path`` (with a "/" a Windows path never has)
    and counted every one of them as EEG. In today's subject-first folders
    and in 1.2.0's, the modality before the subject."""
    dataset = _dataset(tmp_path / "eeg" / "study")
    analysis = _analysis(dataset)
    calc = analysis.root / "calculation"

    def folder(modality, subject):
        return calc / subject / modality if order == "today" else calc / modality / subject

    _metrics(folder("meg", "sub-01"), "sub-01_task-rest", "meg")
    _metrics(folder("meg", "sub-02"), "sub-02_task-rest", "meg")
    _metrics(folder("eeg", "sub-03"), "sub-03_task-rest", "eeg")
    gqi.generate_gqi_summary(analysis, str(SETTINGS))
    meg, eeg = _table(analysis, "meg"), _table(analysis, "eeg")
    assert list(meg["subject"]) == ["sub-01", "sub-02"] and set(meg["modality"]) == {"meg"}
    assert list(eeg["subject"]) == ["sub-03"] and set(eeg["modality"]) == {"eeg"}


def test_every_gqi_file_is_written_through_the_outputs_writer(tmp_path, monkeypatch):
    dataset = _dataset(tmp_path / "study")
    analysis = _analysis(dataset)
    calc = analysis.root / "calculation"
    _metrics(calc / "sub-01" / "ses-1" / "meg", "sub-01_ses-1_task-rest_run-1", "meg")
    _metrics(calc / "sub-02" / "eeg", "sub-02_task-rest", "eeg")
    before = {p for p in analysis.root.rglob("*") if p.is_file()}
    from meg_qc import outputs
    written, real_write = [], outputs.write

    def recording_write(analysis_, kind, content, **values):
        path = real_write(analysis_, kind, content, **values)
        written.append((kind, path))
        return path

    monkeypatch.setattr(gqi, "write", recording_write)
    monkeypatch.setattr("meg_qc.derivative_description.write", recording_write)
    gqi.generate_gqi_summary(analysis, str(SETTINGS))
    made = {p for p in analysis.root.rglob("*") if p.is_file()} - before
    assert made == {path for _, path in written}
    assert sorted(kind for kind, _ in written) == [
        "description", "gqi_recording", "gqi_recording", "gqi_settings", "gqi_table", "gqi_table"]
    summary = analysis.root / "summary_reports" / "global_quality_index_1" / "sub-01" / \
        "sub-01_ses-1_task-rest_run-1_desc-GlobalSummaryReportAttempt1_meg.json"
    assert json.loads(summary.read_text())["file_name"] == summary.name
    row = _table(analysis, "meg").iloc[0]
    assert (row["task"], row["session"], row["subject"]) == ("rest (run-1)", "1", "sub-01")


def test_the_forms_released_versions_wrote_are_read(tmp_path):
    """0.7.x (calculation/sub-X/, no modality folder), 1.0.8 to 1.1.0 (no
    ses-Y folder) and 1.1.1 to 1.2.0 (the modality first) beside today's
    form."""
    dataset = _dataset(tmp_path / "study")
    analysis = _analysis(dataset)
    calc = analysis.root / "calculation"
    _metrics(calc / "sub-01", "sub-01_task-rest", "meg")                          # 0.7.0
    _metrics(calc / "meg" / "sub-02", "sub-02_ses-1_task-rest", "meg")           # 1.0.8
    _metrics(calc / "meg" / "sub-03" / "ses-1", "sub-03_ses-1_task-rest", "meg")  # 1.1.1
    _metrics(calc / "sub-04", "sub-04_task-rest", "eeg")                          # 0.7.0, EEG
    _metrics(calc / "sub-05" / "ses-1" / "meg", "sub-05_ses-1_task-rest", "meg")  # today's
    gqi.generate_gqi_summary(analysis, str(SETTINGS))
    meg = _table(analysis, "meg")
    assert list(zip(meg["subject"], meg["session"])) == [("sub-01", ""), ("sub-02", "1"), ("sub-03", "1"),
                                                          ("sub-05", "1")]
    assert list(_table(analysis, "eeg")["subject"]) == ["sub-04"]


def test_an_attempt_without_recordings_keeps_its_number(tmp_path):
    """With no metrics to summarize, only the attempt's settings are
    written; the next attempt still gets the next number."""
    dataset = _dataset(tmp_path / "study")
    analysis = _analysis(dataset)
    gqi.generate_gqi_summary(analysis, str(SETTINGS))
    config = analysis.root / "summary_reports" / "config"
    assert sorted(p.name for p in config.iterdir()) == ["desc-GlobalQualityIndexAttempt1_settings.ini"]
    assert not (analysis.root / "summary_reports" / "global_quality_index_1").exists()
    assert next_attempt(analysis) == 2
    _metrics(analysis.root / "calculation" / "sub-01" / "meg", "sub-01_task-rest", "meg")
    gqi.generate_gqi_summary(analysis, str(SETTINGS))
    assert list(_table(analysis, "meg", attempt=2)["subject"]) == ["sub-01"]


def test_a_report_apart_from_the_calculation_summarizes_the_calculations_metrics(tmp_path):
    """Scenario C (decision D4): the GQI of an output folder that holds no
    calculation reads the dataset's own and writes into the output folder."""
    dataset = _dataset(tmp_path / "study")
    source = dataset / "derivatives" / "MEEGqc"
    _metrics(source / "calculation" / "sub-01" / "meg", "sub-01_task-rest", "meg")
    root = tmp_path / "out" / "study" / "derivatives" / "MEEGqc"
    gqi.generate_gqi_summary(Analysis(root=root, source=source, dataset=dataset), str(SETTINGS))
    assert list(_table(Analysis(root=root, source=root, dataset=dataset), "meg")["subject"]) == ["sub-01"]
    assert not (source / "summary_reports").exists()
