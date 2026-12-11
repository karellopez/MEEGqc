"""The dataset report (QA and QC in one, M3.3c2) and the multi-dataset report (3.3c3) find and write their files
through meg_qc.outputs (MEEGQC_NEXT_ROUND_PLAN M2.2, step 6), under the names of decision 16, and name their sources
and the dataset reports they link to relative to where they are written, never as an absolute path (1.14 finding
(a), CROSS_PLATFORM_RULES 1.1 and 1.6). No test data: synthetic analysis folders with the GQI computed on them."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from meg_qc import summary_reading
from meg_qc import summary_records
from meg_qc.calculation.metrics import summary_report_GQI as gqi
from meg_qc.outputs import analysis_for
from meg_qc.report.dataset_build import make_dataset_reports
from meg_qc.report.multi_build import make_multi_dataset_reports

SETTINGS = Path(__file__).resolve().parents[1] / "meg_qc" / "settings" / "settings.ini"
CHANNELS = ("MEG0111", "MEG0121", "MEG0131", "MEG0141")
#: (subject, session) of each dataset's recordings.
RECORDINGS = (("01", "1"), ("02", None))
#: The links of a multi-dataset report to the dataset reports.
_LINKS = re.compile(r"<a href='([^']*desc-datasetReport_meg[^']*)'>([^<]*)</a>")
#: A multi-dataset report's name (decision 16).
_MULTI = re.compile(r"desc-multiDatasetReportDate\d{8}Time\d{6}_meg\.html")
#: The files the dataset report's Sources table names.
_SOURCES = re.compile(r"<td><code>([^<]*)</code></td>")


def _recording(folder: Path, stem: str, seed: int) -> None:
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    epochs = rng.lognormal(0.0, 0.3, (len(CHANNELS), 3)) * 1e-12
    table = {"Name": list(CHANNELS), "Type": ["mag"] * len(CHANNELS), "Lobe": ["Left Frontal"] * 4,
             "Lobe Color": ["#1f77b4"] * 4, "Sensor_location_0": [0.0, 0.02, 0.04, 0.02],
             "Sensor_location_1": [0.0, 0.02, 0.0, -0.02], "Sensor_location_2": [0.05, 0.06, 0.05, 0.06],
             "STD all": epochs.mean(axis=1)}
    table.update({f"STD epoch_{i}": epochs[:, i] for i in range(3)})
    pd.DataFrame(table).to_csv(folder / f"{stem}_desc-STDs_meg.tsv", sep="\t", index=False)
    pd.DataFrame({"ECG": [0.1, 0.2], "signal_source": ["recorded", None]}).to_csv(
        folder / f"{stem}_desc-ECGchannel_meg.tsv", sep="\t", index=False)
    chans = {name: [0.1 * i, 0.0] for i, name in enumerate(CHANNELS)}
    metrics = {
        "STD": {"STD_all_time_series": {"mag": {"percent_of_noisy_ch": 10.0, "percent_of_flat_ch": 0.0}}},
        "PTP_MANUAL": {"ptp_manual_all": {"mag": {"percent_of_noisy_ch": 5.0, "percent_of_flat_ch": 0.0}}},
        "PSD": {"PSD_global": {"mag": {"details": {"50.0": {
            "percent_of_this_noise_ampl_relative_to_all_signal_global": 5.0}}}}},
        "ECG": {"all_channels_ranked_by_ECG_contamination_level": {"mag": chans}, "description": "ECG"},
        "EOG": {"all_channels_ranked_by_EOG_contamination_level": {"mag": chans}, "description": "EOG"},
        "MUSCLE": {},
    }
    (folder / f"{stem}_desc-SimpleMetrics_meg.json").write_text(json.dumps(metrics))


def _recording_folder(calculation: Path, sub: str, ses, order: str) -> Path:
    """A recording's results folder: today's subject first, or 1.2.0's (the
    modality before the subject)."""
    session = [f"ses-{ses}"] if ses else []
    if order == "today":
        return calculation.joinpath(f"sub-{sub}", *session, "meg")
    return calculation.joinpath("meg", f"sub-{sub}", *session)


def _calculated_dataset(path: Path, seed: int = 0, order: str = "today") -> Path:
    """A dataset with its calculation (in today's form or 1.2.0's) and one
    GQI attempt in derivatives/MEEGqc."""
    (path / "sub-01").mkdir(parents=True)
    (path / "dataset_description.json").write_text(json.dumps({"Name": path.name, "BIDSVersion": "1.9.0"}))
    analysis = analysis_for(path, create=True, calculation=True)
    for i, (sub, ses) in enumerate(RECORDINGS):
        folder = _recording_folder(analysis.root / "calculation", sub, ses, order)
        stem = f"sub-{sub}" + (f"_ses-{ses}" if ses else "") + "_task-rest"
        _recording(folder, stem, seed + i)
    config = analysis.root / "config"
    config.mkdir()
    (config / "desc-UsedSettingsDate20261124Time180000_settings.ini").write_text("[GENERAL]\nx = 1\n")
    gqi.generate_gqi_summary(analysis, str(SETTINGS))
    return path




def _assert_no_absolute_path(text: str, *folders: Path) -> None:
    for folder in folders:
        for spelling in {str(folder), str(folder.resolve()), folder.as_posix()}:
            assert spelling not in text, spelling


@pytest.mark.parametrize("apart, order", [(False, "today"), (True, "today"), (False, "1.2.0")],
                         ids=["in the dataset", "apart from the calculation", "1.2.0's calculation"])
def test_the_dataset_reports_name_their_sources_relative_to_the_analysis(tmp_path, apart, order):
    """The one dataset report, QA and QC together, at its name of decision 16; no QC attempt page."""
    dataset = _calculated_dataset(tmp_path / "ds1", order=order)
    out = tmp_path / "out" if apart else None
    report = make_dataset_reports(str(dataset), derivatives_base=None if out is None else str(out),
                                  analysis_mode="non-profile")["meg"]
    root = (out / "ds1" if apart else dataset) / "derivatives" / "MEEGqc"
    # At the top of reports/, the modality only in the name (plan 14g).
    assert report == root / "reports" / "desc-datasetReport_meg.html"
    assert not list(root.rglob("desc-datasetQcReport*")), "the QC attempt pages are no longer written"
    text = report.read_text(encoding="utf-8")
    listed = set(_SOURCES.findall(text))
    # The summaries are written beside the results, in the folders their form has (1.2.0's too).
    recordings = tuple(f"{_recording_folder(Path('calculation'), sub, ses, order).as_posix()}/sub-{sub}"
                       + (f"_ses-{ses}" if ses else "") + "_task-rest" for sub, ses in RECORDINGS)
    assert {f"{stem}_desc-{desc}_meg.{ext}" for stem in recordings
            for desc, ext in (("ChannelSummary", "tsv"), ("EpochSummary", "tsv"), ("Summary", "json"),
                              ("SimpleMetrics", "json"))} <= listed
    assert {"calculation/desc-DatasetRecordings_meg.tsv", "calculation/desc-DatasetSummaryIndex_meg.json",
            "calculation/task-rest_desc-DatasetSTDs_meg.tsv",
            "summary_reports/group_metrics/meg/desc-GlobalQualityIndexAttempt1_meg.tsv"} <= listed
    _assert_no_absolute_path(text, tmp_path)
    # Nothing was written beside the calculation when the reports go elsewhere but the summaries it lacked, into
    # it, where meegqc-summarize writes them.
    if apart:
        assert not (dataset / "derivatives" / "MEEGqc" / "reports").exists()
        assert not list((out / "ds1" / "derivatives" / "MEEGqc").rglob("*desc-Dataset*"))
    calculation = dataset / "derivatives" / "MEEGqc" / "calculation"
    assert (calculation / "desc-DatasetSummaryIndex_meg.json").is_file()


def test_the_multi_dataset_report_links_each_dataset_report_relative(tmp_path):
    """Belonging to no dataset: reports/multi-dataset/ of the first dataset's analysis, its name of decision 16. The
    dataset reports it links to were missing: built first, each in its own dataset, and linked by a relative path."""
    first, second = _calculated_dataset(tmp_path / "ds1", 0), _calculated_dataset(tmp_path / "ds2", 7)
    lines = []
    report = make_multi_dataset_reports([str(first), str(second)], analysis_mode="non-profile",
                                        logger=lines.append)["meg"]
    assert report.parent == first / "derivatives" / "MEEGqc" / "reports" / "multi-dataset"
    assert _MULTI.fullmatch(report.name)
    text = report.read_text(encoding="utf-8")
    assert sorted(set(_LINKS.findall(text)), key=lambda link: link[1]) == [
        ("../desc-datasetReport_meg.html", "ds1"),
        ("../../../../../ds2/derivatives/MEEGqc/reports/desc-datasetReport_meg.html", "ds2")]
    for link, _name in _LINKS.findall(text):
        assert (report.parent / link).resolve().is_file(), link
    assert any("building 2 dataset report(s) first" in line for line in lines)
    assert sum("dataset report" in line and "built:" in line for line in lines) == 2
    _assert_no_absolute_path(text, tmp_path)


def test_without_the_dataset_reports_a_dataset_is_listed_with_its_command(tmp_path):
    """--no-dataset-reports (build_missing False): nothing is built; each dataset is named without a link, with the
    command that builds its report. A report older than its calculation (its GQI attempt computed again) is built
    again; a current one is linked as it is."""
    first, second = _calculated_dataset(tmp_path / "ds1", 0), _calculated_dataset(tmp_path / "ds2", 7)
    report = make_multi_dataset_reports([str(first), str(second)], build_missing=False)["meg"]
    text = report.read_text(encoding="utf-8")
    assert not _LINKS.findall(text) and not list(tmp_path.rglob("desc-datasetReport_*"))
    for ds in ("ds1", "ds2"):
        assert f"run-meegqc-plotting --inputdata {ds} --dataset-report" in text
    _assert_no_absolute_path(text, tmp_path)
    built = make_dataset_reports(str(first))["meg"]
    old_time = built.stat().st_mtime
    import os
    import time
    os.utime(built, (old_time - 100, old_time - 100))
    gqi.generate_gqi_summary(analysis_for(first, create=True), str(SETTINGS))   # a new attempt: newer
    time.sleep(0.05)
    lines = []
    make_multi_dataset_reports([str(first), str(second)], logger=lines.append)
    said = next(line for line in lines if "first:" in line)
    assert "ds1 (MEG: older)" in said and "ds2 (MEG: missing)" in said
    assert built.stat().st_mtime > old_time - 100


def test_a_dataset_that_cannot_be_written_gets_its_report_beside_the_multi_dataset_report(tmp_path):
    """A read-only dataset (a shared one): its report goes into dataset-reports/<dataset>/ beside the multi-dataset
    report, the link pointing there; a second run finds it there and builds nothing."""
    import os
    import stat
    first, second = _calculated_dataset(tmp_path / "ds1", 0), _calculated_dataset(tmp_path / "ds2", 7)
    make_dataset_reports(str(second))   # summaries ready, then the folder is made read-only
    (second / "derivatives" / "MEEGqc" / "reports" / "desc-datasetReport_meg.html").unlink()
    frozen = [p for p in (second / "derivatives").rglob("*")] + [second / "derivatives"]
    for p in frozen:
        os.chmod(p, p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    try:
        report = make_multi_dataset_reports([str(first), str(second)])["meg"]
        beside = report.parent / "dataset-reports" / "ds2" / "desc-datasetReport_meg.html"
        assert beside.is_file()
        text = report.read_text(encoding="utf-8")
        assert ("dataset-reports/ds2/desc-datasetReport_meg.html", "ds2") in _LINKS.findall(text)
        assert "ds2</a> <span class='muted'>(built beside this report)</span>" in text
        lines = []
        make_multi_dataset_reports([str(first), str(second)], logger=lines.append)
        assert not any("first:" in line for line in lines), "found where it was built"
    finally:
        for p in frozen:
            os.chmod(p, p.stat().st_mode | stat.S_IWUSR)


def test_the_missing_dataset_reports_are_said_with_an_estimate(tmp_path):
    """What the GUI asks about: each dataset report to build, its modality, why and about how long it takes."""
    from meg_qc.report.multi_build import SECONDS_PER_RECORDING, SECONDS_START, missing_reports
    first, second = _calculated_dataset(tmp_path / "ds1", 0), _calculated_dataset(tmp_path / "ds2", 7)
    make_dataset_reports(str(first))
    missing = missing_reports([str(first), str(second)])
    assert [(m.name, m.modality, m.state, m.recordings) for m in missing] == [("ds2", "meg", "missing", 2)]
    assert missing[0].seconds == SECONDS_START + 2 * SECONDS_PER_RECORDING["meg"]


def test_the_multi_dataset_report_builds_its_dataset_reports_side_by_side(tmp_path):
    """With two jobs the missing dataset reports are built in a process each: the same reports, the same links."""
    first, second = _calculated_dataset(tmp_path / "ds1", 0), _calculated_dataset(tmp_path / "ds2", 7)
    report = make_multi_dataset_reports([str(first), str(second)], n_jobs=2)["meg"]
    assert len(set(_LINKS.findall(report.read_text(encoding="utf-8")))) == 2


def test_the_multi_dataset_report_goes_straight_where_the_path_given_says(tmp_path):
    """--output_report: a dataset's rule, beside the path, the modality in the name, or in the folder given (plan
    14g); nothing in the first dataset's analysis but the dataset reports it links to."""
    first, second = _calculated_dataset(tmp_path / "ds1", 0), _calculated_dataset(tmp_path / "ds2", 7)
    given = tmp_path / "custom" / "comparison.html"
    report = make_multi_dataset_reports([str(first), str(second)], output_report_path=str(given))["meg"]
    assert report == given.with_name("comparison_meg.html") and report.is_file()
    folder = tmp_path / "into"
    folder.mkdir()
    report = make_multi_dataset_reports([str(first), str(second)], output_report_path=str(folder))["meg"]
    assert report.parent == folder and _MULTI.fullmatch(report.name)
    assert not list(first.rglob("*multiDataset*")), "nothing in the first dataset's analysis"


@pytest.mark.parametrize("form", ["existing folder", "separator at the end", "no suffix"])
def test_every_dataset_level_report_goes_into_a_folder_given(tmp_path, form):
    first, second = _calculated_dataset(tmp_path / "ds1", 0), _calculated_dataset(tmp_path / "ds2", 7)
    folder = tmp_path / "out"
    if form == "existing folder":
        folder.mkdir()
    given = str(folder) + ("/" if form == "separator at the end" else "")
    dataset = make_dataset_reports(str(first), output_report_path=given)["meg"]
    across = make_multi_dataset_reports([str(first), str(second)], output_report_path=given)["meg"]
    assert dataset == folder / "desc-datasetReport_meg.html"
    assert across.parent == folder and _MULTI.fullmatch(across.name)


def test_every_dataset_level_report_goes_beside_a_file_given(tmp_path):
    first, second = _calculated_dataset(tmp_path / "ds1", 0), _calculated_dataset(tmp_path / "ds2", 7)
    given = tmp_path / "out" / "report.html"
    assert make_dataset_reports(str(first), output_report_path=str(given))["meg"] == given.with_name("report_meg.html")
    across = make_multi_dataset_reports([str(first), str(second)], output_report_path=str(given.with_name("multi.html")))
    assert across["meg"] == given.with_name("multi_meg.html")
    assert sorted(p.name for p in given.parent.iterdir()) == ["multi_meg.html", "report_meg.html"]


def test_the_rule_a_report_path_follows(tmp_path):
    from meg_qc.outputs import names_a_file, report_path
    (tmp_path / "dir.html").mkdir()
    assert names_a_file(tmp_path / "a.html") and not names_a_file(tmp_path / "a")
    assert not names_a_file(str(tmp_path / "a.html") + "/") and not names_a_file(tmp_path / "dir.html")
    assert report_path(tmp_path / "a.html", "eeg", "x_eeg.html") == tmp_path / "a_eeg.html"
    assert report_path(tmp_path / "a", "eeg", "x_eeg.html") == tmp_path / "a" / "x_eeg.html"
    assert report_path(tmp_path / "dir.html", "meg", "x_meg.html") == tmp_path / "dir.html" / "x_meg.html"


def test_the_dataset_report_reads_the_forms_released_versions_wrote(tmp_path):
    """0.7.x (calculation/sub-X/), 0.9.0 to 1.0.7 (underscore names, read under today's desc), 1.0.8 to 1.1.0 (no
    ses-Y folder) and 1.1.1 to 1.2.0 (the modality first) beside today's."""
    root = tmp_path / "MEEGqc"
    calc = root / "calculation"
    _recording(calc / "sub-01", "sub-01_task-rest", 0)                        # 0.7.0
    _recording(calc / "meg" / "sub-02", "sub-02_ses-1_task-rest", 1)          # 1.0.8
    _recording(calc / "meg" / "sub-03" / "ses-1", "sub-03_ses-1_task-rest", 2)  # 1.1.1
    _recording(calc / "sub-05" / "ses-1" / "meg", "sub-05_ses-1_task-rest", 3)  # today's
    old = calc / "meg" / "sub-04" / "sub-04_task-rest_desc-Noisy_epochs_on_std_base_mag_meg.tsv"
    old.parent.mkdir(parents=True)
    old.write_text("Name\tType\nMEG0111\tmag\n")                              # 0.9.0
    from meg_qc.outputs import Analysis, scan
    records = summary_records.run_records(scan(Analysis(root=root, source=root, dataset=tmp_path)))
    assert sorted(records) == ["sub-01_task-rest_meg", "sub-02_ses-1_task-rest_meg",
                               "sub-03_ses-1_task-rest_meg", "sub-04_task-rest_meg", "sub-05_ses-1_task-rest_meg"]
    assert records["sub-02_ses-1_task-rest_meg"].meta.session == "1"
    assert list(records["sub-04_task-rest_meg"].found) == ["NoisyEpochsOnSTDBaseMag"]
    analysis = Analysis(root=root, source=root, dataset=tmp_path)
    summary_reading.prepare(analysis, log=lambda line: None)
    from meg_qc.report.dataset_reading import dataset_data
    data = dataset_data(analysis, summary_reading.calculation_inventory(analysis), "meg", "ds")
    assert sorted(r.subject for r in data.recordings) == ["01", "02", "03", "05"]


def test_the_dataset_reports_and_their_scripts_run_with_their_defaults(tmp_path, monkeypatch):
    """The dataset and multi-dataset functions and the scripts that call them with no analysis mode
    (create_dataset_plots.py, create_dataset_qc_plots.py, create_multi_dataset_plots.py) run."""
    import sys
    import meg_qc.create_dataset_plots as qa_script
    import meg_qc.create_dataset_qc_plots as qc_script
    import meg_qc.create_multi_dataset_plots as multi_script
    first, second = _calculated_dataset(tmp_path / "ds1", 0), _calculated_dataset(tmp_path / "ds2", 7)
    reports = first / "derivatives" / "MEEGqc" / "reports"
    across = reports / "multi-dataset"
    assert make_dataset_reports(str(first)) == {"meg": reports / "desc-datasetReport_meg.html"}
    assert make_multi_dataset_reports([str(first), str(second)])["meg"].parent == across
    for path in [*reports.glob("*.html"), *across.iterdir()]:
        path.unlink()
    for script, function, datasets in ((qa_script, "get_dataset_plots", [first]),
                                       (qc_script, "get_dataset_qc_plots", [first]),
                                       (qc_script, "get_dataset_qc_plots", [first, second]),
                                       (multi_script, "get_multi_dataset_plots", [first, second])):
        monkeypatch.setattr(sys, "argv", [script.__name__, "--inputdata", *map(str, datasets)])
        getattr(script, function)()
    assert sorted(p.name for p in reports.glob("*.html")) == ["desc-datasetReport_meg.html"]
    # the two scripts of several datasets build the one multi-dataset report (in one second: the same file)
    names = sorted(p.name for p in across.iterdir())
    assert names and all(_MULTI.fullmatch(n) for n in names)
    assert not (reports / "meg").exists(), "no modality folder beside the subjects' folders"


@pytest.mark.parametrize("module, function, report", [
    ("meg_qc.create_plots", "get_plots", "make_subject_reports"),
    ("meg_qc.create_dataset_plots", "get_dataset_plots", "make_dataset_reports"),
    ("meg_qc.create_dataset_qc_plots", "get_dataset_qc_plots", "make_dataset_reports"),
], ids=["subject", "dataset", "dataset (the QC script)"])
def test_the_report_scripts_name_the_analysis_they_read_and_create_nothing(tmp_path, monkeypatch, capsys,
                                                                           module, function, report):
    """With an output folder that holds no calculation the scripts named ``<output>/<dataset>/derivatives`` as
    where they read, and had made it (and the external folder's description) before the report decided anything;
    the report reads the dataset's own calculation."""
    import importlib
    import sys
    script = importlib.import_module(module)
    dataset = _calculated_dataset(tmp_path / "ds")
    out = tmp_path / "out"
    out.mkdir()
    seen = []
    monkeypatch.setattr(script, report, lambda *a, **k: seen.append(sorted(out.rglob("*"))) or {})
    monkeypatch.setattr(sys, "argv", [module, "--inputdata", str(dataset), "--derivatives_output", str(out)])
    getattr(script, function)()
    assert seen == [[]], "nothing is made in the output folder before the report is called"
    printed = capsys.readouterr().out
    assert str(out) not in printed
    if report != "make_subject_reports":  # the subject report says it itself
        assert f"Reading derivatives from: {dataset / 'derivatives' / 'MEEGqc'}\n" in printed


def test_a_muscle_table_without_its_type_takes_the_recordings_modality(tmp_path, found_file):
    """Tables written before the ch_type column: the type came from the absolute path ("/eeg/" anywhere in it), so
    the MEG recordings of a dataset kept in a folder named eeg were counted as EEG."""
    for name, expected in (("sub-01_task-rest_desc-Muscle_meg.tsv", "mag"),
                           ("sub-01_task-rest_desc-Muscle_eeg.tsv", "eeg")):
        path = tmp_path / "eeg" / "ds" / "derivatives" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("data_times\tscores_muscle\n0.0\t1.5\n1.0\t2.5\n")
        found = found_file(path)
        assert list(summary_records.muscle_scores(summary_records.read_table(found), found.recording)) == [expected]


def test_a_settings_snapshot_in_another_encoding_is_read(tmp_path, found_file):
    """A snapshot is the user's file copied byte for byte: on Windows it can be ANSI; meg_qc.outputs.read reads it as
    its writer encodes it."""
    from meg_qc.outputs import read
    path = tmp_path / "desc-UsedSettingsDate20261126Time100000_settings.ini"
    path.write_bytes("[GENERAL]\r\n# Müller's settings\r\nch_types = mag\r\n".encode("cp1252"))
    assert "Müller's settings" in read(found_file(path, "used_settings"))
