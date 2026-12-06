"""The dataset QA, dataset QC and multi-dataset reports find and write their
files through meg_qc.outputs (MEEGQC_NEXT_ROUND_PLAN M2.2, step 6), and name
their sources relative to the analysis folder, never as an absolute path
(1.14 finding (a), CROSS_PLATFORM_RULES 1.1 and 1.6). No test data: synthetic
analysis folders with the GQI computed on them.

The figures of each tab are replaced by a placeholder (drawing them takes
about a minute per report and they name no file); everything else of each
report, its Settings tab with the list of sources included, is made as a
run makes it. The golden comparison checks the whole reports."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from meg_qc import summaries
from meg_qc.calculation.metrics import summary_report_GQI as gqi
from meg_qc.outputs import analysis_for
from meg_qc.plotting import meg_qc_dataset_plots as dsp
from meg_qc.plotting import meg_qc_dataset_qc_plots as qcp
from meg_qc.plotting import meg_qc_multi_dataset_plots as multi

SETTINGS = Path(__file__).resolve().parents[1] / "meg_qc" / "settings" / "settings.ini"
CHANNELS = ("MEG0111", "MEG0121", "MEG0131", "MEG0141")
#: (subject, session) of each dataset's recordings.
RECORDINGS = (("01", "1"), ("02", None))
_LISTED = re.compile(r"<li><code>([^<]*)</code></li>")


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


@pytest.fixture(autouse=True)
def _no_figures(monkeypatch):
    monkeypatch.setattr(dsp, "_build_tab_content", lambda tab, acc, is_combined: "<p>figures</p>")
    monkeypatch.setattr(qcp, "_tab_content", lambda df, tab: "<p>figures</p>")
    monkeypatch.setattr(multi, "_build_tab_content", lambda bundles, tab: "<p>figures</p>")


def _assert_no_absolute_path(text: str, *folders: Path) -> None:
    for folder in folders:
        for spelling in {str(folder), str(folder.resolve()), folder.as_posix()}:
            assert spelling not in text, spelling


@pytest.mark.parametrize("apart, order", [(False, "today"), (True, "today"), (False, "1.2.0")],
                         ids=["in the dataset", "apart from the calculation", "1.2.0's calculation"])
def test_the_dataset_reports_name_their_sources_relative_to_the_analysis(tmp_path, apart, order):
    dataset = _calculated_dataset(tmp_path / "ds1", order=order)
    out = tmp_path / "out" if apart else None
    report = dsp.make_dataset_plots_meg_qc(str(dataset), derivatives_base=None if out is None else str(out),
                                           analysis_mode="non-profile")["report"]
    qc = qcp.make_dataset_qc_plots_meg_qc(str(dataset), derivatives_base=None if out is None else str(out),
                                          analysis_mode="non-profile")
    root = (out / "ds1" if apart else dataset) / "derivatives" / "MEEGqc"
    # At the top of reports/, the modality only in the name (plan 14g).
    assert report == root / "reports" / "desc-datasetQaReport_meg.html"
    assert qc == root / "reports" / "desc-datasetQcReportAttempt1_meg.html"
    qa_text, qc_text = report.read_text(encoding="utf-8"), qc.read_text(encoding="utf-8")
    # The QA report lists the summaries it was drawn from (made first: the
    # calculation was written by hand), never a metric table.
    listed = set(_LISTED.findall(qa_text))
    # The summaries are written beside the results, in the folders their
    # form has (1.2.0's too).
    recordings = tuple(f"{_recording_folder(Path('calculation'), sub, ses, order).as_posix()}/sub-{sub}"
                       + (f"_ses-{ses}" if ses else "") + "_task-rest" for sub, ses in RECORDINGS)
    assert listed == {f"{stem}_desc-{desc}_meg.{ext}" for stem in recordings
                      for desc, ext in (("ChannelSummary", "tsv"), ("EpochSummary", "tsv"), ("Summary", "json"))} | {
        "calculation/desc-DatasetRecordings_meg.tsv", "calculation/desc-DatasetChannels_meg.tsv",
        "calculation/desc-DatasetSummaryIndex_meg.json", "calculation/task-rest_desc-DatasetSTDs_meg.tsv"}
    listed = set(_LISTED.findall(qc_text))
    assert listed == {"ds1: tsv=summary_reports/group_metrics/meg/desc-GlobalQualityIndexAttempt1_meg.tsv",
                      "ds1: config=summary_reports/config/desc-GlobalQualityIndexAttempt1_settings.ini"}
    _assert_no_absolute_path(qa_text + qc_text, tmp_path)
    # The QC report read where the reports go; nothing was written beside the
    # calculation when the reports go elsewhere but the summaries it lacked,
    # into it, where meegqc-summarize writes them.
    if apart:
        assert not (dataset / "derivatives" / "MEEGqc" / "reports").exists()
        assert not list((out / "ds1" / "derivatives" / "MEEGqc").rglob("*desc-Dataset*"))
    calculation = dataset / "derivatives" / "MEEGqc" / "calculation"
    assert (calculation / "desc-DatasetSummaryIndex_meg.json").is_file()


def test_the_multi_dataset_reports_name_their_datasets_relative(tmp_path):
    first, second = _calculated_dataset(tmp_path / "ds1", 0), _calculated_dataset(tmp_path / "ds2", 7)
    reports = multi.make_multi_dataset_plots_meg_qc([str(first), str(second)], analysis_mode="non-profile")
    qa_text = reports["meg_report"].read_text(encoding="utf-8")
    # Belonging to no dataset: reports/multi-dataset/ of the first dataset's analysis.
    assert reports["meg_report"].parent == first / "derivatives" / "MEEGqc" / "reports" / "multi-dataset"
    assert set(_LISTED.findall(qa_text)) == {"ds1: dataset=ds1, derivatives=ds1/derivatives",
                                             "ds2: dataset=ds2, derivatives=ds2/derivatives"}
    qc = qcp.make_dataset_qc_plots_multi_meg_qc([str(first), str(second)], analysis_mode="non-profile")
    assert re.fullmatch(r"desc-multiDatasetQcReportDate\d{8}Time\d{6}_meg\.html", qc.name)
    assert qc.parent == reports["meg_report"].parent
    qc_text = qc.read_text(encoding="utf-8")
    assert {f"{d}: tsv=summary_reports/group_metrics/meg/desc-GlobalQualityIndexAttempt1_meg.tsv"
            for d in ("ds1", "ds2")} <= set(_LISTED.findall(qc_text))
    _assert_no_absolute_path(qa_text + qc_text, tmp_path)


def test_the_multi_dataset_reports_go_straight_where_the_path_given_says(tmp_path):
    """An explicit --output_report put each modality's multi-dataset report
    in a folder of the modality's beside it (``<folder>/meg/...``), and a
    folder given as the path into its parent's; now a dataset's rule: beside
    the path, the modality in the name, or in the folder given (plan 14g)."""
    first, second = _calculated_dataset(tmp_path / "ds1", 0), _calculated_dataset(tmp_path / "ds2", 7)
    given = tmp_path / "custom" / "comparison.html"
    qa = multi.make_multi_dataset_plots_meg_qc([str(first), str(second)], output_report_path=str(given))
    assert qa["meg_report"] == given.with_name("comparison_meg.html") and qa["meg_report"].is_file()
    folder = tmp_path / "into"
    folder.mkdir()
    qa = multi.make_multi_dataset_plots_meg_qc([str(first), str(second)], output_report_path=str(folder))
    assert qa["meg_report"].parent == folder
    assert re.fullmatch(r"desc-multiDatasetQaReportDate\d{8}Time\d{6}_meg\.html", qa["meg_report"].name)
    qc = qcp.make_dataset_qc_plots_multi_meg_qc([str(first), str(second)], output_html=str(given.with_name("qc.html")))
    assert qc == given.with_name("qc.html") and given.with_name("qc_meg.html").is_file()
    assert sorted(p.name for p in (tmp_path / "custom").iterdir()) == ["comparison_meg.html", "qc.html", "qc_meg.html"]
    assert not list(first.rglob("*multiDataset*")), "nothing in the first dataset's analysis"


@pytest.mark.parametrize("form", ["existing folder", "separator at the end", "no suffix"])
def test_every_dataset_level_report_goes_into_a_folder_given(tmp_path, form):
    """M3.0b item 7: one rule for every report. The dataset QC and the
    multi-dataset QC reports wrote their report of both modalities at the
    path given, so a folder failed (IsADirectoryError) or became a file named
    like it; the QA reports took a folder. Into a folder each report goes
    under its name in the analysis folder, and the report of both
    modalities, which has no such name, is not written (as without a path)."""
    first, second = _calculated_dataset(tmp_path / "ds1", 0), _calculated_dataset(tmp_path / "ds2", 7)
    folder = tmp_path / "into"
    if form == "existing folder":
        folder.mkdir()
    given = str(folder) + ("/" if form == "separator at the end" else "")
    qa = dsp.make_dataset_plots_meg_qc(str(first), output_report_path=given, analysis_mode="non-profile")
    qc = qcp.make_dataset_qc_plots_meg_qc(str(first), output_html=given, analysis_mode="non-profile")
    multi_qa = multi.make_multi_dataset_plots_meg_qc([str(first), str(second)], output_report_path=given)
    multi_qc = qcp.make_dataset_qc_plots_multi_meg_qc([str(first), str(second)], output_html=given)
    assert folder.is_dir()
    assert qa["report"] == folder / "desc-datasetQaReport_meg.html"
    assert qc == folder / "desc-datasetQcReportAttempt1_meg.html"
    assert multi_qa["meg_report"].parent == folder and multi_qc.parent == folder
    assert re.fullmatch(r"desc-multiDatasetQcReportDate\d{8}Time\d{6}_meg\.html", multi_qc.name), multi_qc.name
    assert all(p.is_file() for p in folder.iterdir()) and len(list(folder.iterdir())) == 4
    for dataset in (first, second):
        assert not list((dataset / "derivatives" / "MEEGqc").rglob("*Report*.html")), "nothing in the analyses"


def test_every_dataset_level_report_goes_beside_a_file_given(tmp_path):
    """A file path: each modality's report beside it with the modality in
    its name; the QC reports also write the report of both modalities at it."""
    first, second = _calculated_dataset(tmp_path / "ds1", 0), _calculated_dataset(tmp_path / "ds2", 7)
    given = tmp_path / "out" / "report.html"
    qa = dsp.make_dataset_plots_meg_qc(str(first), output_report_path=str(given), analysis_mode="non-profile")
    assert qa["report"] == given.with_name("report_meg.html")
    qc = qcp.make_dataset_qc_plots_meg_qc(str(first), output_html=str(given.with_name("qc.html")),
                                          analysis_mode="non-profile")
    assert qc == given.with_name("qc.html") and given.with_name("qc_meg.html").is_file()
    multi_qc = qcp.make_dataset_qc_plots_multi_meg_qc([str(first), str(second)],
                                                      output_html=str(given.with_name("multi.html")))
    assert multi_qc == given.with_name("multi.html") and given.with_name("multi_meg.html").is_file()
    assert sorted(p.name for p in given.parent.iterdir()) == [
        "multi.html", "multi_meg.html", "qc.html", "qc_meg.html", "report_meg.html"]


_GENERATED = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")
_MEG_TABS = ["Combined (mag+grad)", "MAG", "GRAD"]


def _pages_built(monkeypatch) -> list:
    """Each QC page built, by the tabs it was asked for (None: the page of
    both modalities); every tab one figure, so a page's figure ids count."""
    import plotly.graph_objects as go

    from meg_qc.plotting.lazy_figures import figure_to_div
    built = []
    page = qcp._build_report_html

    def counted(**kw):
        built.append(kw.get("allowed_tabs"))
        return page(**kw)

    monkeypatch.setattr(qcp, "_build_report_html", counted)
    monkeypatch.setattr(qcp, "_tab_content", lambda df, tab: figure_to_div(go.Figure(go.Bar(x=[tab], y=[len(df)]))))
    return built


def test_the_qc_report_builds_the_page_of_both_modalities_only_where_it_is_written(tmp_path, monkeypatch):
    """3.1b item 1: the page of both modalities, written only at a file path
    given, is built only then (it was built every time, more than half of a
    QC report's time); each modality's page is the same either way, its
    figures numbered from one."""
    dataset = _calculated_dataset(tmp_path / "ds1")
    built = _pages_built(monkeypatch)
    alone = qcp.make_dataset_qc_plots_meg_qc(str(dataset), analysis_mode="non-profile")
    assert built == [_MEG_TABS]
    built.clear()
    given = tmp_path / "out" / "qc.html"
    assert qcp.make_dataset_qc_plots_meg_qc(str(dataset), output_html=str(given), analysis_mode="non-profile") == given
    assert built == [None, _MEG_TABS]
    meg = given.with_name("qc_meg.html").read_text(encoding="utf-8")
    assert "lazy-qc-plot-1" in meg and "lazy-qc-plot-1" in given.read_text(encoding="utf-8")
    assert _GENERATED.sub("<t>", alone.read_text(encoding="utf-8")) == _GENERATED.sub("<t>", meg)


def test_the_multi_dataset_qc_report_builds_the_page_of_both_modalities_only_where_it_is_written(
        tmp_path, monkeypatch):
    first, second = _calculated_dataset(tmp_path / "ds1", 0), _calculated_dataset(tmp_path / "ds2", 7)
    built = _pages_built(monkeypatch)
    alone = qcp.make_dataset_qc_plots_multi_meg_qc([str(first), str(second)], analysis_mode="non-profile")
    assert built == [_MEG_TABS]
    built.clear()
    folder = tmp_path / "into"
    into = qcp.make_dataset_qc_plots_multi_meg_qc([str(first), str(second)], output_html=str(folder))
    assert built == [_MEG_TABS] and into.parent == folder
    built.clear()
    given = tmp_path / "out" / "multi.html"
    assert qcp.make_dataset_qc_plots_multi_meg_qc([str(first), str(second)], output_html=str(given)) == given
    assert built == [None, _MEG_TABS]
    meg = given.with_name("multi_meg.html").read_text(encoding="utf-8")
    assert _GENERATED.sub("<t>", alone.read_text(encoding="utf-8")) == _GENERATED.sub("<t>", meg)


def test_the_rule_a_report_path_follows(tmp_path):
    from meg_qc.outputs import names_a_file, report_path
    (tmp_path / "dir.html").mkdir()
    assert names_a_file(tmp_path / "a.html") and not names_a_file(tmp_path / "a")
    assert not names_a_file(str(tmp_path / "a.html") + "/") and not names_a_file(tmp_path / "dir.html")
    assert report_path(tmp_path / "a.html", "eeg", "x_eeg.html") == tmp_path / "a_eeg.html"
    assert report_path(tmp_path / "a", "eeg", "x_eeg.html") == tmp_path / "a" / "x_eeg.html"
    assert report_path(tmp_path / "dir.html", "meg", "x_meg.html") == tmp_path / "dir.html" / "x_meg.html"


def test_an_output_folder_is_named_from_its_parent(tmp_path):
    """External and literal output folders: the derivatives folder is named
    from the parent of the output folder given, the dataset by its name."""
    dataset, out = tmp_path / "data" / "ds1", tmp_path / "outputs" / "run"
    assert multi._shown_folder(dataset, dataset) == "ds1"
    assert multi._shown_folder(dataset / "derivatives", dataset, out) == "ds1/derivatives"
    assert multi._shown_folder(out / "ds1" / "derivatives", dataset, out) == "run/ds1/derivatives"
    assert multi._shown_folder(out, dataset, out) == "run"
    assert multi._shown_folder(tmp_path / "elsewhere", dataset, out) == "elsewhere"


def test_the_qc_report_reads_one_folders_attempts(tmp_path):
    """With the GQI computed in the dataset and again into the output folder
    the reports go to, the QC report reads the output folder's attempts only,
    never the two folders' tables of one attempt together."""
    dataset = _calculated_dataset(tmp_path / "ds1")
    out = tmp_path / "out"
    gqi.generate_gqi_summary(analysis_for(dataset, out, create=True), str(SETTINGS))
    bundle = qcp._load_one_dataset_bundle(str(dataset), derivatives_base=str(out), input_tsv=None,
                                          attempt=None, analysis_mode="non-profile")
    assert bundle.tsv_path == out / "ds1" / "derivatives" / "MEEGqc" / bundle.tsv_shown
    assert len(bundle.df) == len(RECORDINGS)


def test_the_dataset_report_reads_the_forms_released_versions_wrote(tmp_path):
    """0.7.x (calculation/sub-X/), 0.9.0 to 1.0.7 (underscore names, read
    under today's desc), 1.0.8 to 1.1.0 (no ses-Y folder) and 1.1.1 to 1.2.0
    (the modality first) beside today's."""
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
    records = summaries.run_records(scan(Analysis(root=root, source=root, dataset=tmp_path)))
    assert sorted(records) == ["sub-01_task-rest_meg", "sub-02_ses-1_task-rest_meg",
                               "sub-03_ses-1_task-rest_meg", "sub-04_task-rest_meg", "sub-05_ses-1_task-rest_meg"]
    assert records["sub-02_ses-1_task-rest_meg"].meta.session == "1"
    assert list(records["sub-04_task-rest_meg"].found) == ["NoisyEpochsOnSTDBaseMag"]
    analysis = Analysis(root=root, source=root, dataset=tmp_path)
    summaries.prepare(analysis, log=lambda line: None)
    acc = dsp.accumulators_of(analysis)[0]["mag"]
    assert acc.run_count == 4 and sorted(acc.subjects) == ["01", "02", "03", "05"]


@pytest.mark.parametrize("name, modality", [
    ("group_metrics/meg/Global_Quality_Index_attempt_1_meg.tsv", "meg"),   # 0.9.0 to 1.0.7
    ("group_metrics/Global_Quality_Index_attempt_1.tsv", "meg"),           # 0.6.4 to 0.7.9
])
def test_the_qc_report_reads_the_gqi_tables_released_versions_wrote(tmp_path, name, modality):
    dataset = tmp_path / "ds1"
    (dataset / "sub-01").mkdir(parents=True)
    table = dataset / "derivatives" / "MEEGqc" / "summary_reports" / name
    table.parent.mkdir(parents=True)
    table.write_text("subject\ttask\tGQI\nsub-01\trest\t81.5\n")
    bundle = qcp._load_one_dataset_bundle(str(dataset), derivatives_base=None, input_tsv=None, attempt=None,
                                          analysis_mode="non-profile")
    assert bundle.tsv_shown == f"summary_reports/{name}" and bundle.attempt == 1
    assert list(bundle.df["modality"]) == [modality] and list(bundle.df["GQI"]) == [81.5]


# --------------------------------------------------------------------------- #
# The user's GQI table, and the reports with their defaults
# --------------------------------------------------------------------------- #
def _user_table(dataset: Path, folder: Path, name: str, gqi: float) -> Path:
    """A copy of the dataset's attempt-1 GQI table, every GQI set to ``gqi``."""
    own = dataset / "derivatives" / "MEEGqc" / "summary_reports" / "group_metrics" / "meg"
    table = pd.read_csv(own / "desc-GlobalQualityIndexAttempt1_meg.tsv", sep="\t")
    table["GQI"] = gqi
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / name, sep="\t", index=False)
    return folder / name


@pytest.mark.parametrize("name", ["desc-GlobalQualityIndexAttempt1_meg.tsv", "my_gqi.tsv"],
                         ids=["the attempt the analysis holds", "no attempt in its name"])
def test_the_table_the_user_names_is_the_one_drawn(tmp_path, name):
    """--input_tsv was used only when the analysis held no GQI table of the
    attempt its name says (or, without one, of the latest): the report was
    drawn from the analysis's tables while its tsv= line named the user's."""
    dataset = _calculated_dataset(tmp_path / "ds1")
    user = _user_table(dataset, tmp_path / "elsewhere", name, 12.5)
    bundle = qcp._load_one_dataset_bundle(str(dataset), derivatives_base=None, input_tsv=str(user),
                                          attempt=None)
    assert bundle.tsv_path == user and bundle.tsv_shown == name
    assert list(bundle.df["GQI"]) == [12.5] * len(RECORDINGS)
    assert set(bundle.df["modality"]) == {"meg"}
    report = qcp.make_dataset_qc_plots_meg_qc(str(dataset), input_tsv=str(user))
    assert f"ds1: tsv={name}" in set(_LISTED.findall(report.read_text(encoding="utf-8")))


def test_the_dataset_reports_and_their_scripts_run_with_their_defaults(tmp_path, monkeypatch):
    """The dataset QA, dataset QC and multi-dataset functions defaulted to
    analysis_mode="legacy", which is no mode, so the scripts that pass none
    (create_dataset_plots.py, create_dataset_qc_plots.py,
    create_multi_dataset_plots.py) stopped with "Invalid analysis_mode
    'legacy'"."""
    import sys
    import meg_qc.create_dataset_plots as qa_script
    import meg_qc.create_dataset_qc_plots as qc_script
    import meg_qc.create_multi_dataset_plots as multi_script
    first, second = _calculated_dataset(tmp_path / "ds1", 0), _calculated_dataset(tmp_path / "ds2", 7)
    reports = first / "derivatives" / "MEEGqc" / "reports"
    across = reports / "multi-dataset"
    assert dsp.make_dataset_plots_meg_qc(str(first))["report"] == reports / "desc-datasetQaReport_meg.html"
    assert qcp.make_dataset_qc_plots_meg_qc(str(first)) == reports / "desc-datasetQcReportAttempt1_meg.html"
    assert qcp.make_dataset_qc_plots_multi_meg_qc([str(first), str(second)]).parent == across
    assert multi.make_multi_dataset_plots_meg_qc([str(first), str(second)])["meg_report"].parent == across
    for path in [*reports.glob("*.html"), *across.iterdir()]:
        path.unlink()
    for script, function, datasets in ((qa_script, "get_dataset_plots", [first]),
                                       (qc_script, "get_dataset_qc_plots", [first]),
                                       (qc_script, "get_dataset_qc_plots", [first, second]),
                                       (multi_script, "get_multi_dataset_plots", [first, second])):
        monkeypatch.setattr(sys, "argv", [script.__name__, "--inputdata", *map(str, datasets)])
        getattr(script, function)()
    assert sorted(p.name for p in reports.glob("*.html")) == ["desc-datasetQaReport_meg.html",
                                                              "desc-datasetQcReportAttempt1_meg.html"]
    names = sorted(p.name for p in across.iterdir())
    assert len(names) == 2 and names[0].startswith("desc-multiDatasetQaReport") \
        and names[1].startswith("desc-multiDatasetQcReport")
    # No modality folder beside the subjects' folders.
    assert not (reports / "meg").exists()


@pytest.mark.parametrize("module, function, report", [
    ("meg_qc.create_plots", "get_plots", "make_subject_reports"),
    ("meg_qc.create_dataset_plots", "get_dataset_plots", "make_dataset_plots_meg_qc"),
    ("meg_qc.create_dataset_qc_plots", "get_dataset_qc_plots", "make_dataset_qc_plots_meg_qc"),
], ids=["subject", "dataset QA", "dataset QC"])
def test_the_report_scripts_name_the_analysis_they_read_and_create_nothing(tmp_path, monkeypatch, capsys,
                                                                           module, function, report):
    """With an output folder that holds no calculation the scripts named
    ``<output>/<dataset>/derivatives`` as where they read, and had made it
    (and the external folder's description) before the report decided
    anything; the report reads the dataset's own calculation."""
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
    """Tables written before the ch_type column: the type came from the
    absolute path ("/eeg/" anywhere in it), so the MEG recordings of a
    dataset kept in a folder named eeg were counted as EEG."""
    for name, expected in (("sub-01_task-rest_desc-Muscle_meg.tsv", "mag"),
                           ("sub-01_task-rest_desc-Muscle_eeg.tsv", "eeg")):
        path = tmp_path / "eeg" / "ds" / "derivatives" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("data_times\tscores_muscle\n0.0\t1.5\n1.0\t2.5\n")
        found = found_file(path)
        assert list(summaries.muscle_scores(summaries.read_table(found), found.recording)) == [expected]


def test_a_settings_snapshot_in_another_encoding_is_shown(tmp_path, found_file):
    """A snapshot is the user's file copied byte for byte: on Windows it can
    be ANSI. Read through meg_qc.outputs.read, as its writer encodes it; the
    Settings tab came out empty for it."""
    from meg_qc.plotting.universal_plots import parse_ini_settings_to_sections
    path = tmp_path / "desc-UsedSettingsDate20261126Time100000_settings.ini"
    path.write_bytes("[GENERAL]\r\n# M\u00fcller's settings\r\nch_types = mag\r\n".encode("cp1252"))
    snapshot = parse_ini_settings_to_sections(found_file(path, "used_settings"))
    assert snapshot == {"source": path.name, "sections": [{"name": "GENERAL", "items": [("ch_types", "mag")]}]}


def _gqi_rows(modality: str, totals) -> pd.DataFrame:
    """Two recordings' rows of a GQI table: 62 channels of ``modality``
    (MEG: 102 mag and 204 grad), the ECG and EOG totals given (0: the metric
    had no reference), 1 of 62 noisy (1.6 %) in the second."""
    rows = []
    for subject, (ecg, eog) in zip(("sub-01", "sub-02"), totals):
        row = {"subject": subject, "task": "rest", "session": "", "GQI": 90.0, "modality": modality, "dataset": "ds"}
        for kind in ("mag", "grad", "eeg"):
            for metric in ("STD", "PTP"):
                for flag in ("noisy", "flat"):
                    row[f"{metric}_ts_{flag}_channels_{kind}_num"] = 0.0
                    row[f"{metric}_ts_{flag}_channels_{kind}_percentage"] = 0.0
            row[f"ECG_{kind}_total_channels"] = 0
            row[f"EOG_{kind}_total_channels"] = 0
        types = ("eeg",) if modality == "eeg" else ("mag", "grad")
        for kind in types:
            size = {"eeg": 62, "mag": 102, "grad": 204}[kind]
            row[f"ECG_{kind}_total_channels"] = size if ecg else 0
            row[f"EOG_{kind}_total_channels"] = size if eog else 0
        if subject == "sub-02":
            row["STD_ts_noisy_channels_eeg_num"], row["STD_ts_noisy_channels_eeg_percentage"] = 1.0, 1.6
        rows.append(row)
    return pd.DataFrame(rows)


def test_the_qc_report_counts_the_channels_of_the_recordings_modality():
    """M3.0b item 11: an EEG dataset's QC report said "N channels=0" on every
    card: the first count it took was the ECG metric's total, 0 for a
    recording without an ECG reference. A total of 0 is no count: the next
    one is taken (the EOG total, then the noisy and flat channels' number
    over their percent). The MEG counts are what they were."""
    eeg = qcp._summary_distribution_grid_html(qcp._prepare_table(_gqi_rows("eeg", [(False, True), (False, False)])),
                                              view="eeg", view_label="EEG", summary_group_id="g")
    assert set(re.findall(r"N recordings=2; N channels=(\w+)", eeg)) == {"124"}
    meg = qcp._summary_distribution_grid_html(qcp._prepare_table(_gqi_rows("meg", [(True, True), (True, False)])),
                                              view="combined", view_label="Combined (mag+grad)",
                                              summary_group_id="g")
    assert set(re.findall(r"N recordings=2; N channels=(\w+)", meg)) == {"612"}


# --------------------------------------------------------------------------- #
# M3.1c item 1: the QC report counts each recording's channels from the
# dataset summaries (3.0's defect d)
# --------------------------------------------------------------------------- #
def _cards(df: pd.DataFrame, view: str) -> set:
    page = qcp._summary_distribution_grid_html(df, view=view, view_label=view, summary_group_id="g")
    return set(re.findall(r"N recordings=([1-9]\d*); N channels=(\w+/?\w*)", page))


def _recordings_table(modality: str, counts) -> pd.DataFrame:
    """A modality's DatasetRecordings: one row per recording and channel
    type of ``counts`` ({type: channels}), the recordings of :func:`_gqi_rows`."""
    rows = []
    for subject in ("01", "02"):
        rows += [{"run_key": f"sub-{subject}_task-rest", "subject": subject, "session": "n/a", "task": "rest",
                  "run": "n/a", "channel_type": ch_type, "n_channels": float(n)} for ch_type, n in counts.items()]
    return pd.DataFrame(rows)


@pytest.mark.filterwarnings("ignore:Mean of empty slice")  # no noisy or flat number: no STD or PtP value
def test_a_recording_with_no_reference_and_no_noisy_or_flat_channel_is_counted(tmp_path):
    """Its count was an estimate from its QC row that needs a reference
    (the ECG or EOG metric's channels) or a noisy or flat channel: these two
    have neither (their GQI rows: totals 0, no noisy or flat number), so the
    cards said "N channels=n/a". The dataset summaries count them: 4 each."""
    dataset = _calculated_dataset(tmp_path / "ds1")
    bundle = qcp._load_one_dataset_bundle(str(dataset), derivatives_base=None, input_tsv=None, attempt=None,
                                          analysis_mode="non-profile")
    assert set(bundle.df["ECG_mag_total_channels"]) == {0} and bundle.df["STD_ts_noisy_channels_mag_num"].isna().all()
    assert list(bundle.df["__n_channels_mag"]) == [4.0, 4.0]
    assert _cards(bundle.df, "mag") == {("2", "8")}
    assert _cards(bundle.df, "combined") == {("2", "8")}  # a recording without grad: 0 grad channels


def test_the_meg_views_count_mag_and_grad_once_each_and_eeg_counts_eeg():
    """From the summaries: a MEG recording of 102 mag and 204 grad channels
    is 306 in the combined view (each type once), 102 in MAG and 204 in GRAD;
    an EEG recording its EEG channels; whatever the QC row would estimate."""
    meg = qcp._with_channel_counts(qcp._prepare_table(_gqi_rows("meg", [(False, False), (False, False)])),
                                   {"meg": _recordings_table("meg", {"mag": 102, "grad": 204})})
    assert _cards(meg, "combined") == {("2", "612")}
    assert _cards(meg, "mag") == {("2", "204")} and _cards(meg, "grad") == {("2", "408")}
    # The summaries' count, not the estimate: ECG totals of other sizes are not read.
    wrong = _gqi_rows("meg", [(True, True), (True, True)]).assign(ECG_mag_total_channels=7, EOG_mag_total_channels=7)
    meg = qcp._with_channel_counts(qcp._prepare_table(wrong),
                                   {"meg": _recordings_table("meg", {"mag": 102, "grad": 204})})
    assert _cards(meg, "combined") == {("2", "612")}
    eeg = qcp._with_channel_counts(qcp._prepare_table(_gqi_rows("eeg", [(False, False), (False, False)])),
                                   {"eeg": _recordings_table("eeg", {"eeg": 64})})
    assert _cards(eeg, "eeg") == {("2", "128")}
    # A MEG table's rows are never matched to an EEG recording, nor the reverse.
    eeg = qcp._with_channel_counts(qcp._prepare_table(_gqi_rows("eeg", [(False, False), (False, False)])),
                                   {"meg": _recordings_table("meg", {"mag": 102, "grad": 204})})
    assert eeg["__n_channels_eeg"].isna().all() and eeg["__n_channels_mag"].isna().all()


def test_without_the_recording_in_the_summaries_the_card_gives_what_it_gave_before():
    """Outputs whose summaries do not hold a recording (a GQI table naming
    recordings the analysis lacks): its QC row's estimate, as before (the
    released versions' outputs gave (2, 124) and (2, 612) this way, test
    above); a card with a recording neither gives says n/a, never a sum of
    the others."""
    eeg = qcp._with_channel_counts(qcp._prepare_table(_gqi_rows("eeg", [(False, True), (False, False)])), {})
    assert eeg["__n_channels_eeg"].isna().all()
    assert _cards(eeg, "eeg") == {("2", "124")}
    one_known = _gqi_rows("eeg", [(False, True), (False, False)])
    one_known.loc[1, "STD_ts_noisy_channels_eeg_num"] = 0.0  # sub-02: nothing to estimate from
    assert _cards(qcp._prepare_table(one_known), "eeg") == {("2", "n/a")}
    # Recordings the summaries hold twice under one key (an acq label the QC
    # table does not hold) with other counts: not known, estimated.
    clash = _recordings_table("eeg", {"eeg": 64})
    clash = pd.concat([clash, clash.assign(run_key=clash["run_key"] + "_acq-b", n_channels=32.0)])
    eeg = qcp._with_channel_counts(qcp._prepare_table(_gqi_rows("eeg", [(False, True), (False, False)])),
                                   {"eeg": clash})
    assert _cards(eeg, "eeg") == {("2", "124")}


def test_the_qc_report_says_its_sources_once_with_or_without_a_report_path(tmp_path, capsys):
    """M3.1c item 7: two branches printed the same lines; one print, the
    same terminal output, with and without a report path and a settings
    snapshot of the attempt."""
    dataset = _calculated_dataset(tmp_path / "ds1")
    bundle = qcp._load_one_dataset_bundle(str(dataset), derivatives_base=None, input_tsv=None, attempt=None,
                                          analysis_mode="non-profile")
    for config in ("found", "none"):
        if config == "none":
            bundle.cfg_path.unlink()
        for given in (None, str(tmp_path / "qc.html")):
            capsys.readouterr()
            report = qcp.make_dataset_qc_plots_meg_qc(str(dataset), output_html=given, analysis_mode="non-profile")
            lines = capsys.readouterr().out.splitlines()
            start = next(i for i, line in enumerate(lines) if "Source TSV used" in line)
            used = (f"___MEGqc___: Config snapshot used: {bundle.cfg_path}" if config == "found" else
                    "___MEGqc___: Config snapshot used: none found for selected attempt")
            assert lines[start:start + 3] == [f"___MEGqc___: Source TSV used: {bundle.tsv_path}", used,
                                              f"___MEGqc___: Derivatives root: {bundle.derivatives_root}"]
            created = [line for line in lines if "QC dataset report created" in line]
            assert created == ([f"___MEGqc___: QC dataset report created: {report}"] if given else [])
            assert not given or lines[start - 1] == created[0]
            assert sum("Source TSV used" in line for line in lines) == 1


def test_the_dataset_level_reports_build_their_pages_with_the_report_options(tmp_path):
    """M3.1e: each dataset-level report hands the report option values_once to
    every page it writes (the per-modality pages, the page of both
    modalities where a file is named, the multi-dataset pages): its script
    then puts the arrays stored once back. Without options, the page as
    before."""
    from meg_qc.plotting.report_options import ReportOptions
    from meg_qc.plotting.report_page import SCRIPT_START_JS, SCRIPT_START_VALUES_ONCE_JS
    first, second = _calculated_dataset(tmp_path / "ds1", 0), _calculated_dataset(tmp_path / "ds2", 7)
    for options in (ReportOptions(), ReportOptions(values_once=True), ReportOptions(trace_float32=True)):
        both = tmp_path / f"both_{options.values_once}_{options.trace_float32}.html"
        pages = [dsp.make_dataset_plots_meg_qc(str(first), report_options=options)["report"],
                 qcp.make_dataset_qc_plots_meg_qc(str(first), report_options=options),
                 qcp.make_dataset_qc_plots_meg_qc(str(first), output_html=str(both), report_options=options),
                 qcp.make_dataset_qc_plots_multi_meg_qc([str(first), str(second)], report_options=options),
                 multi.make_multi_dataset_plots_meg_qc([str(first), str(second)],
                                                       report_options=options)["meg_report"]]
        assert pages[2] == both and both.with_name(f"{both.stem}_meg.html").is_file()
        for path in pages + [both.with_name(f"{both.stem}_meg.html")]:
            page = Path(path).read_text(encoding="utf-8")
            start = SCRIPT_START_VALUES_ONCE_JS if options.values_once else SCRIPT_START_JS
            assert page.count(start) == 1 and ("withSharedArrays" in page) == options.values_once, (path, options)
