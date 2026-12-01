"""The subject reports find and read their inputs through meg_qc.outputs
(roadmap 2.2 step 5): one scan of the analysis folder, the files of each
metric by kind, each subject's job only its own files (finding F12), every
form a released version wrote into a MEEGqc folder, and the sources named
relative to the analysis folder, never as an absolute path (1.14 finding (a),
CROSS_PLATFORM_RULES 1.1 and 1.6). No test data: a synthetic analysis folder.
"""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

from meg_qc.outputs import Analysis, analysis_for, scan
from meg_qc.plotting import meg_qc_plots as plots
from meg_qc.plotting.report_options import ReportOptions

REPO = Path(__file__).resolve().parents[1]

#: The files of one recording: today's names of every kind the report reads,
#: and three it does not draw (Sensors, an epoch table, an amplitude table).
DESCS = (
    ("RawInfo", ".fif"), ("stimulus", ".tsv"), ("EventSummary", ".json"), ("ReportStrings", ".json"),
    ("SimpleMetrics", ".json"), ("Sensors", ".tsv"), ("STDs", ".tsv"), ("NoisyEpochsOnSTDBaseMag", ".tsv"),
    ("PtPsManual", ".tsv"), ("PSDs", ".tsv"), ("PSDnoiseMag", ".tsv"), ("PSDwavesMag", ".tsv"),
    ("AbsAmplMag", ".tsv"), ("ECGchannel", ".tsv"), ("ECGs", ".tsv"), ("ECGchannelmegnet", ".tsv"),
    ("ECGsmegnet", ".tsv"), ("ECGcomponentsmegnet", ".tsv"), ("EOGchannel", ".tsv"), ("EOGs", ".tsv"),
    ("Muscle", ".tsv"), ("HeadMotion", ".tsv"),
)
#: (subject, session, modality) of the recordings.
RECORDINGS = (("01", "1", "meg"), ("01", "2", "meg"), ("02", None, "meg"), ("03", None, "eeg"))
STAMPS = ("Date20261101Time090000", "Date20261124Time180000")

#: What the report draws for each metric, by desc, in the order of the names.
DRAWN = {
    "STDs": ["STDs"], "PtPsManual": ["PtPsManual"], "PSDs": ["PSDnoiseMag", "PSDs", "PSDwavesMag"],
    "ECGs": ["ECGchannel", "ECGchannelmegnet", "ECGcomponentsmegnet", "ECGs", "ECGsmegnet"],
    "EOGs": ["EOGchannel", "EOGs"], "Muscle": ["Muscle"], "Head": ["HeadMotion"],
    "stimulus": ["stimulus"], "EventSummary": ["EventSummary"], "RawInfo": ["RawInfo"],
    "ReportStrings": ["ReportStrings"], "SimpleMetrics": ["SimpleMetrics"],
}


def _stem(sub, ses):
    return f"sub-{sub}" + (f"_ses-{ses}" if ses else "") + "_task-rest"


def _folder(root: Path, sub, ses, mod, form: str) -> Path:
    """A recording's calculation folder in today's form (M2.4: the subject
    first), in the form of 1.1.1 to 1.2.0 (the modality first) or in that of
    1.0.8 to 1.1.0 (the modality first, no ses-Y folder)."""
    if form == "M2.4":
        folder = root / "calculation" / f"sub-{sub}"
        return (folder / f"ses-{ses}" if ses else folder) / mod
    folder = root / "calculation" / mod / f"sub-{sub}"
    return folder / f"ses-{ses}" if ses and form == "1.1.1" else folder


def _content(desc: str, ext: str, stem: str) -> str:
    if desc == "ReportStrings":
        return json.dumps({"STD": "STD of every channel.", "PSD": "PSD note.", "ECG": "ECG note.",
                           "EOG": "EOG note.", "MUSCLE": "Muscle note.", "HEAD": "No head positions.",
                           "STIMULUS": "Stimulus note.", "INITIAL_INFO": "Info."})
    if desc == "SimpleMetrics":
        return json.dumps({"STD": {"note": 1}})
    if desc == "STDs":   # enough for the sensor layout and the STD figures
        return pd.DataFrame({
            "Name": ["MEG0111", "MEG0121", "MEG0131"], "Type": ["mag"] * 3,
            "Lobe": ["Left Frontal"] * 3, "Lobe Color": ["#1f77b4"] * 3, "System": ["TRIUX"] * 3,
            "Sensor_location_0": [0.0, 0.01, 0.02], "Sensor_location_1": [0.0, 0.01, 0.0],
            "Sensor_location_2": [0.05, 0.05, 0.06], "STD all": [1e-12, 2e-12, 3e-12],
            "STD epoch_0": [1e-12, 2e-12, 3e-12]}).to_csv(sep="\t")
    if ext == ".json":
        return "{}"
    return "a\tb\n1\t2\n"


def _analysis_folder(dataset: Path, form: str = "M2.4") -> Analysis:
    (dataset / "sub-01").mkdir(parents=True)
    (dataset / "dataset_description.json").write_text('{"Name": "ds", "BIDSVersion": "1.8.0"}')
    root = dataset / "derivatives" / "MEEGqc"
    for sub, ses, mod in RECORDINGS:
        folder = _folder(root, sub, ses, mod, form)
        folder.mkdir(parents=True, exist_ok=True)
        stem = _stem(sub, ses)
        for desc, ext in DESCS:
            path = folder / f"{stem}_desc-{desc}_{mod}{ext}"
            if desc == "RawInfo":
                import mne
                mne.io.write_info(path, mne.create_info(["MEG0111"], 1000.0, "mag"))
            else:
                path.write_text(_content(desc, ext, stem))
    group = root / "summary_reports" / "group_metrics" / "meg"
    group.mkdir(parents=True)
    (group / "desc-GlobalQualityIndexAttempt1_meg.tsv").write_text("subject\ttask\tGQI\nsub-01\trest\t81.5\n")
    config = root / "config"
    config.mkdir()
    for stamp in STAMPS:
        (config / f"desc-UsedSettings{stamp}_settings.ini").write_text(f"[GENERAL]\nwritten = at {stamp}\n")
    return analysis_for(dataset)


def _inputs(analysis):
    inventory = scan(analysis)
    metrics = plots.report_metrics(inventory)
    return metrics, plots.report_inputs(inventory, metrics)


def _named(derivs):
    """(metric, file name) of each input, in order."""
    return [(d.metric, d.found.path.name) for d in derivs]


# --------------------------------------------------------------------------- #
# What the report reads
# --------------------------------------------------------------------------- #
def test_the_metrics_come_in_the_reports_order(tmp_path):
    metrics, _ = _inputs(_analysis_folder(tmp_path / "ds"))
    assert metrics == ["STDs", "PtPsManual", "PSDs", "ECGs", "EOGs", "Muscle", "RawInfo", "ReportStrings",
                       "SimpleMetrics", "Head", "stimulus", "EventSummary", "RawInfo", "ReportStrings",
                       "SimpleMetrics"]


def test_a_plugins_reference_alone_makes_no_tab(tmp_path):
    """The ECG tab needs the calculation's own reference: a plugin's is drawn
    beside it (as before, when ECGchannelmegnet was no metric of its own)."""
    analysis = _analysis_folder(tmp_path / "ds")
    for path in Path(analysis.root, "calculation").rglob("*_desc-ECG*"):
        if "megnet" not in path.name:
            path.unlink()
    for path in Path(analysis.root, "calculation").rglob("*_desc-Head*"):
        path.unlink()
    metrics, _ = _inputs(analysis)
    assert "ECGs" not in metrics and metrics.count("Head") == 1


def test_each_subject_gets_only_its_own_files_by_metric_and_name(tmp_path):
    metrics, inputs = _inputs(_analysis_folder(tmp_path / "ds"))
    assert sorted(inputs) == ["01", "02", "03"]
    for sub, derivs in inputs.items():
        assert {d.subject for d in derivs} == {sub}
    expected = []
    for metric in dict.fromkeys(metrics):
        names = [f"{_stem(sub, ses)}_desc-{desc}_{mod}" for sub, ses, mod in RECORDINGS if sub == "01"
                 for desc in DRAWN[metric]]
        ext = {d: e for d, e in DESCS}
        expected += [(metric, name + ext[name.split("_desc-")[1].rsplit("_", 1)[0]]) for name in sorted(names)]
    assert _named(inputs["01"]) == expected
    drawn = {d.found.path.name.split("_desc-")[1].rsplit("_", 1)[0] for d in inputs["01"]}
    assert not drawn & {"Sensors", "NoisyEpochsOnSTDBaseMag", "AbsAmplMag"}
    eeg = inputs["03"]
    assert {d.bids_modality for d in eeg} == {"eeg"} and {d.raw_entity_name for d in eeg} == {"sub-03_task-rest"}


@pytest.mark.parametrize("form", ["1.1.1", "1.0.8"])
def test_a_folder_written_by_an_earlier_version_is_read_alike(tmp_path, form):
    """The modality first (1.1.1 to 1.2.0), and without the ses-Y folder
    (1.0.8 to 1.1.0): the same files, metrics and order as today's subject
    first; only the folders differ."""
    _, today = _inputs(_analysis_folder(tmp_path / "today"))
    _, older = _inputs(_analysis_folder(tmp_path / "older", form=form))
    assert {s: _named(d) for s, d in older.items()} == {s: _named(d) for s, d in today.items()}
    assert {d.found.variant for d in older["01"]} == {form}
    assert {d.found.variant for d in today["01"]} == {"M2.4"}


def test_the_settings_shown_are_the_newest_by_their_stamp(tmp_path):
    import os
    analysis = _analysis_folder(tmp_path / "ds")
    newer = Path(analysis.root, "config", f"desc-UsedSettings{STAMPS[1]}_settings.ini")
    os.utime(newer, (1, 1))   # modified long before the older one
    assert plots.latest_settings_snapshot(scan(analysis)).path == newer


def test_a_subjects_task_carries_its_own_files_only(tmp_path, monkeypatch):
    """F12: each subject's task carried every file of the analysis, each with
    ancpbids' link to the whole output folder, so what a worker was sent grew
    with subjects times recordings before anything was drawn."""
    try:
        import cloudpickle  # what joblib 1.6 and later send tasks with
    except ImportError:
        from joblib.externals import cloudpickle  # joblib 1.5 and earlier: its own copy
    dataset = tmp_path / "ds"
    _analysis_folder(dataset)
    tasks = []

    class Collect:
        def __init__(self, n_jobs=None, **kwargs):
            pass

        def __call__(self, items):
            for _func, _args, kwargs in items:
                tasks.append(kwargs)
            return []

    monkeypatch.setattr(plots, "Parallel", Collect)
    plots.make_plots_meg_qc(str(dataset), n_jobs=2, analysis_mode="non-profile")
    assert [task["sub"] for task in tasks] == ["01", "02", "03"]
    for task in tasks:
        assert {d.subject for d in task["derivs_to_plot"]} == {task["sub"]}
        assert "chosen_entities" not in task   # every subject's names, sent to every task
    every = [d for task in tasks for d in task["derivs_to_plot"]]
    assert len(every) == len(set(every)) == sum(len(d) for d in _inputs(analysis_for(dataset))[1].values())
    biggest = max(len(cloudpickle.dumps(task)) for task in tasks)
    assert biggest < len(cloudpickle.dumps(every)), "a task carries more than its subject's files"


@pytest.mark.skipif(not hasattr(Path, "symlink_to"), reason="no symbolic links")
def test_an_analysis_reached_through_a_link_lists_each_file_once(tmp_path):
    """macOS' /tmp is a link to /private/tmp: the report found each plugin file
    twice there and stopped with 'Different number of tsvs and entities'."""
    import os
    if os.name == "nt":
        pytest.skip("symbolic links need extra rights on Windows")
    _analysis_folder(tmp_path / "real")
    (tmp_path / "link").symlink_to(tmp_path / "real", target_is_directory=True)
    _, inputs = _inputs(analysis_for(tmp_path / "link"))
    names = [d.found.path.name for d in inputs["01"]]
    assert len(names) == len(set(names)) and "sub-01_ses-1_task-rest_desc-ECGsmegnet_meg.tsv" in names
    assert all(str(d.found.path).startswith(str(tmp_path / "link")) for d in inputs["01"])


# --------------------------------------------------------------------------- #
# The report names its sources relative to the analysis folder
# --------------------------------------------------------------------------- #
_LISTED = re.compile(r"<li><code>([^<]*)</code></li>")


@pytest.mark.parametrize("form", ["M2.4", "1.1.1", "1.0.8"])
def test_a_report_names_its_sources_relative_and_posix(tmp_path, form):
    dataset = tmp_path / "ds"
    analysis = _analysis_folder(dataset, form)
    plots.make_plots_meg_qc(str(dataset), n_jobs=1, analysis_mode="non-profile")
    report = Path(analysis.root, "reports", "sub-01", "meg", "sub-01_desc-subjectQaReport_meg.html")
    text = report.read_text(encoding="utf-8")
    for where in ("Machine-readable inputs", "Derivative sources", "Source file paths", "Raw info source",
                  "<summary>Sources</summary>"):
        assert where in text, where   # every list of sources the report has
    listed = set(_LISTED.findall(text))
    stds = _folder(Path(), "01", "1", "meg", form).as_posix() + "/sub-01_ses-1_task-rest_desc-STDs_meg.tsv"
    for name in (stds, "summary_reports/group_metrics/meg/desc-GlobalQualityIndexAttempt1_meg.tsv",
                 stds.replace("STDs_meg.tsv", "RawInfo_meg.fif"),
                 stds.replace("STDs_meg.tsv", "ReportStrings_meg.json")):
        assert name in listed, name
    for name in listed:
        assert not name.startswith("/") and "\\" not in name and ":" not in name, name
    for spelling in {str(tmp_path), str(tmp_path.resolve()), str(dataset)}:
        assert spelling not in text
    assert f"at {STAMPS[1]}" in text and f"at {STAMPS[0]}" not in text   # the newest snapshot
    for log in Path(analysis.root, "reports").rglob("*_desc-MetricLog_meg.*"):
        assert str(tmp_path.resolve()) not in log.read_text(encoding="utf-8")
        assert str(tmp_path) not in log.read_text(encoding="utf-8")
    eeg = Path(analysis.root, "reports", "sub-03", "eeg")
    assert sorted(p.name for p in eeg.iterdir()) == [
        "sub-03_desc-MetricLog_meg.json", "sub-03_desc-MetricLog_meg.txt", "sub-03_desc-subjectQaReport_eeg.html"]


# --------------------------------------------------------------------------- #
# ancpbids reads the raw dataset only
# --------------------------------------------------------------------------- #
def _imports_ancpbids(path: Path) -> bool:
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import) and any(a.name.split(".")[0] == "ancpbids" for a in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "ancpbids":
            return True
    return False


def test_only_the_raw_dataset_module_imports_ancpbids():
    """MEEGqc's outputs are named, found and written through meg_qc.outputs
    (decision D1); ancpbids reads the raw dataset, in one module."""
    users = sorted(p.relative_to(REPO).as_posix()
                   for folder in ("meg_qc", "plugins") for p in (REPO / folder).rglob("*.py")
                   if _imports_ancpbids(p))
    assert users == ["meg_qc/raw_dataset.py"]


# --------------------------------------------------------------------------- #
# The GQI rows a report shows, and the report with its defaults
# --------------------------------------------------------------------------- #
def _collect_tasks(monkeypatch):
    """Replace the report's Parallel: record what each subject's task gets."""
    tasks = []

    class Collect:
        def __init__(self, n_jobs=None, **kwargs):
            pass

        def __call__(self, items):
            for _func, _args, kwargs in items:
                tasks.append(kwargs)
            return []

    monkeypatch.setattr(plots, "Parallel", Collect)
    return tasks


def test_reports_apart_from_the_calculation_show_one_folders_gqi(tmp_path, monkeypatch):
    """With the reports in an output folder and the calculation in the
    dataset, the subject report listed the GQI rows of both folders (two
    attempts 1); it shows the output folder's own, else the dataset's, as
    the QC report does."""
    dataset, out = tmp_path / "ds", tmp_path / "out"
    _analysis_folder(dataset)
    tasks = _collect_tasks(monkeypatch)
    plots.make_plots_meg_qc(str(dataset), derivatives_base=str(out), analysis_mode="non-profile")
    beside_calculation = dataset / "derivatives" / "MEEGqc" / "summary_reports"
    assert tasks and all([f.path.parent.parent.parent for f in task["gqi_tables"]] == [beside_calculation]
                         for task in tasks)
    own = out / "ds" / "derivatives" / "MEEGqc" / "summary_reports" / "group_metrics" / "meg"
    own.mkdir(parents=True)
    (own / "desc-GlobalQualityIndexAttempt1_meg.tsv").write_text("subject\ttask\tGQI\nsub-01\trest\t70.0\n")
    tasks.clear()
    plots.make_plots_meg_qc(str(dataset), derivatives_base=str(out), analysis_mode="non-profile")
    assert tasks and all([f.path for f in task["gqi_tables"]] == [own / "desc-GlobalQualityIndexAttempt1_meg.tsv"]
                         for task in tasks)


def test_the_subject_report_runs_with_its_defaults(tmp_path, monkeypatch):
    """make_plots_meg_qc's default analysis mode was "legacy", which is no
    mode: called without one (as create_plots.py and the example script do)
    it stopped with "Invalid analysis_mode 'legacy'"."""
    import runpy
    import meg_qc.create_plots as script
    dataset = tmp_path / "ds"
    analysis = _analysis_folder(dataset)
    tasks = _collect_tasks(monkeypatch)
    plots.make_plots_meg_qc(str(dataset))
    assert [task["sub"] for task in tasks] == ["01", "02", "03"]
    assert all(task["analysis"].root == analysis.root for task in tasks)
    tasks.clear()
    monkeypatch.setattr(sys, "argv", ["create_plots.py", "--inputdata", str(dataset)])
    script.get_plots()
    assert [task["sub"] for task in tasks] == ["01", "02", "03"]
    # The example script, given the dataset on its command line (it held one
    # machine's path).
    tasks.clear()
    script = REPO / "meg_qc" / "miscellaneous" / "examples" / "run_plotting_module.py"
    monkeypatch.setattr(sys, "argv", [script.name, str(dataset), "--jobs", "1"])
    runpy.run_path(str(script), run_name="__main__")
    assert [task["sub"] for task in tasks] == ["01", "02", "03"]
    assert all(task["analysis"].root == analysis.root for task in tasks)


@pytest.mark.parametrize("options", [None, ReportOptions(stimulus_events=True),
                                     ReportOptions(stimulus_events=True, values_once=True)],
                         ids=["defaults", "one option", "both"])
def test_every_subject_s_task_gets_the_report_options(tmp_path, monkeypatch, options):
    """M3.1e: make_plots_meg_qc hands the report options to every subject's
    report (process_subject, which gives them to its figures and pages)."""
    dataset = tmp_path / "ds"
    _analysis_folder(dataset)
    tasks = []

    class Collect:
        def __init__(self, n_jobs=None, **kwargs):
            pass

        def __call__(self, items):
            tasks.extend(kwargs for _func, _args, kwargs in items)
            return []

    monkeypatch.setattr(plots, "Parallel", Collect)
    plots.make_plots_meg_qc(str(dataset), n_jobs=2, analysis_mode="non-profile",
                            **({} if options is None else {"report_options": options}))
    assert [task["report_options"] for task in tasks] == [options or ReportOptions()] * 3
