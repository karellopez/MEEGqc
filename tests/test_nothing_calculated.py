"""Run ALL and the plotting step on datasets with nothing to plot.

Both used to end in a traceback: a dataset with no recordings stopped the
calculation with ``KeyError: 'subject'``, and a dataset whose every recording
failed made the reports raise ``FileNotFoundError``. They now say why and
finish, and a dataset that did calculate is still plotted.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import meg_qc
from meg_qc.outputs import Analysis
from meg_qc.report.modes import has_calculation_results
from meg_qc.test import run_all_dispatch, run_plotting_dispatch

SETTINGS = Path(meg_qc.__file__).parent / "settings"


def _dataset(root: Path, name: str, recording: bytes | None) -> Path:
    ds = root / name
    (ds / "sub-01" / "meg").mkdir(parents=True)
    (ds / "dataset_description.json").write_text(
        json.dumps({"Name": name, "BIDSVersion": "1.9.0"}))
    if recording is not None:
        (ds / "sub-01" / "meg" / "sub-01_task-rest_meg.fif").write_bytes(recording)
    return ds


def _run_all(datasets, log):
    run_all_dispatch(
        dataset_paths=[str(d) for d in datasets],
        config_file_path=str(SETTINGS / "settings.ini"),
        internal_config_file_path=str(SETTINGS / "settings_internal.ini"),
        calc_n_jobs=1,
        plot_njobs=1,
        logger=log.append,
    )


def test_run_all_on_a_dataset_without_recordings(tmp_path):
    log: list[str] = []
    _run_all([_dataset(tmp_path, "ds_empty", None)], log)
    assert "Nothing to plot: no dataset has calculated results." in log


def test_run_all_when_every_recording_fails(tmp_path):
    ds = _dataset(tmp_path, "ds_broken", b"not a FIF file" * 100)
    log: list[str] = []
    _run_all([ds], log)
    why = [line for line in log if line.startswith("No reports for")]
    assert why and "excluded_subjects_errors.json" in why[0]
    assert "Nothing to plot: no dataset has calculated results." in log


def test_plotting_skips_only_the_dataset_without_results(tmp_path, monkeypatch):
    """One dataset calculated, one not: only the second is reported as skipped,
    the first still reaches the subject reports."""
    good = _dataset(tmp_path, "ds_good", None)
    bad = _dataset(tmp_path, "ds_bad", None)
    calc = good / "derivatives" / "MEEGqc" / "calculation" / "sub-01"
    calc.mkdir(parents=True)
    (calc / "sub-01_desc-STDs_meg.tsv").write_text("x\n1\n")

    plotted = []
    monkeypatch.setattr("meg_qc.report.build.make_subject_reports",
                        lambda ds, **kw: plotted.append(Path(ds).name))
    log: list[str] = []
    modes = run_plotting_dispatch([str(good), str(bad)], subject_report=True,
                                  multi_dataset_report=True, logger=log.append)
    assert plotted == ["ds_good"]
    assert any(line.startswith(f"No reports for {bad}") for line in log)
    assert modes["multi"] is False


def test_an_empty_calculation_folder_is_not_a_result(tmp_path):
    """Nor is a file no version of MEEGqc names as a recording's result: a
    result is what the scan finds as one (step 10: it was any file below a
    folder named calculation)."""
    root = tmp_path / "MEEGqc"
    analysis = Analysis(root=root, source=root, dataset=tmp_path)
    (root / "calculation").mkdir(parents=True)
    assert not has_calculation_results(analysis)
    (root / "calculation" / "sub-01" / "meg").mkdir(parents=True)
    (root / "calculation" / "sub-01" / "meg" / "a.tsv").write_text("")
    assert not has_calculation_results(analysis)
    (root / "calculation" / "sub-01" / "meg" / "sub-01_task-rest_desc-STDs_meg.tsv").write_text("")
    assert has_calculation_results(analysis)


# ── reports apart from the calculation (Scenario C, decision D4) ──────────

def _calculated(ds: Path, *profile: str) -> None:
    calc = ds.joinpath("derivatives", "MEEGqc", *profile, "calculation", "sub-01", "meg")
    calc.mkdir(parents=True)
    (calc / "sub-01_task-rest_desc-STDs_meg.tsv").write_text("x\n1\n")


def _files_in(folder: Path) -> list:
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*")) if folder.exists() else []


@pytest.mark.parametrize("layout", ["bids", "literal"])
@pytest.mark.parametrize("mode, profile", [("non-profile", None), ("reuse-profile", "p1"),
                                           ("latest-profile", None)])
def test_reports_go_to_an_output_folder_the_calculation_is_not_in(tmp_path, monkeypatch, layout,
                                                                    mode, profile):
    """Calculated in the dataset, reported into another folder: the reports
    read the dataset's calculation (F2: the command line refused, saying the
    output folder had no calculated results)."""
    ds = _dataset(tmp_path, "ds", None)
    _calculated(ds, *(["profiles", "p1"] if mode != "non-profile" else []))
    out = tmp_path / "reports_here"
    seen = []
    monkeypatch.setattr("meg_qc.report.build.make_subject_reports",
                        lambda ds_, **kw: seen.append(kw["derivatives_base"]))
    log: list[str] = []
    run_plotting_dispatch([str(ds)], derivatives_output=str(out), subject_report=True, logger=log.append,
                          analysis_mode=mode, analysis_id=profile, output_layout=layout)
    assert seen == [str(out)], log
    assert not any(line.startswith("No reports for") for line in log)


@pytest.mark.parametrize("mode, profile", [("non-profile", None), ("reuse-profile", "p1"),
                                           ("latest-profile", None)])
def test_refusing_to_report_writes_nothing_into_the_output_folder(tmp_path, mode, profile):
    ds = _dataset(tmp_path, "ds", None)
    out = tmp_path / "reports_here"
    out.mkdir()
    log: list[str] = []
    assert run_plotting_dispatch([str(ds)], derivatives_output=str(out), subject_report=True,
                                 logger=log.append, analysis_mode=mode, analysis_id=profile) == {}
    assert any(line.startswith(f"No reports for {ds}") for line in log), log
    assert _files_in(out) == []
    assert _files_in(ds / "derivatives") == []


def _subject_analysis():
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location(
        "subject_analysis", Path(__file__).resolve().parent / "fixtures" / "subject_analysis.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("subject_analysis", module)
    spec.loader.exec_module(module)
    return module


def test_a_dataset_folder_that_does_not_exist_is_said_and_its_outputs_reported(tmp_path, monkeypatch):
    """3.3c4 R3 (7): --inputdata naming a folder that does not exist, --derivatives_output the folder holding its
    calculation's outputs: the log says plainly that the dataset folder does not exist and that the reports are built
    from those outputs (a report reads nothing else), and every report asked for is built; the subject reports no
    longer say "No data found ... Check directory path in config file" (plotting reads no settings file)."""
    import sys

    from meg_qc.outputs import path_for
    from meg_qc.test import get_plots

    outputs = tmp_path / "copied"
    analysis = _subject_analysis().analysis(outputs / "ds", gqi_attempts=1)
    gone = tmp_path / "not_here" / "ds"
    log: list[str] = []
    built = run_plotting_dispatch([str(gone)], derivatives_output=str(outputs), subject_report=True,
                                  dataset_report=True, logger=log.append)
    assert built == {"subject": True, "dataset": True, "multi": False}
    said = [line for line in log if "does not exist" in line]
    assert said and said[0].startswith(f"Note: the dataset folder {gone} does not exist. A report reads only the "
                                       "calculation's outputs, so its reports are built from those in ")
    for modality in ("meg", "eeg"):
        assert path_for(analysis, "subject_report", subject="01", modality=modality).is_file()
        assert path_for(analysis, "dataset_qa_report", modality=modality).is_file()
    monkeypatch.setattr(sys, "argv", ["run-meegqc-plotting", "--inputdata", str(gone), "--derivatives_output",
                                      str(outputs), "--subject-report"])
    assert get_plots() is None, "reports built: exit 0"


def test_a_request_that_builds_nothing_fails_and_says_which_folder(tmp_path, monkeypatch, capsys):
    """3.3c4 R3 (7): a dataset folder that does not exist and no outputs anywhere: the log names the folder that does
    not exist, nothing is built, the command exits 1."""
    import sys

    from meg_qc.test import get_plots

    gone = tmp_path / "typo" / "ds"
    log: list[str] = []
    assert run_plotting_dispatch([str(gone)], subject_report=True, logger=log.append) == {}
    assert any(line.startswith(f"No reports for {gone}: the dataset folder {gone} does not exist") for line in log)
    monkeypatch.setattr(sys, "argv", ["run-meegqc-plotting", "--inputdata", str(gone), "--subject-report"])
    assert get_plots() == 1
    out = capsys.readouterr().out
    assert "does not exist" in out and "Nothing to plot" in out and "config file" not in out
    assert not gone.exists() and not gone.parent.exists(), "nothing written where the dataset was meant to be"


def test_a_plotting_request_in_the_calculation_s_profile_mode_is_read_only(tmp_path, monkeypatch):
    """The plotting reads: 'new-profile' with a profile is read as 'reuse-profile' (said); without one it is refused
    in a sentence, which the command line gives as its usage error (exit 2)."""
    import sys

    import pytest

    from meg_qc.test import get_plots

    log: list[str] = []
    gone = tmp_path / "nowhere" / "ds"
    assert run_plotting_dispatch([str(gone)], analysis_mode="new-profile", analysis_id="p1", logger=log.append) == {}
    assert "[Plotting] analysis_mode='new-profile' mapped to 'reuse-profile' for read-only plotting." in log
    with pytest.raises(ValueError, match="requires --analysis_id"):
        run_plotting_dispatch([str(gone)], analysis_mode="new-profile", logger=log.append)
    monkeypatch.setattr(sys, "argv", ["run-meegqc-plotting", "--inputdata", str(gone), "--analysis_mode", "new-profile"])
    with pytest.raises(SystemExit) as stopped:
        get_plots()
    assert stopped.value.code == 2


def test_the_plotting_command_refusing_released_outputs_returns_1_in_process(tmp_path, monkeypatch):
    """The refusal of outputs of MEEGqc 1.0.7 or earlier (a 'Meg_QC' folder) ends get_plots with status 1 in the
    process too, before its rule for a request that builds nothing (test_convert_layout runs the console command)."""
    import importlib.util
    import sys

    from meg_qc.test import get_plots

    spec = importlib.util.spec_from_file_location("convert_trees", Path(__file__).resolve().parent / "fixtures" /
                                                  "convert_trees.py")
    trees = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trees)
    ds = trees.dataset(tmp_path)
    trees.released(ds / "derivatives" / "Meg_QC", "0.9.0")
    monkeypatch.setattr(sys, "argv", ["run-meegqc-plotting", "--inputdata", str(ds), "--dataset-report"])
    assert get_plots() == 1
