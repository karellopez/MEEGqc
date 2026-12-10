"""Decision 16 (3.3c3): the report flags of both commands that build reports, one report per level, QA and QC in one;
the flags of 1.1.2 and 1.2.0 stop the command with one sentence naming their replacement, and nothing runs
(meg_qc.report.modes)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

import meg_qc.test as cli
from meg_qc.report.modes import (ALL_FLAG, FLAGS, NO_DATASET_REPORTS, RENAMED, Modes, check_request, modes_of,
                                 renamed_sentence)


def test_the_reports_a_request_builds():
    assert modes_of() == Modes(subject=True), "none named: the subject reports, as before"
    assert modes_of(dataset_report=True) == Modes(dataset=True)
    assert modes_of(subject_report=True, multi_dataset_report=True) == Modes(subject=True, multi=True)
    assert modes_of(all_reports=True) == Modes(True, True, True)
    assert Modes(True, True, True).without_multi() == Modes(True, True, False)
    assert set(FLAGS.values()) | {ALL_FLAG} == {"--subject-report", "--dataset-report", "--multi-dataset-report",
                                               "--all-reports"}


@pytest.mark.parametrize("old, new", sorted(RENAMED.items()))
@pytest.mark.parametrize("command", ["get_plots", "run_megqc"])
def test_an_old_flag_stops_with_its_replacement_and_runs_nothing(monkeypatch, capsys, old, new, command):
    ran = []
    monkeypatch.setattr(cli, "run_plotting_dispatch", lambda **kw: ran.append(kw))
    monkeypatch.setattr(cli, "run_all_dispatch", lambda **kw: ran.append(kw))
    extra = ["--run-all"] if command == "run_megqc" else []
    monkeypatch.setattr(sys, "argv", ["prog", "--inputdata", "/data/ds", *extra, old])
    with pytest.raises(SystemExit) as stopped:
        getattr(cli, command)()
    assert stopped.value.code == 2 and ran == []
    err = capsys.readouterr().err
    assert err == f"prog: error: {renamed_sentence(old)}\n" and new in err
    assert err.count(". ") == 0, "one sentence"


def test_the_old_flags_are_not_in_the_help_and_the_new_ones_are(monkeypatch, capsys):
    for command in ("get_plots", "run_megqc"):
        monkeypatch.setattr(sys, "argv", ["prog", "--help"])
        with pytest.raises(SystemExit):
            getattr(cli, command)()
        out = capsys.readouterr().out
        for flag in (*FLAGS.values(), ALL_FLAG, NO_DATASET_REPORTS):
            assert flag in out, (command, flag)
        for old in RENAMED:
            assert f"{old} " not in out.replace(ALL_FLAG, ""), (command, old)


@pytest.mark.parametrize("argv, expected", [
    ([], dict(subject_report=False, dataset_report=False, multi_dataset_report=False, all_reports=False,
              build_dataset_reports=True)),
    (["--dataset-report", "--multi-dataset-report", "--no-dataset-reports"],
     dict(subject_report=False, dataset_report=True, multi_dataset_report=True, all_reports=False,
          build_dataset_reports=False)),
    (["--all-reports"], dict(subject_report=False, dataset_report=False, multi_dataset_report=False,
                             all_reports=True, build_dataset_reports=True)),
])
def test_the_plotting_command_hands_its_reports_to_the_dispatch(monkeypatch, argv, expected):
    seen = {}
    monkeypatch.setattr(cli, "run_plotting_dispatch", lambda **kw: seen.update(kw))
    monkeypatch.setattr(sys, "argv", ["run-meegqc-plotting", "--inputdata", "/data/ds1", "/data/ds2", *argv])
    cli.get_plots()
    assert {k: seen[k] for k in expected} == expected


def test_run_all_builds_every_report_unless_it_names_some(monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "run_all_dispatch", lambda **kw: seen.update(kw))
    monkeypatch.setattr(sys, "argv", ["run-meegqc", "--inputdata", "/data/ds", "--run-all"])
    cli.run_megqc()
    assert seen["all_reports"] is True and seen["build_dataset_reports"] is True
    monkeypatch.setattr(sys, "argv", ["run-meegqc", "--inputdata", "/data/ds", "--run-all", "--subject-report"])
    cli.run_megqc()
    assert seen["all_reports"] is False and seen["subject_report"] is True


@pytest.mark.parametrize("paths, modes, tsv, out, words", [
    ([], Modes(subject=True), None, None, "At least one dataset"),
    (["a"], Modes(multi=True), None, None, "--multi-dataset-report requires at least two datasets"),
    (["a", "b"], Modes(dataset=True), "t.tsv", None, "--input_tsv is only valid with --dataset-report of a single"),
    (["a", "b"], Modes(dataset=True, multi=True), "t.tsv", None, "--input_tsv is only valid"),
    (["a"], Modes(subject=True, dataset=True), None, "r.html", "exactly one report"),
    (["a"], Modes(subject=True), None, "r.html", "not used by --subject-report"),
    (["a", "b"], Modes(dataset=True), None, "r.html", "only supported for a single dataset"),
])
def test_a_request_a_report_cannot_build_is_refused_with_a_sentence(paths, modes, tsv, out, words):
    with pytest.raises(ValueError, match=words):
        check_request(paths, modes, tsv, out)


def test_a_valid_request_passes():
    check_request(["a"], Modes(dataset=True), "t.tsv", "r.html")
    check_request(["a", "b"], Modes(multi=True), None, "r.html")


def test_an_old_flag_stops_the_installed_command_too(tmp_path):
    """Through the console script's entry, in a fresh interpreter: exit status 2, the sentence, nothing written."""
    code = ("import sys; from meg_qc.test import get_plots as f; "
            f"sys.argv = ['run-meegqc-plotting', '--inputdata', {str(tmp_path)!r}, '--qa-dataset']; sys.exit(f())")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 2 and "--qa-dataset is now --dataset-report" in done.stderr
    assert list(tmp_path.iterdir()) == []


def test_the_dispatch_says_what_it_builds_and_skips(monkeypatch, tmp_path):
    """No report asked: the subject reports, said in the log; the multi-dataset report asked over two datasets of
    which one has no calculation: skipped, said."""
    import importlib.util as iu
    import meg_qc.test as T
    fixtures = Path(__file__).resolve().parent / "fixtures"
    spec = iu.spec_from_file_location("dataset_analysis", fixtures / "dataset_analysis.py")
    DA = iu.module_from_spec(spec)
    sys.modules["dataset_analysis"] = DA
    spec.loader.exec_module(DA)
    DA.analysis(tmp_path / "ds_a", gqi_attempts=1)
    (tmp_path / "ds_b").mkdir()
    (tmp_path / "ds_b" / "dataset_description.json").write_text('{"Name": "ds_b", "BIDSVersion": "1.8.0"}')
    import meg_qc.report.build as B
    import meg_qc.report.dataset_build as DB
    import meg_qc.report.multi_build as MB
    built = []
    monkeypatch.setattr(B, "make_subject_reports", lambda *a, **k: built.append("subject") or {})
    monkeypatch.setattr(DB, "make_dataset_reports", lambda *a, **k: built.append("dataset") or {})
    monkeypatch.setattr(MB, "make_multi_dataset_reports", lambda *a, **k: built.append("multi") or {})
    said = []
    T.run_plotting_dispatch([str(tmp_path / "ds_a")], logger=said.append)
    assert built == ["subject"] and any("No report selected; building the subject reports (--subject-report)." in s
                                        for s in said)
    built.clear()
    T.run_plotting_dispatch([str(tmp_path / "ds_a"), str(tmp_path / "ds_b")], multi_dataset_report=True,
                            logger=said.append)
    assert built == [] and any("fewer than two datasets have calculated results" in s for s in said), said
