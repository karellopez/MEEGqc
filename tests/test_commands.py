"""What the console scripts do (``meg_qc.commands`` and ``meg_qc/test.py``):
the datasets a run is given with each one's subjects, settings and workers,
the analysis mode a reading step uses, the overrides said as they are read,
the settings copied by ``get-meegqc-config``, ``meegqc-summarize``'s
sentences, and the arguments the report scripts share. No test data."""
from __future__ import annotations

import argparse
import json
import re
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import meg_qc
import meg_qc.test as cli
from meg_qc.commands import datasets as D
from meg_qc.commands import parsers as P
from meg_qc.commands import reports
from meg_qc.report.modes import modes_of

REPO = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# The datasets a run is given
# --------------------------------------------------------------------------- #
def test_the_package_and_its_settings_files_are_found():
    assert D.installation_dir() == os.path.dirname(os.path.abspath(meg_qc.__file__))
    paths = D.default_config_paths(D.installation_dir())
    assert Path(paths["user"]).name == "settings.ini" and Path(paths["internal"]).name == "settings_internal.ini"
    assert Path(paths["user"]).is_file() and Path(paths["internal"]).is_file()


def test_one_dataset_or_several_are_a_list():
    assert D.normalize_dataset_paths("ds") == ["ds"]
    assert D.normalize_dataset_paths([Path("a"), "b"]) == ["a", "b"]


@pytest.mark.parametrize("subs, expected", [
    (None, "all"), ([], "all"), (["  ", ""], "all"), ([" 01", "02 "], ["01", "02"]),
])
def test_the_subjects_given(subs, expected):
    assert D.resolve_sub_list(subs) == expected


def test_subjects_per_dataset():
    assert D.parse_subs_per_dataset_entries(None) is None
    parsed = D.parse_subs_per_dataset_entries(["/a/ds1/::001, 002", "/a/ds2::all", "/a/ds3::", "/a/ds4::,,"])
    assert parsed == {"/a/ds1": ["001", "002"], "/a/ds2": "all", "/a/ds3": "all", "/a/ds4": "all"}
    with pytest.raises(ValueError, match=r"^Each --subs_per_dataset entry must follow "
                                         r"<dataset_path>::<all\|sub1,sub2,\.\.\.>$"):
        D.parse_subs_per_dataset_entries(["/a/ds1"])
    with pytest.raises(ValueError, match=r'^The --subs_per_dataset entry "  ::001" names no dataset: give it as '
                                         r"<dataset_path>::<all\|sub1,sub2,\.\.\.>\.$"):
        D.parse_subs_per_dataset_entries(["  ::001"])


def test_settings_per_dataset():
    assert D.parse_config_per_dataset_entries([]) is None
    assert D.parse_config_per_dataset_entries(["/a/ds1/:: /s/one.ini "]) == {"/a/ds1": "/s/one.ini"}
    with pytest.raises(ValueError, match=r"^Each --config_per_dataset entry must follow "
                                         r"<dataset_path>::<path/to/settings.ini>$"):
        D.parse_config_per_dataset_entries(["/a/ds1=/s/one.ini"])
    with pytest.raises(ValueError, match=r'^The --config_per_dataset entry "/a/ds1::  " names no settings file: '
                                         r"give it as <dataset_path>::<path/to/settings\.ini>\.$"):
        D.parse_config_per_dataset_entries(["/a/ds1::  "])


@pytest.mark.parametrize("entry", ["::x.ini", "  ::x.ini"])
def test_a_settings_entry_without_a_dataset_is_refused_not_read_as_the_current_folder(entry):
    """Q2a's defect 1: the empty dataset was checked after ``os.path.normpath``, which makes "" the current folder
    ".", so ``::x.ini`` gave dataset "." the settings ``x.ini``."""
    with pytest.raises(ValueError, match=rf'^The --config_per_dataset entry "{re.escape(entry)}" names no dataset: '
                                         r"give it as <dataset_path>::<path/to/settings\.ini>\.$"):
        D.parse_config_per_dataset_entries(["/a/ds1::one.ini", entry])


def test_the_command_line_refuses_such_an_entry_with_its_sentence(monkeypatch, capsys):
    """What a user of ``run-meegqc`` and ``globalqualityindex`` sees: the sentence, exit status 2, nothing run."""
    ran = []
    monkeypatch.setattr(cli, "run_calculation_dispatch", lambda **kw: ran.append(kw) or [])
    monkeypatch.setattr(cli, "run_gqi_dispatch", lambda *a, **kw: ran.append(kw) or [])
    for argv, function in ((["run-meegqc"], cli.run_megqc), (["globalqualityindex"], cli.run_gqi)):
        monkeypatch.setattr(sys, "argv", argv + ["--inputdata", "/a/ds1", "--config_per_dataset", "::x.ini"])
        with pytest.raises(SystemExit) as stop:
            function()
        assert stop.value.code == 2
        assert 'error: The --config_per_dataset entry "::x.ini" names no dataset' in capsys.readouterr().err
    assert ran == []


def test_each_dataset_gets_its_own_settings_subjects_and_workers_else_the_shared_ones():
    per_cfg = {"/a/ds1": "one.ini", os.path.normpath("/a/ds2"): "two.ini"}
    assert D.resolve_dataset_config_path("/a/ds1", "default.ini", "all.ini", per_cfg) == "one.ini"
    assert D.resolve_dataset_config_path("/a/ds2/", "default.ini", None, per_cfg) == "two.ini"
    assert D.resolve_dataset_config_path("/a/ds3", "default.ini", "all.ini", per_cfg) == "all.ini"
    assert D.resolve_dataset_config_path("/a/ds3", "default.ini") == "default.ini"
    subs = {"/a/ds1": ["01"], "/a/ds2": "all"}
    assert D.resolve_dataset_sub_list("/a/ds1", "all", subs) == ["01"]
    assert D.resolve_dataset_sub_list("/a/ds2/", ["09"], subs) == "all"
    assert D.resolve_dataset_sub_list("/a/ds3", ["09"], subs) == ["09"]
    assert D.resolve_dataset_sub_list("/a/ds3", ["09"]) == ["09"]
    jobs = {"/a/ds1": "3", "/a/ds2/": 2}
    assert D.resolve_dataset_njobs("/a/ds1", 1, jobs) == 3
    assert D.resolve_dataset_njobs("/a/ds2", 1, jobs) == 2
    assert D.resolve_dataset_njobs("/a/ds3", "4", jobs) == 4
    assert D.resolve_dataset_njobs("/a/ds3", 5) == 5


@pytest.mark.parametrize("who, mode, given, expected, said", [
    ("Plotting", "latest-profile", None, ("latest-profile", None), []),
    ("Plotting", None, None, ("non-profile", None), []),
    ("Plotting", " New-Profile ", "p1", ("reuse-profile", "p1"),
     ["[Plotting] analysis_mode='new-profile' mapped to 'reuse-profile' for read-only plotting."]),
    ("GQI", "new-profile", "p2", ("reuse-profile", "p2"),
     ["[GQI] analysis_mode='new-profile' mapped to 'reuse-profile' for read-only GQI regeneration."]),
])
def test_a_reading_step_reads_the_profile_a_calculation_wrote(who, mode, given, expected, said):
    lines = []
    assert D.read_mode(mode, given, lines.append, who) == expected
    assert lines == said


@pytest.mark.parametrize("who, step", [("Plotting", "plotting"), ("GQI", "GQI")])
def test_a_new_profile_without_an_id_is_refused_by_a_reading_step(who, step):
    with pytest.raises(ValueError, match=rf"^analysis_mode='new-profile' requires --analysis_id for {step}\. "
                                         r"Use analysis_mode='reuse-profile'\|'latest-profile'\|'non-profile'\.$"):
        D.read_mode("new-profile", None, print, who)


def test_the_outputs_a_reading_step_reads_and_the_old_ones_it_refuses(tmp_path):
    ds = tmp_path / "ds"
    (ds / "derivatives" / "Meg_QC").mkdir(parents=True)
    lines = []
    layout, outputs = D.dataset_outputs([str(ds)], None, " BIDS ")
    assert (layout, outputs) == ("bids", {str(ds): None})
    with pytest.raises(D.LegacyOutputs) as refused:
        D.read_outputs([str(ds)], None, "bids", lines.append)
    assert refused.value.exit_status == 1 and lines and str(refused.value) == lines[0]
    other = tmp_path / "other"
    other.mkdir()
    assert D.read_outputs([str(other)], str(tmp_path / "out"), "literal", lines.append) == (
        "literal", {str(other): str(tmp_path / "out")})


# --------------------------------------------------------------------------- #
# The command lines
# --------------------------------------------------------------------------- #
def _reuse_without_id(parser_of, prog, argv, capsys):
    with pytest.raises(SystemExit) as stop:
        cli._parsed(parser_of(prog), argv, reuse_needs_id=True)
    assert stop.value.code == 2
    assert "analysis_mode='reuse-profile' requires --analysis_id." in capsys.readouterr().err


def test_a_reuse_profile_without_an_id_stops_the_calculation_and_the_gqi(capsys):
    _reuse_without_id(lambda prog: P.calculation_parser(prog, prog + "-plotting"), "run-meegqc",
                      ["--inputdata", "ds", "--analysis_mode", "reuse-profile"], capsys)
    _reuse_without_id(P.gqi_parser, "globalqualityindex", ["--inputdata", "ds", "--analysis_mode", "reuse-profile"],
                      capsys)


def test_a_wrong_duration_format_stops_a_command_with_its_sentence(monkeypatch, capsys):
    def wrong():
        raise ValueError("duration_format must be compact or fixed")
    monkeypatch.setattr(cli, "use_duration_format", wrong)
    with pytest.raises(SystemExit):
        cli._parsed(P.summarize_parser("meegqc-summarize"), ["folder"])
    assert "meegqc-summarize: error: duration_format must be compact or fixed" in capsys.readouterr().err


def test_the_plotting_command_of_each_family_is_named_by_run_all():
    assert cli._plotting_invocation("run-megqc") == "run-megqc-plotting"
    assert cli._plotting_invocation("run-meegqc-plotting") == "run-meegqc-plotting"


@pytest.mark.parametrize("argv0, expected", [("", "fallback"), ("/bin/run-meegqc", "run-meegqc"),
                                             (r"C:\Scripts\run-megqc.exe", "run-megqc"), (".exe", "fallback")])
def test_a_command_is_named_as_it_was_typed(monkeypatch, argv0, expected):
    monkeypatch.setattr(sys, "argv", [argv0.replace("\\", os.sep)])
    assert cli._invocation_name("fallback") == expected


def test_the_calculation_says_its_overrides_as_it_reads_them(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["run-meegqc", "--inputdata", "/d/ds1", "/d/ds2", "--subs", "01", "02",
                                      "--subs_per_dataset", "/d/ds1::001,002", "/d/ds2::all",
                                      "--config", "/s/all.ini", "--config_per_dataset", "/d/ds2::/s/two.ini"])
    seen = {}
    monkeypatch.setattr(cli, "run_calculation_dispatch", lambda **kw: seen.update(kw) or [])
    cli.run_megqc()
    out = capsys.readouterr().out.splitlines()
    assert "Subjects to process: ['01', '02']" in out
    assert out[out.index("Per-dataset subject overrides enabled:") + 1:][:2] == [
        "  - /d/ds1 -> 001,002", "  - /d/ds2 -> all"]
    assert "Global config selected: /s/all.ini" in out
    assert out[out.index("Per-dataset config overrides enabled:") + 1] == "  - /d/ds2 -> /s/two.ini"
    assert seen["dataset_subs"] == {"/d/ds1": ["001", "002"], "/d/ds2": "all"}
    assert seen["config_per_dataset"] == {"/d/ds2": "/s/two.ini"} and seen["global_config_file_path"] == "/s/all.ini"
    assert seen["sub_list"] == ["01", "02"] and seen["n_jobs"] == 1 and seen["logger"] is print


def test_a_wrong_override_stops_the_calculation_and_the_gqi(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["run-meegqc", "--inputdata", "ds", "--config_per_dataset", "ds=one.ini"])
    with pytest.raises(SystemExit):
        cli.run_megqc()
    assert "Each --config_per_dataset entry must follow" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", ["globalqualityindex", "--inputdata", "ds", "--config_per_dataset", "x"])
    with pytest.raises(SystemExit):
        cli.run_gqi()
    assert "Each --config_per_dataset entry must follow" in capsys.readouterr().err


def test_the_gqi_command_hands_its_datasets_to_its_dispatch(monkeypatch):
    seen = {}
    monkeypatch.setattr(sys, "argv", ["globalqualityindex", "--inputdata", "ds", "--config", "all.ini"])
    monkeypatch.setattr(cli, "run_gqi_dispatch", lambda **kw: seen.update(kw))
    assert cli.run_gqi() is None
    assert seen["default_config_file_path"] == os.path.join(D.installation_dir(), "settings", "settings.ini")
    assert seen["global_config_file_path"] == "all.ini" and seen["dataset_paths"] == ["ds"]

    def refused(**_kw):
        raise D.LegacyOutputs("old")
    monkeypatch.setattr(cli, "run_gqi_dispatch", refused)
    assert cli.run_gqi() == 1


@pytest.mark.parametrize("installed, said", [
    ([SimpleNamespace(settings_section="MEGNET", label="MEGnet"), SimpleNamespace(settings_section="", label="x")],
     "Including the settings of installed plugins: [MEGNET] (MEGnet)"),
    ([], None),
], ids=["a plugin with settings", "none"])
def test_get_config_copies_the_settings_with_the_plugins_sections(monkeypatch, tmp_path, capsys, installed, said):
    from meg_qc.plugins import registry
    monkeypatch.setattr(sys, "argv", ["get-meegqc-config", "--target_directory", str(tmp_path),
                                      "--filename", "mine.ini"])
    monkeypatch.setattr(registry, "plugins", lambda: installed)
    monkeypatch.setattr(registry, "with_plugin_sections", lambda text: text + "\n[MEGNET]\n")
    cli.get_config()
    out = capsys.readouterr().out
    source = (Path(D.installation_dir()) / "settings" / "settings.ini").read_text(encoding="utf-8")
    assert (tmp_path / "mine.ini").read_text(encoding="utf-8") == source + "\n[MEGNET]\n"
    assert f"The config file has been copied to {tmp_path / 'mine.ini'}" in out
    assert (said in out) if said else ("Including the settings" not in out)


def test_summarize_says_what_it_did_and_fails_when_a_recording_could_not_be(monkeypatch, tmp_path, capsys):
    from meg_qc import summaries
    from meg_qc.outputs.folders import Analysis
    root = tmp_path / "MEEGqc"
    analysis = Analysis(root=root, source=root, dataset=tmp_path)
    done = summaries.Summarized(analysis, recordings=(), failed=(("sub-01_meg", "KeyError: 'x'"),),
                                absent=(("sub-02_meg", ("digitization", "aperiodic slope")),))
    monkeypatch.setattr(summaries, "summarize", lambda analysis, rebuild: done)
    assert cli._summarized(analysis, False) == 1
    out = capsys.readouterr().out
    assert "every summary was up to date." in out
    assert "sub-01_meg could not be summarized: KeyError: 'x'" in out
    assert "1 recording(s) have no digitization, e.g. sub-02_meg" in out
    assert "1 recording(s) have no aperiodic slope, e.g. sub-02_meg" in out
    assert cli.run_summarize([str(tmp_path / "nothing")]) == 1
    assert "holds no MEEGqc calculation: nothing to summarize." in capsys.readouterr().out


def test_the_report_scripts_share_their_dataset_arguments():
    for word in ("created", "used"):
        parser = argparse.ArgumentParser()
        P.add_dataset_arguments(parser, word)
        args = parser.parse_args(["--inputdata", "ds"])
        assert (args.inputdata, args.derivatives_output) == ("ds", None)
        assert f"will be {word} automatically" in " ".join(parser.format_help().split())


# --------------------------------------------------------------------------- #
# The reports a plotting run builds
# --------------------------------------------------------------------------- #
def test_the_reports_asked_for_and_possible():
    lines = []
    modes = reports.requested_modes(["ds"], (False, False, True, False), None, None, lines.append)
    assert (modes.subject, modes.dataset, modes.multi) == (False, False, False)
    assert lines == ["Skipping the multi-dataset report: at least two datasets are required."]
    lines.clear()
    modes = reports.requested_modes(["a", "b"], (False, False, False, False), None, None, lines.append)
    assert (modes.subject, modes.multi) == (True, False) and lines[0].startswith("No report selected;")
    kept, modes = reports.calculated_only(["a", "b"], ["a"], modes_of(all_reports=True), lines.append)
    assert kept == ["a"] and not modes.multi
    assert lines[-1] == "Skipping the multi-dataset report: fewer than two datasets have calculated results."
    assert reports.calculated_only(["a", "b"], ["a", "b"], modes, lines.append) == (["a", "b"], modes)


def test_a_run_without_datasets_is_refused():
    with pytest.raises(ValueError, match="No dataset paths provided for calculation."):
        cli.run_calculation_dispatch([], "settings.ini", "internal.ini")
    with pytest.raises(ValueError, match="No dataset paths provided for GQI."):
        cli.run_gqi_dispatch([], "settings.ini")


def test_run_all_shares_one_new_profile_between_the_calculation_and_the_reports(monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "timestamp_analysis_id", lambda: "20261211_070000")
    monkeypatch.setattr(cli, "run_calculation_dispatch", lambda **kw: seen.update(calc=kw))
    monkeypatch.setattr(cli, "run_plotting_dispatch", lambda **kw: seen.update(plot=kw))
    lines = []
    cli.run_all_dispatch(["ds"], "settings.ini", "internal.ini", analysis_mode=" New-Profile", logger=lines.append)
    assert seen["calc"]["analysis_id"] == seen["plot"]["analysis_id"] == "20261211_070000"
    assert (seen["calc"]["analysis_mode"], seen["plot"]["analysis_mode"]) == ("new-profile", "reuse-profile")
    assert lines == ["[Run ALL] Generated shared analysis_id: 20261211_070000"]


def test_the_multi_dataset_report_stays_while_two_datasets_have_results():
    lines = []
    kept, modes = reports.calculated_only(["a", "b", "c"], ["a", "c"], modes_of(all_reports=True), lines.append)
    assert kept == ["a", "c"] and modes.multi and lines == []


# --------------------------------------------------------------------------- #
# Every command line, as data
# --------------------------------------------------------------------------- #
#: The parsers of the console scripts and of the report scripts, as each is made.
PARSERS = {
    "run-meegqc": lambda: P.calculation_parser("run-meegqc", "run-meegqc-plotting"),
    "run-meegqc-plotting": lambda: P.plotting_parser("run-meegqc-plotting"),
    "get-meegqc-config": lambda: P.config_parser("get-meegqc-config"),
    "globalqualityindex": lambda: P.gqi_parser("globalqualityindex"),
    "meegqc-summarize": lambda: P.summarize_parser("meegqc-summarize"),
    "meegqc-convert-layout": lambda: P.convert_layout_parser("meegqc-convert-layout"),
}


def _value(value):
    return value if value is None or isinstance(value, (str, bool, int, float)) else repr(value)


def _action(action: argparse.Action) -> dict:
    return {"options": list(action.option_strings), "dest": action.dest, "default": _value(action.default),
            "choices": list(action.choices) if action.choices is not None else None, "nargs": _value(action.nargs),
            "type": getattr(action.type, "__name__", _value(action.type)), "metavar": _value(action.metavar),
            "required": action.required, "help": action.help, "kind": type(action).__name__}


def parsers_as_data() -> dict:
    """Every command line as data, independent of how a Python version lays out ``--help``."""
    out = {}
    for name, make in PARSERS.items():
        parser = make()
        out[name] = {"prog": parser.prog, "description": parser.description,
                     "formatter": parser.formatter_class.__name__,
                     "groups": [[g.title, g.description] for g in parser._action_groups],
                     "arguments": [_action(a) for a in parser._actions]}
    for word in ("created", "used"):
        parser = argparse.ArgumentParser(prog="report-script")
        P.add_dataset_arguments(parser, word)
        out[f"report script ({word})"] = {"arguments": [_action(a) for a in parser._actions]}
    return out


def test_every_command_line_is_the_one_its_users_read():
    """Each command's arguments, defaults and help as tests/fixtures/command_lines.json
    holds them (the commands' --help of MEEGqc before the command lines moved to
    meg_qc.commands.parsers, step Q2a, compared text for text). A change to a command
    line is deliberate: make the file again from the parsers (``parsers_as_data``)."""
    expected = json.loads((REPO / "tests" / "fixtures" / "command_lines.json").read_text(encoding="utf-8"))
    assert parsers_as_data() == expected


# --------------------------------------------------------------------------- #
# What the dispatchers hand on and say
# --------------------------------------------------------------------------- #
def test_the_calculation_dispatch_hands_each_dataset_its_own_settings(monkeypatch, tmp_path):
    from meg_qc.calculation import meg_qc_pipeline as pipe
    calls = []

    def calculated(**kwargs):
        calls.append(kwargs)
        return [f"analysis of {Path(kwargs['ds_paths']).name}"]
    monkeypatch.setattr(pipe, "make_derivative_meg_qc", calculated)
    lines = []
    out = cli.run_calculation_dispatch(
        ["/d/ds1", "/d/ds2"], "user.ini", "internal.ini", sub_list=["01"], n_jobs=2,
        derivatives_output=str(tmp_path / "out"), dataset_njobs={"/d/ds2": 3}, dataset_subs={"/d/ds1": "all"},
        global_config_file_path="all.ini", config_per_dataset={"/d/ds2": "two.ini"}, analysis_mode="reuse-profile",
        analysis_id="p1", existing_config_policy="stop", processed_subjects_policy="rerun", interactive_prompts=True,
        keep_temp_on_error=True, memory_guard=False, mem_fraction=0.25, mem_reserve_gb=2.0, assume_expansion=3.0,
        logger=lines.append, output_layout="literal", output_format="bids")
    assert out == ["analysis of ds1", "analysis of ds2"]
    run = calls[0].pop("run")
    assert calls[1].pop("run") is run and run.expected == 2
    common = dict(internal_config_file_path="internal.ini", analysis_mode="reuse-profile", analysis_id="p1",
                  existing_config_policy="stop", processed_subjects_policy="rerun", memory_guard=False,
                  mem_fraction=0.25, mem_reserve_gb=2.0, assume_expansion=3.0, interactive_prompts=True,
                  keep_temp_on_error=True, output_layout="literal", output_format="bids")
    assert calls == [
        dict(default_config_file_path="all.ini", ds_paths="/d/ds1", sub_list="all", n_jobs=2,
             derivatives_base=str(tmp_path / "out" / "ds1"), **common),
        dict(default_config_file_path="two.ini", ds_paths="/d/ds2", sub_list=["01"], n_jobs=3,
             derivatives_base=str(tmp_path / "out" / "ds2"), **common)]
    assert lines[0] == "[Calculation] Dataset 1/2 started: /d/ds1 (n_jobs=2, subs=all, config=all.ini)"
    assert lines[1].startswith("[Calculation] Dataset 1/2 finished in ") and lines[1].endswith(": /d/ds1")
    assert lines[2] == "[Calculation] Dataset 2/2 started: /d/ds2 (n_jobs=3, subs=01, config=two.ini)"
    assert lines[-1].startswith("[Calculation] All datasets finished: ") and len(lines) == 5


def test_the_calculation_says_where_a_non_profile_run_writes_and_makes_one_profile_id(monkeypatch):
    monkeypatch.setattr(cli, "timestamp_analysis_id", lambda: "20261211_080000")
    lines = []
    assert cli._calculation_mode(None, None, lines.append) == ("non-profile", None)
    assert lines == ["[Calculation] analysis_mode='non-profile' writes into the MEEGqc folder itself. Use a profile "
                     "mode (new-profile/reuse-profile/latest-profile) for sensitivity-analysis runs, each in "
                     "MEEGqc/profiles/<analysis_id>."]
    lines.clear()
    assert cli._calculation_mode(" New-Profile ", None, lines.append) == ("new-profile", "20261211_080000")
    assert lines == ["[Calculation] Generated shared analysis_id: 20261211_080000"]
    assert cli._calculation_mode("new-profile", "mine", lines.append) == ("new-profile", "mine")
    assert cli._calculation_mode("latest-profile", None, lines.append) == ("latest-profile", None) and len(lines) == 1


def test_run_all_hands_every_argument_to_both_dispatches(monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "run_calculation_dispatch", lambda **kw: seen.update(calc=kw))
    monkeypatch.setattr(cli, "run_plotting_dispatch", lambda **kw: seen.update(plot=kw))
    options = cli.ReportOptions()
    cli.run_all_dispatch(["ds"], "user.ini", "internal.ini", sub_list=["01"], calc_n_jobs=2, plot_njobs=5,
                         derivatives_output="out", dataset_njobs={"ds": 1}, dataset_subs={"ds": ["02"]},
                         global_config_file_path="all.ini", config_per_dataset={"ds": "one.ini"},
                         analysis_mode="latest-profile", analysis_id="p", existing_config_policy="stop",
                         processed_subjects_policy="rerun", interactive_prompts=True, keep_temp_on_error=True,
                         subject_report=True, dataset_report=True, multi_dataset_report=True, all_reports=False,
                         build_dataset_reports=False, memory_guard=False, mem_fraction=0.5, mem_reserve_gb=1.0,
                         assume_expansion=2.0, logger=print, output_layout="literal", output_format="meegqc",
                         report_options=options)
    assert seen["calc"] == dict(
        dataset_paths=["ds"], config_file_path="user.ini", internal_config_file_path="internal.ini", sub_list=["01"],
        n_jobs=2, derivatives_output="out", output_layout="literal", dataset_njobs={"ds": 1},
        dataset_subs={"ds": ["02"]}, global_config_file_path="all.ini", config_per_dataset={"ds": "one.ini"},
        analysis_mode="latest-profile", analysis_id="p", existing_config_policy="stop",
        processed_subjects_policy="rerun", interactive_prompts=True, keep_temp_on_error=True, memory_guard=False,
        mem_fraction=0.5, mem_reserve_gb=1.0, assume_expansion=2.0, logger=print, output_format="meegqc")
    assert seen["plot"] == dict(
        dataset_paths=["ds"], derivatives_output="out", output_layout="literal", njobs=5, subject_report=True,
        dataset_report=True, multi_dataset_report=True, all_reports=False, build_dataset_reports=False,
        analysis_mode="latest-profile", analysis_id="p", logger=print, report_options=options)


def test_the_gqi_dispatch_reads_every_settings_file_first_then_computes_each_dataset(monkeypatch, tmp_path):
    from meg_qc.calculation import settings_reading
    from meg_qc.calculation.metrics import summary_report_GQI
    read, computed = [], []
    monkeypatch.setattr(settings_reading, "_read_settings", lambda path: read.append(path))
    monkeypatch.setattr(summary_report_GQI, "generate_gqi_summary",
                        lambda analysis, cfg: computed.append((analysis.dataset.name, cfg)))
    lines = []
    for name in ("ds1", "ds2"):
        (tmp_path / name).mkdir()
    cli.run_gqi_dispatch([str(tmp_path / "ds1"), str(tmp_path / "ds2")], "default.ini",
                         config_per_dataset={str(tmp_path / "ds2"): "two.ini"}, logger=lines.append)
    assert read == ["default.ini", "two.ini"] and computed == [("ds1", "default.ini"), ("ds2", "two.ini")]
    assert lines[0] == (f"[GQI] Dataset 1/2 started: {tmp_path / 'ds1'} (config=default.ini, "
                        "analysis_id=none, non-profile)")
    assert lines[1].startswith("[GQI] Dataset 1/2 finished in ") and lines[1].endswith(f": {tmp_path / 'ds1'}")
    assert lines[-1].startswith("[GQI] All datasets finished: ") and len(lines) == 5
    logs = sorted((tmp_path / "ds1" / "derivatives" / "MEEGqc" / "logs").glob("*_gqi*"))
    assert [p.name.split("_", 2)[-1] for p in logs] == ["gqi.log", "gqi_timings.tsv"]


@pytest.mark.parametrize("raised, status, said", [
    ("SwapFailed", 1, "___MEGqc___: The conversion stopped: in the way"),
    ("OSError", 1, "___MEGqc___: The conversion stopped (OSError: in the way); nothing was put in place."),
])
def test_a_conversion_that_stops_says_why(monkeypatch, capsys, raised, status, said):
    from meg_qc.outputs import convert

    def stopped(*_args, **_kwargs):
        raise getattr(convert, raised, OSError)("in the way")
    monkeypatch.setattr(convert, "convert", stopped)
    assert cli.run_convert_layout(["folder", "--to", "bids"]) == status
    assert capsys.readouterr().out.strip() == said


def test_a_refused_conversion_exits_2_and_a_done_one_with_its_status(monkeypatch, capsys):
    from meg_qc.outputs import convert
    seen = {}

    def refused(*_args, **_kwargs):
        raise convert.Refused("mixed layouts")
    monkeypatch.setattr(convert, "convert", refused)
    monkeypatch.setattr(sys, "argv", ["meegqc-convert-layout"])
    with pytest.raises(SystemExit) as stop:
        cli.run_convert_layout(["folder", "--to", "meegqc"])
    assert stop.value.code == 2 and "meegqc-convert-layout: error: mixed layouts" in capsys.readouterr().err
    monkeypatch.setattr(convert, "convert", lambda folder, to, **kw: seen.update(folder=folder, to=to, **kw)
                        or SimpleNamespace(status=0))
    assert cli.run_convert_layout(["f", "--to", "bids", "--in-place", "--dry-run"]) == 0
    assert seen == {"folder": "f", "to": "bids", "output": None, "in_place": True, "dry_run": True}


def test_the_report_builders_get_the_runs_arguments(monkeypatch, tmp_path):
    from meg_qc.report import build, dataset_build, multi_build
    seen = []
    monkeypatch.setattr(build, "make_subject_reports", lambda ds, **kw: seen.append(("subject", ds, kw)) or ["u"])
    monkeypatch.setattr(dataset_build, "make_dataset_reports", lambda ds, **kw: seen.append(("dataset", ds, kw)))
    monkeypatch.setattr(multi_build, "make_multi_dataset_reports",
                        lambda dss, **kw: seen.append(("multi", tuple(dss), kw)))
    timed = []
    monkeypatch.setattr(reports, "end_log_with_timings", lambda *a, **kw: timed.append(dict(kw, units=a[2])))
    monkeypatch.setattr(reports, "write_description", lambda *a: None)
    roots = {}
    for name in ("a", "b"):
        root = tmp_path / name / "MEEGqc"
        roots[name] = cli.Analysis(root=root, source=root, dataset=tmp_path / name)
    options = cli.ReportOptions()
    lines = []
    run = reports.ReportRun(["a", "b"], roots, {"a": "out/a", "b": None}, cli.Run(5, noun="step"), 0,
                            "reuse-profile", "p", "literal", options, "r.html", 2, "t.tsv", lines.append)
    common = dict(analysis_mode="reuse-profile", analysis_id="p", output_layout="literal", report_options=options)
    reports.subject_reports(run)
    reports.dataset_reports(run)
    reports.multi_report(run, False)
    assert seen == [
        ("subject", "a", dict(n_jobs=0, derivatives_base="out/a", **common)),
        ("subject", "b", dict(n_jobs=0, derivatives_base=None, **common)),
        ("dataset", "a", dict(n_jobs=0, output_report_path="r.html", attempt=2, input_tsv="t.tsv",
                              derivatives_base="out/a", **common)),
        ("dataset", "b", dict(n_jobs=0, output_report_path="r.html", attempt=2, input_tsv="t.tsv",
                              derivatives_base=None, **common)),
        ("multi", ("a", "b"), dict(derivatives_bases=["out/a", None], output_report_path="r.html", n_jobs=0,
                                   attempt=2, build_missing=False, logger=lines.append, **common))]
    assert lines == ["Running the subject reports for dataset: a", "Running the subject reports for dataset: b",
                     "Running the dataset report for dataset: a", "Running the dataset report for dataset: b",
                     "Running the multi-dataset report..."]
    assert [(t["units"], t["workers"]) for t in timed] == [(["u"], os.cpu_count())] * 2 + [([], None)] * 3
    assert [(t["name"], t["level"], t["unit"], t["made"], t["part"]) for t in timed] == [
        ("a", "dataset", "report", None, "Subject reports, a"), ("b", "dataset", "report", None, "Subject reports, b"),
        ("a", "dataset", "report", "1 report", "Dataset report, a"),
        ("b", "dataset", "report", "1 report", "Dataset report, b"),
        ("a, b", "datasets", "report", "1 report", "Multi-dataset report")]


def test_get_config_says_where_it_copies_from_and_to(monkeypatch, tmp_path, capsys):
    from meg_qc.plugins import registry
    monkeypatch.setattr(sys, "argv", ["get-meegqc-config", "--target_directory", str(tmp_path)])
    monkeypatch.setattr(registry, "plugins", lambda: [])
    cli.get_config()
    source = os.path.join(D.installation_dir(), "settings", "settings.ini")
    assert capsys.readouterr().out.splitlines() == [
        f"Destination directory for config: {tmp_path / 'settings.ini'}",
        f"MEEGqc installation directory: {D.installation_dir()}",
        f"Source of default config file: {source}",
        f"The config file has been copied to {tmp_path / 'settings.ini'}"]


def test_summarize_says_each_analysis_s_counts(monkeypatch, tmp_path, capsys):
    from meg_qc import summaries
    from meg_qc.outputs.folders import Analysis
    root = tmp_path / "MEEGqc"
    (root / "calculation").mkdir(parents=True)
    analysis = Analysis(root=root, source=root, dataset=tmp_path)
    done = summaries.Summarized(analysis, recordings=("a", "b"), datasets=(("meg", "no dataset summaries yet"),),
                                files=(Path("x"), Path("y"), Path("z")))
    asked = []
    monkeypatch.setattr(summaries, "summarize", lambda analysis, rebuild: asked.append(rebuild) or done)
    assert cli.run_summarize([str(root), "--rebuild"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert asked == [True]
    assert out[0].startswith(f"___MEGqc___: {root}: 2 recording(s) summarized, 3 file(s) written in ")
    assert out[1] == "___MEGqc___:   dataset summaries (meg) written: no dataset summaries yet."
    assert out[-1].startswith("___MEGqc___: Summaries finished in ") and len(out) == 3


def test_a_run_that_would_mix_layouts_stops_with_its_sentence(capsys):
    parser = argparse.ArgumentParser(prog="run-meegqc")

    def mixed(**kwargs):
        raise cli.MixedLayouts(f"folder holds the other layout ({kwargs['x']})")
    with pytest.raises(SystemExit) as stop:
        cli._refused_by_layout(parser, mixed, x=1)
    assert stop.value.code == 2
    assert capsys.readouterr().err == "run-meegqc: error: folder holds the other layout (1)\n"
    assert cli._refused_by_layout(parser, lambda **kw: kw, y=2) == {"y": 2}


@pytest.mark.parametrize("command, function", [("run-megqc", "run_megqc"), ("run-megqc-plotting", "get_plots"),
                                                ("get-megqc-config", "get_config"),
                                                ("globalqualityindex", "run_gqi")])
def test_a_command_started_without_a_name_is_named_by_its_family(monkeypatch, capsys, command, function):
    monkeypatch.setattr(sys, "argv", [""])
    with pytest.raises(SystemExit):
        getattr(cli, function)()
    assert capsys.readouterr().err.splitlines()[-1].startswith(f"{command}: error: the following arguments are "
                                                               "required: ")


def test_the_memory_guard_of_a_namespace_without_its_arguments_and_with_them_all():
    from meg_qc.calculation.resource_budget import DEFAULT_GUARD_LEVEL, level_values
    fraction, reserve, expansion = level_values(DEFAULT_GUARD_LEVEL)
    assert P.memory_guard_kwargs(argparse.Namespace()) == {
        "memory_guard": True, "mem_fraction": fraction, "mem_reserve_gb": reserve, "assume_expansion": expansion}
    given = argparse.Namespace(memory_guard="off", mem_fraction=0.3, mem_reserve_gb=4.0, assume_expansion=6.0)
    assert P.memory_guard_kwargs(given) == {"memory_guard": False, "mem_fraction": 0.3, "mem_reserve_gb": 4.0,
                                            "assume_expansion": 6.0}


def test_the_calculation_request_holds_every_choice_of_the_command_line(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["run-meegqc", "--inputdata", "/d/ds", "--n_jobs", "3", "--derivatives_output",
                                      "/o", "--output_layout", "literal", "--output_format", "bids",
                                      "--existing_config_policy", "stop", "--processed_subjects_policy", "rerun",
                                      "--keep-temp-on-error", "--analysis_mode", "latest-profile"])
    seen = {}
    monkeypatch.setattr(cli, "run_calculation_dispatch", lambda **kw: seen.update(kw) or [])
    cli.run_megqc()
    out = capsys.readouterr().out.splitlines()
    paths = D.default_config_paths(D.installation_dir())
    assert out[:3] == [f"MEEGqc installation directory: {D.installation_dir()}", "Datasets to process: ['/d/ds']",
                       f"Using package default config: {paths['user']}"]
    assert out[3] == "Running MEEGqc calculation with n_jobs=3"
    guard = seen.pop("memory_guard"), seen.pop("mem_fraction"), seen.pop("mem_reserve_gb"), seen.pop("assume_expansion")
    assert guard[0] is True
    assert seen == dict(dataset_paths=["/d/ds"], config_file_path=paths["user"],
                        internal_config_file_path=paths["internal"], sub_list="all", derivatives_output="/o",
                        output_layout="literal", dataset_subs=None, global_config_file_path=None,
                        config_per_dataset=None, analysis_mode="latest-profile", analysis_id=None,
                        existing_config_policy="stop", processed_subjects_policy="rerun", interactive_prompts=False,
                        keep_temp_on_error=True, logger=print, output_format="bids", n_jobs=3)


def test_run_all_from_the_command_line_hands_its_reports_and_jobs(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["run-meegqc", "--inputdata", "ds", "--n_jobs", "4", "--run-all",
                                      "--dataset-report", "--multi-dataset-report", "--no-dataset-reports"])
    seen = {}
    monkeypatch.setattr(cli, "run_all_dispatch", lambda **kw: seen.update(kw))
    cli.run_megqc()
    assert "Running MEEGqc calculation + plotting with n_jobs=4" in capsys.readouterr().out
    assert (seen["calc_n_jobs"], seen["plot_njobs"], seen["subject_report"], seen["dataset_report"],
            seen["multi_dataset_report"], seen["all_reports"], seen["build_dataset_reports"]) == (
        4, 4, False, True, True, False, False)


def test_the_plotting_command_hands_every_choice_to_its_dispatch(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run-meegqc-plotting", "--inputdata", "a", "b", "--derivatives_output", "/o",
                                      "--output_layout", "literal", "--output_report", "r.html", "--attempt", "2",
                                      "--input_tsv", "t.tsv", "--njobs", "3", "--analysis_mode", "reuse-profile",
                                      "--analysis_id", "p", "--subject-report"])
    seen = {}
    monkeypatch.setattr(cli, "run_plotting_dispatch", lambda **kw: seen.update(kw) or {"subject": True})
    assert cli.get_plots() is None
    options = seen.pop("report_options")
    assert isinstance(options, cli.ReportOptions)
    assert seen == dict(dataset_paths=["a", "b"], derivatives_output="/o", output_layout="literal",
                        output_report="r.html", attempt=2, input_tsv="t.tsv", njobs=3, subject_report=True,
                        dataset_report=False, multi_dataset_report=False, all_reports=False,
                        build_dataset_reports=True, analysis_mode="reuse-profile", analysis_id="p", logger=print)


def test_the_plotting_dispatch_hands_the_reports_its_choices(monkeypatch, tmp_path):
    roots = {}
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        root = tmp_path / name / "MEEGqc"
        roots[str(tmp_path / name)] = cli.Analysis(root=root, source=root, dataset=tmp_path / name)
    calls = []
    monkeypatch.setattr(cli, "reportable", lambda ds, outputs, layout, mode, aid, logger: (list(ds), roots))
    monkeypatch.setattr(reports, "check_request", lambda *a: calls.append(("check", a[2], a[3])))
    for level in ("subject_reports", "dataset_reports"):
        monkeypatch.setattr(reports, level, lambda run, level=level: calls.append((level, run)))
    monkeypatch.setattr(reports, "multi_report", lambda run, missing: calls.append(("multi", run, missing)))
    options = cli.ReportOptions()
    lines = []
    built = cli.run_plotting_dispatch([str(tmp_path / "a"), str(tmp_path / "b")], derivatives_output=str(tmp_path),
                                      output_report=str(tmp_path / "r.html"), attempt=3, input_tsv=None, njobs=2,
                                      multi_dataset_report=True, build_dataset_reports=True,
                                      analysis_mode="reuse-profile", analysis_id="p1", logger=lines.append,
                                      output_layout="literal", report_options=options)
    assert built == {"subject": False, "dataset": False, "multi": True}
    (check, (level, run, missing)) = calls[0], calls[1]
    assert check[1:] == (None, str(tmp_path / "r.html")) and level == "multi" and missing is True
    assert (run.datasets, run.njobs, run.analysis_mode, run.analysis_id, run.output_layout, run.report_options,
            run.output_report, run.attempt, run.input_tsv, run.logger) == (
        [str(tmp_path / "a"), str(tmp_path / "b")], 2, "reuse-profile", "p1", "literal", options,
        str(tmp_path / "r.html"), 3, None, lines.append)
    assert run.outputs == {str(tmp_path / "a"): str(tmp_path / "a"), str(tmp_path / "b"): str(tmp_path / "b")}
    assert run.roots is roots and run.run.expected == 1


def test_the_gqi_dispatch_writes_into_the_output_folder_given_and_names_it_in_its_log(monkeypatch, tmp_path):
    from meg_qc.calculation import settings_reading
    from meg_qc.calculation.metrics import summary_report_GQI
    monkeypatch.setattr(settings_reading, "_read_settings", lambda path: None)
    monkeypatch.setattr(summary_report_GQI, "generate_gqi_summary", lambda analysis, cfg: None)
    (tmp_path / "ds").mkdir()
    lines = []
    cli.run_gqi_dispatch(str(tmp_path / "ds"), "default.ini", derivatives_output=str(tmp_path / "out"),
                         output_layout="literal", analysis_mode="new-profile", analysis_id="p9", logger=lines.append)
    assert lines[0] == "[GQI] analysis_mode='new-profile' mapped to 'reuse-profile' for read-only GQI regeneration."
    (log,) = (tmp_path / "out" / "MEEGqc" / "profiles" / "p9" / "logs").glob("*_gqi.log")
    head = log.read_text(encoding="utf-8").splitlines()[:30]
    assert f"  Dataset: {tmp_path / 'ds'}" in head and "  Settings: default.ini" in head


# --------------------------------------------------------------------------- #
# What mutation testing found untested (Q2a)
# --------------------------------------------------------------------------- #
def test_get_config_names_every_plugin_with_settings(monkeypatch, tmp_path, capsys):
    from meg_qc.plugins import registry
    monkeypatch.setattr(sys, "argv", ["get-meegqc-config", "--target_directory", str(tmp_path)])
    monkeypatch.setattr(registry, "plugins", lambda: [SimpleNamespace(settings_section="A", label="a"),
                                                       SimpleNamespace(settings_section="B", label="b")])
    monkeypatch.setattr(registry, "with_plugin_sections", lambda text: text)
    cli.get_config()
    assert "Including the settings of installed plugins: [A] (a), [B] (b)" in capsys.readouterr().out.splitlines()


@pytest.mark.parametrize("function, argv, command", [
    ("run_summarize", [], "meegqc-summarize"), ("run_convert_layout", ["folder"], "meegqc-convert-layout")])
def test_the_summarize_and_convert_commands_are_named_by_their_family(monkeypatch, capsys, function, argv, command):
    monkeypatch.setattr(sys, "argv", [""])
    with pytest.raises(SystemExit):
        getattr(cli, function)(argv)
    assert capsys.readouterr().err.splitlines()[-1].startswith(f"{command}: error: ")


def test_summarize_goes_on_after_a_folder_without_a_calculation(monkeypatch, tmp_path, capsys):
    from meg_qc import summaries
    from meg_qc.outputs.folders import Analysis
    root = tmp_path / "MEEGqc"
    (root / "calculation").mkdir(parents=True)
    seen = []

    def summarized(analysis, rebuild):
        seen.append(analysis.root)
        return summaries.Summarized(analysis, datasets=(("eeg", "rebuild asked for"),))
    monkeypatch.setattr(summaries, "summarize", summarized)
    assert cli.run_summarize([str(tmp_path / "nothing"), str(root)]) == 1
    out = capsys.readouterr().out.splitlines()
    assert seen == [root] and out[0].endswith("holds no MEEGqc calculation: nothing to summarize.")
    assert re.fullmatch(r"___MEGqc___: .*: 0 recording\(s\) summarized, 0 file\(s\) written in \d+(\.\d)? s\.", out[1])
    assert "___MEGqc___:   every summary was up to date." not in out
    assert re.fullmatch(r"___MEGqc___: Summaries finished in \d+(\.\d)? s\.", out[-1])
    done = summaries.Summarized(Analysis(root=root, source=root, dataset=tmp_path))
    monkeypatch.setattr(summaries, "summarize", lambda analysis, rebuild: done)
    assert cli._summarized(done.analysis, False) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "___MEGqc___:   every summary was up to date."
    cli._say_absent((("rec-1", ("digitization",)),))
    assert capsys.readouterr().out.splitlines() == [
        "___MEGqc___:   1 recording(s) have no digitization, e.g. rec-1: computed by an earlier MEEGqc, so their "
        "summaries hold none (compute them again to have it)."]


def test_the_calculation_and_the_gqi_refuse_a_reuse_without_an_id_and_a_mixed_layout(monkeypatch, capsys):
    for argv, function in ((["run-meegqc", "--inputdata", "ds", "--analysis_mode", "reuse-profile"], "run_megqc"),
                           (["globalqualityindex", "--inputdata", "ds", "--analysis_mode", "reuse-profile"],
                            "run_gqi")):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as stop:
            getattr(cli, function)()
        assert stop.value.code == 2
        assert "analysis_mode='reuse-profile' requires --analysis_id." in capsys.readouterr().err

    def mixed(**_kwargs):
        raise cli.MixedLayouts("the folder holds the other layout")
    for argv, name, function in ((["run-meegqc", "--inputdata", "ds"], "run_calculation_dispatch", "run_megqc"),
                                 (["globalqualityindex", "--inputdata", "ds"], "run_gqi_dispatch", "run_gqi")):
        monkeypatch.setattr(sys, "argv", argv)
        monkeypatch.setattr(cli, name, mixed)
        with pytest.raises(SystemExit) as stop:
            getattr(cli, function)()
        assert stop.value.code == 2
        assert capsys.readouterr().err == f"{argv[0]}: error: the folder holds the other layout\n"


def test_the_calculation_s_help_names_the_plotting_command_of_its_family(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["run-megqc", "--help"])
    with pytest.raises(SystemExit):
        cli.run_megqc()
    assert "run-megqc-plotting --all-reports" in " ".join(capsys.readouterr().out.split())


def test_a_conversion_is_written_where_asked(monkeypatch):
    from meg_qc.outputs import convert
    seen = {}
    monkeypatch.setattr(convert, "convert", lambda folder, to, **kw: seen.update(kw) or SimpleNamespace(status=1))
    assert cli.run_convert_layout(["f", "--to", "bids", "--output", "/elsewhere"]) == 1
    assert seen == {"output": "/elsewhere", "in_place": False, "dry_run": False}


def test_an_entry_s_value_may_hold_the_separator():
    assert D.parse_config_per_dataset_entries(["/d/a::b::c.ini"]) == {"/d/a": "b::c.ini"}


def test_the_plotting_dispatch_hands_its_table_and_builds_missing_reports_only_when_asked(monkeypatch, tmp_path):
    roots = {}
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        roots[str(tmp_path / name)] = cli.Analysis(root=tmp_path / name, source=tmp_path / name,
                                                   dataset=tmp_path / name)
    calls = []
    monkeypatch.setattr(cli, "reportable", lambda ds, outputs, layout, mode, aid, logger: (list(ds), roots))
    monkeypatch.setattr(reports, "check_request", lambda *a: calls.append(("check", a[2])))
    monkeypatch.setattr(reports, "multi_report", lambda run, missing: calls.append(("multi", run.input_tsv, missing)))
    for build in (True, False):
        cli.run_plotting_dispatch(list(roots), input_tsv="t.tsv", multi_dataset_report=True,
                                  build_dataset_reports=build, logger=lambda line: None)
    assert calls == [("check", "t.tsv"), ("multi", "t.tsv", True), ("check", "t.tsv"), ("multi", "t.tsv", False)]


def test_a_subject_reports_run_with_one_worker_says_one(monkeypatch, tmp_path):
    from meg_qc.report import build
    monkeypatch.setattr(build, "make_subject_reports", lambda ds, **kw: [])
    timed, rooted = [], []
    monkeypatch.setattr(reports, "end_log_with_timings", lambda root, *a, **kw: timed.append(kw["workers"]) or
                        rooted.append(root))
    monkeypatch.setattr(reports, "write_description", lambda *a: None)
    roots = {n: cli.Analysis(root=tmp_path / n, source=tmp_path / n, dataset=tmp_path / n) for n in ("a", "b")}
    run = reports.ReportRun(["a", "b"], roots, {"a": None, "b": None}, cli.Run(3), 1, "non-profile", None, "bids",
                            cli.ReportOptions(), None, None, None, lambda line: None)
    reports.subject_reports(run)
    from meg_qc.report import multi_build
    monkeypatch.setattr(multi_build, "make_multi_dataset_reports", lambda dss, **kw: None)
    reports.multi_report(run, True)
    assert timed[:2] == [1, 1] and rooted == [roots["a"], roots["b"], roots["a"]]


def test_the_gqi_dispatch_says_why_it_refuses_old_outputs(tmp_path):
    (tmp_path / "ds" / "derivatives" / "Meg_QC").mkdir(parents=True)
    lines = []
    with pytest.raises(D.LegacyOutputs):
        cli.run_gqi_dispatch(str(tmp_path / "ds"), "default.ini", logger=lines.append)
    assert lines and lines[0].startswith("___MEGqc___: ") and "--to meegqc --in-place" in lines[-1]
