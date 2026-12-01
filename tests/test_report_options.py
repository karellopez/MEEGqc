"""M3.1e: the report options, defined once (meg_qc.plotting.report_options),
read by both commands that build reports and handed by the plotting dispatch
to every report builder."""
from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys

import pytest

import meg_qc.test as cli
from meg_qc.plotting.report_options import OPTIONS, ReportOptions, add_report_options, report_options_from

ALL_FLAGS = [option.flag for option in OPTIONS]
BUILDERS = ("meg_qc_plots.make_plots_meg_qc", "meg_qc_dataset_plots.make_dataset_plots_meg_qc",
            "meg_qc_multi_dataset_plots.make_multi_dataset_plots_meg_qc",
            "meg_qc_dataset_qc_plots.make_dataset_qc_plots_meg_qc",
            "meg_qc_dataset_qc_plots.make_dataset_qc_plots_multi_meg_qc")


def test_every_option_has_a_flag_a_help_text_and_what_the_gui_shows():
    fields = [f.name for f in dataclasses.fields(ReportOptions)]
    assert [option.name for option in OPTIONS] == fields, "one entry per option, in the dataclass's order"
    assert len(set(ALL_FLAGS)) == len(ALL_FLAGS)
    for option in OPTIONS:
        assert re.fullmatch(r"--[a-z]+(-[a-z]+)+", option.flag), option.flag
        # One plain sentence: what changes in the report, and that nothing is lost.
        assert option.help.endswith(".") and option.help.count(". ") == 0, option.help
        assert option.label and option.label[0].isupper() and not option.label.endswith("."), option.label
        assert option.tooltip.endswith("."), option.tooltip
        assert option.help.endswith("so the reports are smaller and nothing is lost."), option.help
        assert "nothing is lost" in option.tooltip, option.tooltip


def test_the_defaults_are_the_reports_without_any_option():
    options = ReportOptions()
    assert all(getattr(options, f.name) is False for f in dataclasses.fields(ReportOptions))
    with pytest.raises(dataclasses.FrozenInstanceError):
        options.values_once = True


@pytest.mark.parametrize("option", OPTIONS, ids=[o.name for o in OPTIONS])
def test_each_flag_turns_its_option_on_and_only_it(option):
    parser = argparse.ArgumentParser()
    add_report_options(parser)
    assert report_options_from(parser.parse_args([])) == ReportOptions()
    assert report_options_from(parser.parse_args([option.flag])) == ReportOptions(**{option.name: True})
    both = report_options_from(parser.parse_args(ALL_FLAGS))
    assert both == ReportOptions(**{o.name: True for o in OPTIONS})


def _plotting_command(monkeypatch, flags):
    seen = {}
    monkeypatch.setattr(cli, "run_plotting_dispatch", lambda **kw: seen.update(kw))
    monkeypatch.setattr(sys, "argv", ["run-meegqc-plotting", "--inputdata", "/data/ds", "--all", *flags])
    cli.get_plots()
    return seen["report_options"]


def _calculation_command(monkeypatch, flags):
    seen = {}
    monkeypatch.setattr(cli, "run_all_dispatch", lambda **kw: seen.update(kw))
    monkeypatch.setattr(sys, "argv", ["run-meegqc", "--inputdata", "/data/ds", "--run-all", *flags])
    cli.run_megqc()
    return seen["report_options"]


@pytest.mark.parametrize("command", [_plotting_command, _calculation_command], ids=["plotting", "--run-all"])
def test_both_commands_accept_every_flag(monkeypatch, command):
    assert command(monkeypatch, []) == ReportOptions()
    for option in OPTIONS:
        assert command(monkeypatch, [option.flag]) == ReportOptions(**{option.name: True})
    assert command(monkeypatch, ALL_FLAGS) == ReportOptions(**{o.name: True for o in OPTIONS})


@pytest.mark.parametrize("entry", ["get_plots", "run_megqc"])
def test_both_commands_list_the_options_in_their_help(monkeypatch, capsys, entry):
    monkeypatch.setattr(sys, "argv", ["prog", "--help"])
    with pytest.raises(SystemExit):
        getattr(cli, entry)()
    text = capsys.readouterr().out
    assert "report options" in text
    for option in OPTIONS:
        assert option.flag in text
        assert " ".join(option.help.split()[:6]) in " ".join(text.split()), option.flag


def test_run_all_hands_the_options_to_the_plotting_dispatch(monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "run_calculation_dispatch", lambda **kw: None)
    monkeypatch.setattr(cli, "run_plotting_dispatch", lambda **kw: seen.update(kw))
    options = ReportOptions(stimulus_events=True)
    cli.run_all_dispatch(["/d"], "c.ini", "i.ini", report_options=options, logger=lambda *_: None)
    assert seen["report_options"] is options
    cli.run_all_dispatch(["/d"], "c.ini", "i.ini", logger=lambda *_: None)
    assert seen["report_options"] == ReportOptions()


def _calculated(root, name):
    ds = root / name
    (ds / "sub-01" / "meg").mkdir(parents=True)
    (ds / "dataset_description.json").write_text(json.dumps({"Name": name, "BIDSVersion": "1.9.0"}))
    calc = ds / "derivatives" / "MEEGqc" / "calculation" / "sub-01" / "meg"
    calc.mkdir(parents=True)
    (calc / "sub-01_task-rest_desc-STDs_meg.tsv").write_text("x\n1\n")
    return ds


@pytest.mark.parametrize("given", [None, ReportOptions(values_once=True),
                                   ReportOptions(stimulus_events=True, values_once=True)],
                         ids=["the GUI's call (nothing new)", "one option", "both"])
def test_the_dispatch_hands_the_options_to_every_report_builder(tmp_path, monkeypatch, given):
    received = {}
    for name in BUILDERS:
        def builder(*args, _name=name, **kwargs):
            received[_name] = kwargs.get("report_options")
        monkeypatch.setattr(f"meg_qc.plotting.{name}", builder)
    first, second = _calculated(tmp_path, "ds_a"), _calculated(tmp_path, "ds_b")
    if given is None:
        # As the GUI calls it: positional arguments, nothing about the options.
        cli.run_plotting_dispatch([str(first), str(second)], None, None, None, None, 1, True, True, True, True,
                                  True, False, False, False, "non-profile", None, logger=lambda *_: None)
    else:
        cli.run_plotting_dispatch([str(first), str(second)], all_modes=True, report_options=given,
                                  logger=lambda *_: None)
    assert set(received) == set(BUILDERS)
    assert all(options == (given or ReportOptions()) for options in received.values()), received
