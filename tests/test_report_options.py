"""M3.1e, M3.1f, M3.1g: the report options, defined once (meg_qc.plotting.report_options),
read by both commands that build reports and handed by the plotting dispatch
to every report builder; the sections a report can leave out, the presets,
and what a page built with options says (meg_qc.plotting.page_sections)."""
from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys

import pytest

import meg_qc.test as cli
from meg_qc.plotting.report_flags import add_report_options, given, report_options_from
from meg_qc.plotting.report_options import ENVELOPE_BINS, OPTIONS, PRESETS, SECTION_KEYS, SECTIONS, ReportOptions

ALL_FLAGS = [option.flag for option in OPTIONS]
#: Each option given on the command line, and the value it then has.
ON = {"stimulus_events": ([ "--stimulus-as-events"], True), "values_once": (["--store-values-once"], True),
      "sections": (["--sections", "psd,STD"], frozenset({"psd", "std"})), "split_output": (["--split-output"], True),
      "trace_envelope": (["--trace-envelope"], True), "heatmap_float32": (["--float32-heatmaps"], True),
      "tabs_side_by_side": (["--build-tabs-side-by-side"], True)}
ALL_ON_ARGS = [arg for args, _value in ON.values() for arg in args]
ALL_ON = ReportOptions(**{name: value for name, (_args, value) in ON.items()})
BUILDERS = ("meg_qc_plots.make_plots_meg_qc", "meg_qc_dataset_plots.make_dataset_plots_meg_qc",
            "meg_qc_multi_dataset_plots.make_multi_dataset_plots_meg_qc",
            "meg_qc_dataset_qc_plots.make_dataset_qc_plots_meg_qc",
            "meg_qc_dataset_qc_plots.make_dataset_qc_plots_multi_meg_qc")


def test_every_option_has_a_flag_a_help_text_and_what_the_gui_shows():
    fields = [f.name for f in dataclasses.fields(ReportOptions)]
    assert [option.name for option in OPTIONS] == fields, "one entry per option, in the dataclass's order"
    assert len(set(ALL_FLAGS)) == len(ALL_FLAGS)
    assert set(ON) == set(fields), "every option is tested on"
    for option in OPTIONS:
        assert re.fullmatch(r"--[a-z][a-z0-9]*(-[a-z0-9]+)*", option.flag), option.flag
        # One plain sentence: what changes in the report and, losing nothing, that nothing is lost.
        assert option.help.endswith(".") and option.help.count(". ") == 0, option.help
        assert option.label and option.label[0].isupper() and not option.label.endswith("."), option.label
        assert option.tooltip.endswith("."), option.tooltip
        assert ("nothing is lost." in option.help) == option.lossless, option.help
        assert ("nothing is lost" in option.tooltip) == option.lossless, option.tooltip
        assert bool(option.metavar) == (type(getattr(ReportOptions(), option.name)) is not bool), option.name
    sections = next(option for option in OPTIONS if option.name == "sections")
    assert not sections.lossless and "names the sections it leaves out" in sections.help
    assert all(key in sections.help for key in SECTION_KEYS)


def test_the_lossy_options_say_what_is_lost_and_what_a_page_built_with_them_changed():
    """M3.1g: the envelope and the 32-bit heatmaps lose something, and say what in their help, label and
    tooltip; each has the sentence a page built with it says (from the definition), with its count."""
    by_name = {option.name: option for option in OPTIONS}
    envelope, float32 = by_name["trace_envelope"], by_name["heatmap_float32"]
    assert ENVELOPE_BINS == 2000
    assert envelope.flag == "--trace-envelope" and float32.flag == "--float32-heatmaps"
    for option in (envelope, float32):
        assert not option.lossless and not option.metavar
        for text in (option.help, option.tooltip, option.note):
            assert "nothing is lost" not in text and "lose nothing" not in text
        assert "{count}" in option.note and option.flag in option.note
        assert option.note.format(count=7).count("(7 in this report)") == 1
    for text in (envelope.help, envelope.tooltip):
        assert "zooming in shows" in text and "not every sample" in text and "4,000" in text and "2,000" in text
    assert "zooming in does not show every sample" in envelope.note
    assert "Long traces" in envelope.label and "envelope" in envelope.label
    for text in (float32.help, float32.tooltip):
        assert "32-bit floats" in text and "about 7 significant digits" in text
    assert "32-bit" in float32.label and "about 7 significant digits" in float32.note
    # Only the options that lose something by changing values have a sentence of their own.
    assert {option.name for option in OPTIONS if option.note} == {"trace_envelope", "heatmap_float32"}


def test_the_compact_preset_turns_on_every_option_that_makes_reports_smaller_without_leaving_a_section_out():
    """M3.1g: --compact is data in the definition, read by report_flags: it sets its fields; each stays a flag of
    its own (given with the preset, no error); a page lists the fields, not the preset."""
    (compact,) = PRESETS
    assert compact.name == "compact" and compact.flag == "--compact" and compact.label == "Compact"
    assert compact.fields == ("stimulus_events", "values_once", "trace_envelope", "heatmap_float32")
    by_name = {option.name: option for option in OPTIONS}
    assert all(type(getattr(ReportOptions(), name)) is bool for name in compact.fields)
    assert "sections" not in compact.fields and "split_output" not in compact.fields
    for name in compact.fields:
        assert by_name[name].flag in compact.help, name
    assert compact.help.endswith(".") and compact.help.count(". ") == 0 and "nothing is lost" not in compact.help
    assert compact.tooltip.endswith(".") and "nothing is lost" not in compact.tooltip
    assert "envelope" in compact.help and "7 significant digits" in compact.help
    parser = argparse.ArgumentParser()
    add_report_options(parser)
    on = ReportOptions(**dict.fromkeys(compact.fields, True))
    assert report_options_from(parser.parse_args(["--compact"])) == on
    assert report_options_from(parser.parse_args(["--compact", "--trace-envelope", "--store-values-once"])) == on
    assert report_options_from(parser.parse_args(["--compact", "--split-output", "--sections", "psd"])) == (
        dataclasses.replace(on, split_output=True, sections=frozenset({"psd"})))
    # Each of its options is still its own flag.
    assert report_options_from(parser.parse_args(["--float32-heatmaps"])) == ReportOptions(heatmap_float32=True)
    assert given(report_options_from(parser.parse_args(["--compact"]))) == (
        "--stimulus-as-events --store-values-once --trace-envelope --float32-heatmaps")


def test_the_defaults_are_the_reports_without_any_option():
    options = ReportOptions()
    assert all(getattr(options, f.name) is False for f in dataclasses.fields(ReportOptions) if f.name != "sections")
    assert options.sections == frozenset(SECTION_KEYS)
    with pytest.raises(dataclasses.FrozenInstanceError):
        options.values_once = True
    with pytest.raises(dataclasses.FrozenInstanceError):
        options.sections = frozenset({"psd"})
    assert hash(ALL_ON) == hash(ReportOptions(**{name: value for name, (_a, value) in ON.items()}))
    assert len({ReportOptions(), ALL_ON, ReportOptions(sections=frozenset({"psd"}))}) == 3


@pytest.mark.parametrize("option", OPTIONS, ids=[o.name for o in OPTIONS])
def test_each_flag_turns_its_option_on_and_only_it(option):
    parser = argparse.ArgumentParser()
    add_report_options(parser)
    args, value = ON[option.name]
    assert report_options_from(parser.parse_args([])) == ReportOptions()
    assert report_options_from(parser.parse_args(args)) == ReportOptions(**{option.name: value})
    assert report_options_from(parser.parse_args(ALL_ON_ARGS)) == ALL_ON


def test_the_sections_are_one_vocabulary_of_metric_families():
    assert len(set(SECTION_KEYS)) == len(SECTIONS) and all(re.fullmatch(r"[a-z]+", k) for k in SECTION_KEYS)
    assert all(label and tooltip.endswith(".") for _key, label, tooltip in SECTIONS)
    from meg_qc.plotting import meg_qc_dataset_plots, meg_qc_dataset_qc_plots, meg_qc_plots
    kinds = {"subject": meg_qc_plots.SECTION_OF, "dataset QA": meg_qc_dataset_plots.SECTION_OF,
             "QC": meg_qc_dataset_qc_plots.SECTION_OF}
    for name, section_of in kinds.items():
        assert set(section_of.values()) <= set(SECTION_KEYS), name
    # Every family is some report's; the subject report draws them all, every one of its metric tabs mapped.
    assert set(meg_qc_plots.SECTION_OF.values()) == set(SECTION_KEYS)
    assert set(meg_qc_plots.METRIC_ORDER) <= set(meg_qc_plots.SECTION_OF)
    assert set(meg_qc_dataset_qc_plots.METRIC_ORDER) - set(meg_qc_dataset_qc_plots.SECTION_OF) == {"GQI"}


@pytest.mark.parametrize("text, keys", [("psd", {"psd"}), (" PSD , std,", {"psd", "std"}),
                                         ("std,ptp,psd,ecg,eog,muscle,head,stimulus", set(SECTION_KEYS))])
def test_the_sections_flag_reads_keys_separated_by_commas(text, keys):
    parser = argparse.ArgumentParser()
    add_report_options(parser)
    assert report_options_from(parser.parse_args(["--sections", text])).sections == frozenset(keys)


@pytest.mark.parametrize("text", ["psd,spectra", "", " , "])
def test_a_section_that_is_none_is_an_error_naming_every_key(capsys, text):
    parser = argparse.ArgumentParser(prog="prog")
    add_report_options(parser)
    with pytest.raises(SystemExit) as exit_:
        parser.parse_args(["--sections", text])
    assert exit_.value.code == 2
    err = capsys.readouterr().err
    assert "--sections" in err and ("spectra" in err or "no report section" in err)
    assert "the sections are " + ", ".join(SECTION_KEYS) in err


def test_the_options_a_page_was_built_with_are_listed_from_the_definition(monkeypatch):
    assert given(ReportOptions()) == ""
    assert given(ALL_ON) == ("--stimulus-as-events --store-values-once --sections std,psd --split-output "
                             "--trace-envelope --float32-heatmaps")
    assert given(ReportOptions(split_output=True)) == "--split-output"
    # 3.1h: an option that changes how a report is built, not the report, is not listed: its page is the page.
    assert given(ReportOptions(tabs_side_by_side=True)) == ""
    assert [option.name for option in OPTIONS if not option.on_page] == ["tabs_side_by_side"]
    # A later option is listed from its entry in OPTIONS alone.
    from meg_qc.plotting import report_flags as F
    later = dataclasses.replace(F.OPTIONS[1], name="values_once", flag="--a-later-option")
    monkeypatch.setattr(F, "OPTIONS", (F.OPTIONS[0], later) + F.OPTIONS[2:])
    assert F.given(ReportOptions(values_once=True)) == "--a-later-option"


def test_a_page_built_with_options_says_so_and_names_the_sections_it_leaves_out():
    from meg_qc.plotting.page_sections import note_html
    assert note_html(ReportOptions(), SECTION_KEYS) == ""
    note = note_html(ReportOptions(sections=frozenset({"psd", "std"})), ("std", "ptp", "psd", "ecg"))
    assert note == ("<p><strong>Sections left out:</strong> this report leaves out PtP and ECG because it was "
                    "built with --sections std,psd; what it leaves out says nothing about the data.</p>"
                    "<p><strong>Report options:</strong> --sections std,psd</p>")
    # Sections this kind of report does not have are not named; the options are listed all the same.
    assert note_html(ReportOptions(sections=frozenset({"std", "head"})), ("std",)) == (
        "<p><strong>Report options:</strong> --sections std,head</p>")
    assert note_html(ReportOptions(split_output=True), SECTION_KEYS) == (
        "<p><strong>Report options:</strong> --split-output</p>")
    assert note_html(ReportOptions(tabs_side_by_side=True), SECTION_KEYS) == "", "the page as without it"
    assert note_html(ReportOptions(tabs_side_by_side=True, split_output=True), SECTION_KEYS) == (
        "<p><strong>Report options:</strong> --split-output</p>")


def test_the_page_builds_the_sections_it_was_started_with():
    from meg_qc.plotting import page_sections
    section_of = {"STD": "std", "PSD": "psd"}
    items = [("STD", 1), ("GQI", 2), ("PSD", 3)]
    page_sections.start({"psd"})
    try:
        assert page_sections.builds("psd") and page_sections.builds(None) and not page_sections.builds("std")
        assert page_sections.kept(items, section_of) == [("GQI", 2), ("PSD", 3)]
        assert page_sections.kept(enumerate(items), section_of, lambda item: item[1][0]) == [(1, ("GQI", 2)),
                                                                                               (2, ("PSD", 3))]
    finally:
        page_sections.start()
    assert page_sections.kept(items, section_of) == items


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
        args, value = ON[option.name]
        assert command(monkeypatch, args) == ReportOptions(**{option.name: value})
    assert command(monkeypatch, ALL_ON_ARGS) == ALL_ON


@pytest.mark.parametrize("entry", ["get_plots", "run_megqc"])
def test_both_commands_list_the_options_in_their_help(monkeypatch, capsys, entry):
    monkeypatch.setattr(sys, "argv", ["prog", "--help"])
    with pytest.raises(SystemExit):
        getattr(cli, entry)()
    text = capsys.readouterr().out
    assert "report options" in text
    for option in OPTIONS + PRESETS:
        assert option.flag in text
        assert " ".join(option.help.split()[:6]) in " ".join(text.split()), option.flag


@pytest.mark.parametrize("command", [_plotting_command, _calculation_command], ids=["plotting", "--run-all"])
def test_both_commands_accept_the_compact_preset(monkeypatch, command):
    on = ReportOptions(**dict.fromkeys(PRESETS[0].fields, True))
    assert command(monkeypatch, ["--compact"]) == on
    assert command(monkeypatch, ["--compact", "--split-output"]) == dataclasses.replace(on, split_output=True)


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


@pytest.mark.parametrize("module, function, builder, datasets", [
    ("meg_qc.create_plots", "get_plots", "make_plots_meg_qc", 1),
    ("meg_qc.create_dataset_plots", "get_dataset_plots", "make_dataset_plots_meg_qc", 1),
    ("meg_qc.create_dataset_qc_plots", "get_dataset_qc_plots", "make_dataset_qc_plots_meg_qc", 1),
    ("meg_qc.create_dataset_qc_plots", "get_dataset_qc_plots", "make_dataset_qc_plots_multi_meg_qc", 2),
    ("meg_qc.create_multi_dataset_plots", "get_multi_dataset_plots", "make_multi_dataset_plots_meg_qc", 2),
], ids=["subject", "dataset QA", "dataset QC", "multi-dataset QC", "multi-dataset QA"])
def test_the_module_helpers_hand_the_report_options_to_their_builder(monkeypatch, module, function, builder,
                                                                     datasets):
    """M3.1f (3.1e's defect e): the module helpers meg_qc/create_*.py read the
    report options as the commands do (their defaults unless given) and hand
    them to their builder."""
    import importlib
    from types import SimpleNamespace
    script = importlib.import_module(module)
    seen = []
    monkeypatch.setattr(script, builder, lambda *a, **k: seen.append(k.get("report_options")) or {"x": 1})
    if hasattr(script, "analysis_for"):
        monkeypatch.setattr(script, "analysis_for", lambda *a, **k: SimpleNamespace(source="ds"))
    inputs = ["/data/ds1", "/data/ds2"][:datasets]
    for flags, expected in (([], ReportOptions()), (ALL_ON_ARGS, ALL_ON)):
        monkeypatch.setattr(sys, "argv", [module, "--inputdata", *inputs, *flags])
        getattr(script, function)()
        assert seen[-1] == expected, (module, flags)
    assert len(seen) == 2


def test_the_option_to_build_tabs_side_by_side_says_what_it_costs():
    """M3.1h: its flag, help, label and tooltip say what it does and costs (more memory while the reports are
    built), that it is bounded by the plotting's jobs, and that nothing is lost; not in --compact."""
    option = next(option for option in OPTIONS if option.name == "tabs_side_by_side")
    assert option.flag == "--build-tabs-side-by-side" and option.label == "Build tabs side by side"
    assert option.lossless and not option.on_page and not option.note and not option.metavar
    for text in (option.help, option.tooltip):
        assert "more memory while they are built" in text and "QA and QC reports" in text and "jobs" in text
    assert "side by side" in option.help and "at the same time" in option.tooltip
    assert "--njobs" in option.help and "-1: one per tab, never more than the machine's cores" in option.help
    assert all("tabs_side_by_side" not in preset.fields for preset in PRESETS)


@pytest.mark.parametrize("flags, n_jobs", [([], 1), (["--njobs", "3"], 3), (["--njobs", "-1"], -1)])
def test_the_qc_helper_hands_its_number_of_jobs_to_both_builders(monkeypatch, flags, n_jobs):
    """M3.1h: meg_qc/create_dataset_qc_plots.py takes --njobs, which bounds --build-tabs-side-by-side."""
    import importlib
    from types import SimpleNamespace
    script = importlib.import_module("meg_qc.create_dataset_qc_plots")
    seen = []
    for builder in ("make_dataset_qc_plots_meg_qc", "make_dataset_qc_plots_multi_meg_qc"):
        monkeypatch.setattr(script, builder, lambda *a, **k: seen.append(k.get("n_jobs")) or "x")
    monkeypatch.setattr(script, "analysis_for", lambda *a, **k: SimpleNamespace(source="ds"))
    for inputs in (["/data/ds1"], ["/data/ds1", "/data/ds2"]):
        monkeypatch.setattr(sys, "argv", ["create_dataset_qc_plots", "--inputdata", *inputs, *flags])
        script.get_dataset_qc_plots()
    assert seen == [n_jobs, n_jobs]


def test_the_dispatch_hands_its_number_of_jobs_to_every_dataset_level_builder(tmp_path, monkeypatch):
    """M3.1h: the dataset and multi-dataset QA builders had the plotting's --njobs; the QC builders have it now
    (it bounds --build-tabs-side-by-side)."""
    received = {}
    for name in BUILDERS:
        def builder(*args, _name=name, **kwargs):
            received[_name] = kwargs.get("n_jobs")
        monkeypatch.setattr(f"meg_qc.plotting.{name}", builder)
    first, second = _calculated(tmp_path, "ds_a"), _calculated(tmp_path, "ds_b")
    cli.run_plotting_dispatch([str(first), str(second)], all_modes=True, njobs=-1, logger=lambda *_: None)
    assert received == dict.fromkeys(BUILDERS, -1)
