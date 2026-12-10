"""M3.1i: the plotting tab's "Report options" group, made from the
definition of the report options (meg_qc.plotting.report_options).

Offscreen. Every widget a test makes is registered and closed and deleted
at its end (what qtbot.addWidget does: pytest-qt is not a dependency)."""
from __future__ import annotations

import argparse
import re
import dataclasses
import itertools
import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytestmark = pytest.mark.gui


@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication
    yield QApplication.instance() or QApplication([])


def flush(qapp):
    from PyQt6.QtCore import QEvent
    for _ in range(5):
        qapp.processEvents()
        qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)


@pytest.fixture
def widgets(qapp):
    made = []
    yield made.append
    for w in made:
        w.close()
        w.deleteLater()
    flush(qapp)


@pytest.fixture
def store(tmp_path):
    from PyQt6.QtCore import QSettings
    return QSettings(str(tmp_path / "prefs.ini"), QSettings.Format.IniFormat)


@pytest.fixture
def group(qapp, widgets, store):
    from meg_qc.miscellaneous.GUI.report_options_group import ReportOptionsGroup
    made = ReportOptionsGroup(store)
    widgets(made)
    return made


def _on_off():
    from meg_qc.plotting.report_options import OPTIONS, ReportOptions
    return [o for o in OPTIONS if isinstance(getattr(ReportOptions(), o.name), bool)]


def test_every_switch_is_made_from_the_definition(group):
    from meg_qc.miscellaneous.GUI.report_options_group import LOSSY_MARK, OPTIONAL_MARK, shown_label
    from meg_qc.plotting.report_options import PRESETS
    from meg_qc.report.parts import LEVELS, PARTS, entries
    assert list(group.switches) == [o.name for o in _on_off()]
    for option in _on_off():
        box = group.switches[option.name]
        assert box.text() == shown_label(option) and box.toolTip() == option.tooltip
        assert box.text().endswith(LOSSY_MARK) == (not option.lossless)
    assert [(b.text(), b.toolTip()) for b in group.presets.values()] == [(p.label, p.tooltip) for p in PRESETS]
    # The tree of parts (REDESIGN 4.3): each report, its menu entries, their parts, every one from the definition.
    assert list(group.levels) == list(LEVELS)
    for level, top in group.levels.items():
        assert [top.child(k).text(0) for k in range(top.childCount())] == [e.label for e in entries(level)]
    assert list(group.items) == [p.id for p in PARTS]
    for part in PARTS:
        item = group.items[part.id]
        assert item.toolTip(0).startswith(part.description)
        assert item.text(0) == part.label + ("" if part.default else OPTIONAL_MARK)


def test_an_option_added_to_the_definition_gets_its_switch(qapp, widgets, store, monkeypatch):
    from meg_qc.miscellaneous.GUI import report_options_group as rog
    from meg_qc.plotting import report_options as definition

    @dataclasses.dataclass(frozen=True)
    class WithMore(definition.ReportOptions):
        added: bool = False
        added_lossy: bool = False
    added = (definition.ReportOption(name="added", flag="--added", help="It adds.", label="An added option",
                                     tooltip="What the added option does."),
             definition.ReportOption(name="added_lossy", flag="--added-lossy", help="It loses.",
                                     label="A lossy added option", tooltip="What it loses.", lossless=False))
    monkeypatch.setattr(definition, "ReportOptions", WithMore)
    monkeypatch.setattr(definition, "OPTIONS", definition.OPTIONS + added)
    group = rog.ReportOptionsGroup(store)
    widgets(group)
    assert group.switches["added"].text() == "An added option"
    assert group.switches["added"].toolTip() == "What the added option does."
    assert group.switches["added_lossy"].text() == "A lossy added option" + rog.LOSSY_MARK
    group.switches["added"].setChecked(True)
    assert group.options() == WithMore(added=True)
    assert store.value("report_options/added", type=bool) is True


def test_the_default_parts_are_ticked_and_a_report_with_none_refuses_the_run(group):
    """Every default part checked, the optional ones (the multi-dataset report's per_dataset figures) not, the
    report information checked and fixed; a report whose every part is cleared refuses the run with a sentence."""
    from PyQt6.QtCore import Qt
    from meg_qc.plotting.report_options import ReportOptions
    from meg_qc.report.parts import PARTS
    for part in PARTS:
        on = group.items[part.id].checkState(0) == Qt.CheckState.Checked
        assert on == (part.default or part.required), part.id
        if part.required:
            assert not (group.items[part.id].flags() & Qt.ItemFlag.ItemIsUserCheckable)
    assert group.options() == ReportOptions() and group.refusal() is None
    group.levels["dataset"].setCheckState(0, Qt.CheckState.Unchecked)
    assert group.options() == ReportOptions(skip_parts=("dataset",))
    assert "dataset report" in group.refusal()
    group.set_levels(["subject"])   # the dataset report is not built: its branch hidden, no refusal
    assert group.levels["dataset"].isHidden() and group.refusal() is None
    group.set_levels(["subject", "dataset"])
    group.items["dataset.std.map"].setCheckState(0, Qt.CheckState.Checked)
    assert group.levels["dataset"].checkState(0) == Qt.CheckState.PartiallyChecked
    skipped = tuple(x for e in _dataset_entries() for x in (_std_parts_but("dataset.std.map") if e == "dataset.std"
                                                            else (e,)))
    assert group.options() == ReportOptions(skip_parts=skipped)
    assert group.refusal() is None


def test_the_preset_ticks_its_options_and_shows_whether_they_are(group, qapp):
    from PyQt6.QtCore import Qt
    from meg_qc.plotting.report_options import PRESETS
    (preset,) = PRESETS
    box = group.presets[preset.name]
    others = [name for name in group.switches if name not in preset.fields]
    assert box.isTristate() and box.checkState() == Qt.CheckState.Unchecked
    box.click()
    assert box.checkState() == Qt.CheckState.Checked
    assert all(group.switches[n].isChecked() for n in preset.fields) and not any(group.switches[n].isChecked()
                                                                                   for n in others)
    group.switches[preset.fields[0]].setChecked(False)
    assert box.checkState() == Qt.CheckState.PartiallyChecked, "some of its options: partly ticked"
    box.click()
    assert box.checkState() == Qt.CheckState.Checked and all(group.switches[n].isChecked() for n in preset.fields)
    box.click()
    assert box.checkState() == Qt.CheckState.Unchecked and not any(group.switches[n].isChecked()
                                                                    for n in preset.fields)
    for name in preset.fields:
        group.switches[name].setChecked(True)
    assert box.checkState() == Qt.CheckState.Checked, "all its options ticked by hand: ticked"
    # A click never leaves it partly ticked.
    for start in (Qt.CheckState.Unchecked, Qt.CheckState.PartiallyChecked, Qt.CheckState.Checked):
        group.switches[preset.fields[0]].setChecked(start != Qt.CheckState.Unchecked)
        for name in preset.fields[1:]:
            group.switches[name].setChecked(start == Qt.CheckState.Checked)
        assert box.checkState() == start
        box.click()
        assert box.checkState() != Qt.CheckState.PartiallyChecked


def test_an_entry_unchecked_is_skipped_by_its_id_and_an_optional_part_added_by_its(group):
    """The tree gives the command line's --skip-parts and --add-parts: a whole entry by its id, a part of an entry
    left partly ticked by the part's, an optional part checked by its id."""
    from PyQt6.QtCore import Qt
    from meg_qc.plotting.report_options import ReportOptions
    group.items["subject.psd.aperiodic_fit"].setCheckState(0, Qt.CheckState.Unchecked)
    branch = next(group.levels["multi"].child(k) for k in range(group.levels["multi"].childCount())
                  if group.levels["multi"].child(k).data(0, Qt.ItemDataRole.UserRole) == "multi.ecg")
    branch.setCheckState(0, Qt.CheckState.Unchecked)
    group.items["multi.std.per_dataset"].setCheckState(0, Qt.CheckState.Checked)
    assert group.options() == ReportOptions(skip_parts=("subject.psd.aperiodic_fit", "multi.ecg"),
                                            add_parts=("multi.std.per_dataset",))
    assert group.options() == _cli_options(["--skip-parts", "subject.psd.aperiodic_fit,multi.ecg",
                                            "--add-parts", "multi.std.per_dataset"])


def test_the_choices_are_kept_under_new_keys_and_an_unknown_one_is_ignored(qapp, widgets, store):
    from PyQt6.QtCore import Qt
    from meg_qc.miscellaneous.GUI.report_options_group import ReportOptionsGroup
    from meg_qc.plotting.report_options import ReportOptions
    store.setValue("run/plot_jobs", 3)
    store.setValue("report_options/an_option_no_longer_there", True)
    store.setValue("report_options/parts/head", False)          # the family switches before 3.3c3: not read
    store.setValue("report_options/tree/skip", "subject.no_such_part")
    first = ReportOptionsGroup(store)
    widgets(first)
    assert first.options() == ReportOptions(), "nothing read but the definition's options and parts"
    first.switches["trace_envelope"].setChecked(True)
    first.items["dataset.head.flags"].setCheckState(0, Qt.CheckState.Unchecked)
    first.items["multi.overview.per_dataset"].setCheckState(0, Qt.CheckState.Checked)
    second = ReportOptionsGroup(store)
    widgets(second)
    assert second.options() == first.options() == ReportOptions(
        trace_envelope=True, skip_parts=("dataset.head.flags",), add_parts=("multi.overview.per_dataset",))
    keys = set(store.allKeys())
    assert {"report_options/trace_envelope", "report_options/tree/skip", "report_options/tree/add"} <= keys
    assert {k for k in keys if not k.startswith("report_options/")} == {"run/plot_jobs"}
    assert store.value("run/plot_jobs", type=int) == 3


def _dataset_entries():
    from meg_qc.report.parts import entries, parts_of
    return tuple(e.id for e in entries("dataset") if any(p.default and not p.required for p in parts_of(e.id)))


def _std_parts_but(kept):
    from meg_qc.report.parts import parts_of
    return tuple(p.id for p in parts_of("dataset.std") if p.default and not p.required and p.id != kept)


def _cli_options(flags):
    from meg_qc.plotting.report_flags import add_report_options, report_options_from
    parser = argparse.ArgumentParser()
    add_report_options(parser)
    return report_options_from(parser.parse_args(flags))


def test_the_switches_and_the_command_line_give_the_same_options(group):
    """Every combination of the on/off switches, with the whole reports and with parts left out and added, and
    through the preset: the ReportOptions the GUI gives is what the command line's flags give for the same
    choices."""
    from PyQt6.QtCore import Qt
    from meg_qc.plotting.report_options import PRESETS
    options = _on_off()
    for ticked in itertools.product((False, True), repeat=len(options)):
        for trimmed in (False, True):
            for option, on in zip(options, ticked):
                group.switches[option.name].setChecked(on)
            group.items["dataset.psd.profile"].setCheckState(0, Qt.CheckState.Unchecked if trimmed else
                                                             Qt.CheckState.Checked)
            group.items["multi.psd.per_dataset"].setCheckState(0, Qt.CheckState.Checked if trimmed else
                                                               Qt.CheckState.Unchecked)
            flags = [o.flag for o, on in zip(options, ticked) if on]
            if trimmed:
                flags += ["--skip-parts", "dataset.psd.profile", "--add-parts", "multi.psd.per_dataset"]
            assert group.options() == _cli_options(flags), flags
    for option in options:
        group.switches[option.name].setChecked(False)
    group.items["dataset.psd.profile"].setCheckState(0, Qt.CheckState.Checked)
    group.items["multi.psd.per_dataset"].setCheckState(0, Qt.CheckState.Unchecked)
    for preset in PRESETS:
        group.presets[preset.name].click()
        assert group.options() == _cli_options([preset.flag])


def test_each_switch_shows_the_definition_s_text_as_the_command_line_does(group, capsys):
    """The texts are the definition's: a switch's tooltip its ``tooltip``, the
    command line's --help its ``help``; nothing is written in the GUI."""
    from meg_qc.plotting.report_flags import add_report_options
    parser = argparse.ArgumentParser()
    add_report_options(parser)
    # argparse wraps its help at hyphens too ("multi-" at a line's end, "dataset" on the next): read as one line
    shown = re.sub(r"- (?=\w)", "-", " ".join(parser.format_help().split()))
    for option in _on_off():
        assert group.switches[option.name].toolTip() == option.tooltip
        assert " ".join(option.help.split()) in shown, option.name
    source = Path(__file__).resolve().parents[2] / "meg_qc" / "miscellaneous" / "GUI" / "report_options_group.py"
    text = source.read_text(encoding="utf-8")
    from meg_qc.plotting.report_options import OPTIONS, PRESETS
    from meg_qc.report.parts import PARTS
    named = [o.label for o in OPTIONS] + [p.label for p in PRESETS] + [p.label for p in PARTS]
    assert not [name for name in named if f'"{name}"' in text], "no option, part or preset named by hand"


# --------------------------------------------------------------------------- #
# The window: the group in the plotting tab, its options sent to the worker
# --------------------------------------------------------------------------- #
@pytest.fixture
def window(qapp, widgets, monkeypatch, tmp_path):
    from meg_qc.miscellaneous.GUI.megqcGUI import MainWindow
    from meg_qc.miscellaneous.GUI.settings_store import settings_store
    s = settings_store("MEEGqc")
    s.remove("report_options")
    s.remove("run")
    w = MainWindow()
    widgets(w)
    yield w
    s.remove("report_options")
    s.remove("run")


def _sent(window, monkeypatch, tmp_path, button):
    from PyQt6.QtWidgets import QMessageBox
    from meg_qc.miscellaneous.GUI import megqcGUI
    sent, said = [], []
    monkeypatch.setattr(megqcGUI.Worker, "start", lambda self: sent.append(json.loads(self._build_payload())))
    for kind in ("warning", "critical", "information", "question"):
        monkeypatch.setattr(QMessageBox, kind, lambda *a, _k=kind: (said.append(a[1:3]),
                                                                    QMessageBox.StandardButton.Ok)[1])
    ds = tmp_path / "ds"
    ds.mkdir(exist_ok=True)
    monkeypatch.setattr(window, "_collect_dataset_paths", lambda: [str(ds)])
    window._set_analysis_mode("non-profile")
    getattr(window, button)()
    window.workers.clear()
    return sent, said


@pytest.mark.parametrize("button", ["start_plot", "start_all"])
def test_both_runs_send_the_options_which_the_worker_reads_back(window, monkeypatch, tmp_path, button, qapp):
    from meg_qc.miscellaneous.GUI.worker_entry import _decode_args
    from meg_qc.plotting import report_options_json
    from meg_qc.plotting.report_options import ReportOptions
    group = window.report_options_group
    assert group.parentWidget() is not None and group in window.findChildren(type(group))
    from PyQt6.QtCore import Qt
    group.presets["compact"].click()
    group.items["subject.head.displacement"].setCheckState(0, Qt.CheckState.Unchecked)
    window.plot_jobs.setValue(-1 if window.plot_jobs.minimum() < 0 else 2)
    sent, said = _sent(window, monkeypatch, tmp_path, button)
    assert said == [] and len(sent) == 1
    expected = ReportOptions(trace_envelope=True, trace_float32=True, heatmap_float32=True,
                             skip_parts=("subject.head.displacement",))
    assert sent[0]["kwargs"]["report_options"] == report_options_json.to_json(expected)
    _args, kwargs = _decode_args(json.dumps(sent[0]))
    assert kwargs["report_options"] == expected


@pytest.mark.parametrize("button", ["start_plot", "start_all"])
def test_a_run_with_no_part_ticked_is_refused(window, monkeypatch, tmp_path, button):
    from PyQt6.QtCore import Qt
    group = window.report_options_group
    for top in group.levels.values():
        top.setCheckState(0, Qt.CheckState.Unchecked)
    sent, said = _sent(window, monkeypatch, tmp_path, button)
    assert sent == [] and len(said) == 1 and said[0][1] == group.refusal()
