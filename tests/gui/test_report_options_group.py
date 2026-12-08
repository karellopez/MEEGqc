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
    from meg_qc.miscellaneous.GUI.report_options_group import LOSSY_MARK, shown_label
    from meg_qc.plotting.report_options import OPTIONS, PRESETS
    from meg_qc.report.parts import FAMILIES
    assert list(group.switches) == [o.name for o in _on_off()]
    for option in _on_off():
        box = group.switches[option.name]
        assert box.text() == shown_label(option) and box.toolTip() == option.tooltip
    assert [(k, b.text(), b.toolTip()) for k, b in group.families.items()] == list(FAMILIES)
    assert group.parts_option is next(o for o in OPTIONS if o.name == "parts")
    assert [(b.text(), b.toolTip()) for b in group.presets.values()] == [(p.label, p.tooltip) for p in PRESETS]
    # The lossy mark from ``lossless``, the same for every one, the parts' label too.
    for option in _on_off():
        assert group.switches[option.name].text().endswith(LOSSY_MARK) == (not option.lossless)
    from PyQt6.QtWidgets import QLabel
    labels = [label.text() for label in group.findChildren(QLabel)]
    assert f"{group.parts_option.label}{LOSSY_MARK}:" in labels
    assert any(LOSSY_MARK.strip() in text and "hover" in text for text in labels), "what the mark means"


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


def test_the_families_are_ticked_by_default_and_none_ticked_refuses_the_run(group):
    from meg_qc.plotting.report_options import ReportOptions
    from meg_qc.report.parts import FAMILY_KEYS
    assert group.options() == ReportOptions() and group.refusal() is None
    for box in group.families.values():
        box.setChecked(False)
    sentence = group.refusal()
    assert sentence and sentence.endswith(".") and "STD" in sentence and "Events" in sentence
    group.families["psd"].setChecked(True)
    assert group.refusal() is None and group.options().parts == ("psd",)
    assert list(group.families) == list(FAMILY_KEYS)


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


def test_building_the_tabs_side_by_side_is_grayed_with_one_job(group, monkeypatch):
    from meg_qc.miscellaneous.GUI.report_options_group import ONE_JOB, jobs_of
    from meg_qc.plotting import tab_processes
    from meg_qc.plotting.report_options import OPTIONS, ReportOptions
    parallel = [o for o in OPTIONS if o.parallel]
    assert [o.name for o in parallel] == ["tabs_side_by_side"]
    box = group.switches["tabs_side_by_side"]
    box.setChecked(True)
    group.set_plot_jobs(1)
    assert not box.isEnabled() and box.isChecked(), "grayed, as it was set"
    assert box.toolTip().startswith(ONE_JOB) and box.toolTip().endswith(parallel[0].tooltip)
    assert group.options().tabs_side_by_side, "sent as set (one job starts no process anyway)"
    for jobs in (2, -1):
        group.set_plot_jobs(jobs)
        assert box.isEnabled() and box.toolTip() == parallel[0].tooltip
    for name, other in group.switches.items():
        if name != "tabs_side_by_side":
            group.set_plot_jobs(1)
            assert other.isEnabled(), name
    # Grayed exactly when the reports' tabs would be built in one process.
    for cores in (1, 2, 10):
        monkeypatch.setattr(os, "cpu_count", lambda c=cores: c)
        for n_jobs in range(-1, cores + 2):
            workers = tab_processes.workers_for(ReportOptions(tabs_side_by_side=True), n_jobs, 99)
            assert (jobs_of(n_jobs) > 1) == (workers > 1), (cores, n_jobs)


def test_the_choices_are_kept_under_new_keys_and_an_unknown_one_is_ignored(qapp, widgets, store):
    from meg_qc.miscellaneous.GUI.report_options_group import ReportOptionsGroup
    from meg_qc.plotting.report_options import ReportOptions
    store.setValue("run/plot_jobs", 3)
    store.setValue("report_options/an_option_no_longer_there", True)
    store.setValue("report_options/parts/a_family_no_longer_there", False)
    first = ReportOptionsGroup(store)
    widgets(first)
    assert first.options() == ReportOptions(), "nothing read but the definition's options"
    first.switches["trace_envelope"].setChecked(True)
    first.families["head"].setChecked(False)
    second = ReportOptionsGroup(store)
    widgets(second)
    assert second.options() == first.options() == ReportOptions(trace_envelope=True, parts=_all_but("head"))
    keys = set(store.allKeys())
    assert {"report_options/trace_envelope", "report_options/parts/head"} <= keys
    assert {k for k in keys if not k.startswith("report_options/")} == {"run/plot_jobs"}
    assert store.value("run/plot_jobs", type=int) == 3


def _all_but(*keys):
    from meg_qc.report.parts import FAMILY_KEYS
    return tuple(k for k in FAMILY_KEYS if k not in keys)


def _cli_options(flags):
    from meg_qc.plotting.report_flags import add_report_options, report_options_from
    parser = argparse.ArgumentParser()
    add_report_options(parser)
    return report_options_from(parser.parse_args(flags))


def test_the_switches_and_the_command_line_give_the_same_options(group):
    """Every combination of the on/off switches, with every family, with a
    few, and through the preset: the ReportOptions the GUI gives is what the
    command line's flags give for the same choices."""
    from meg_qc.plotting.report_options import PRESETS
    from meg_qc.report.parts import FAMILY_KEYS
    options = _on_off()
    for ticked in itertools.product((False, True), repeat=len(options)):
        for families in (FAMILY_KEYS, ("psd",), ("std", "ecg", "events")):
            for option, on in zip(options, ticked):
                group.switches[option.name].setChecked(on)
            for key, box in group.families.items():
                box.setChecked(key in families)
            flags = [o.flag for o, on in zip(options, ticked) if on]
            if set(families) != set(FAMILY_KEYS):
                flags += ["--parts", ",".join(families)]
            assert group.options() == _cli_options(flags), flags
    for option in options:
        group.switches[option.name].setChecked(False)
    for box in group.families.values():
        box.setChecked(True)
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
    from meg_qc.report.parts import FAMILIES
    named = [o.label for o in OPTIONS] + [p.label for p in PRESETS] + [label for _k, label, _t in FAMILIES]
    assert not [name for name in named if f'"{name}"' in text], "no option, family or preset named by hand"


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
    group.presets["compact"].click()
    group.families["head"].setChecked(False)
    window.plot_jobs.setValue(-1 if window.plot_jobs.minimum() < 0 else 2)
    group.switches["tabs_side_by_side"].setChecked(True)
    sent, said = _sent(window, monkeypatch, tmp_path, button)
    assert said == [] and len(sent) == 1
    expected = ReportOptions(values_once=True, trace_envelope=True, trace_float32=True, heatmap_float32=True,
                             tabs_side_by_side=True, parts=_all_but("head"))
    assert sent[0]["kwargs"]["report_options"] == report_options_json.to_json(expected)
    _args, kwargs = _decode_args(json.dumps(sent[0]))
    assert kwargs["report_options"] == expected


@pytest.mark.parametrize("button", ["start_plot", "start_all"])
def test_a_run_with_no_family_ticked_is_refused(window, monkeypatch, tmp_path, button):
    group = window.report_options_group
    for box in group.families.values():
        box.setChecked(False)
    sent, said = _sent(window, monkeypatch, tmp_path, button)
    assert sent == [] and len(said) == 1 and said[0][1] == group.refusal()


def test_the_plotting_jobs_gray_and_ungray_the_tabs_side_by_side(window, qapp):
    box = window.report_options_group.switches["tabs_side_by_side"]
    window.chk_plot_all_cores.setChecked(False)
    window.plot_jobs.setValue(1)
    assert not box.isEnabled()
    window.plot_jobs.setValue(min(3, window.plot_jobs.maximum()))
    assert box.isEnabled() == (window.plot_jobs.value() > 1)
    window.plot_jobs.setValue(1)
    window.chk_plot_all_cores.setChecked(True)
    assert box.isEnabled() == ((os.cpu_count() or 1) > 1), "All cores: -1"
