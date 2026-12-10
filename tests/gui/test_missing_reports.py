"""M3.3c3: the plotting tab asks once about the dataset reports a multi-dataset report needs
(meg_qc.miscellaneous.GUI.missing_reports): found on a QThread, one dialog listing each with its modality, why and
about how long, "Build them" or "Continue without", Cancel runs nothing, none missing starts at once.

Offscreen. Every widget a test makes is closed and deleted at its end."""
from __future__ import annotations

import os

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
def parent(qapp):
    from PyQt6.QtWidgets import QWidget
    made = QWidget()
    yield made
    made.close()
    made.deleteLater()
    flush(qapp)


def _missing():
    from meg_qc.report.multi_build import Missing
    return [Missing("ds_a", "/data/ds_a", "meg", "missing", 12, 13.6),
            Missing("ds_b", "/data/ds_b", "eeg", "older", 3, 6.4)]


def test_each_dataset_report_is_listed_with_its_modality_why_and_time():
    from meg_qc.miscellaneous.GUI.missing_reports import lines_of, question
    assert lines_of(_missing()) == [
        "ds_a (MEG, 12 recordings): no dataset report, about 14 s",
        "ds_b (EEG, 3 recordings): older than its calculation, about 6.4 s"]
    text = question(_missing())
    assert "2 of them are missing or older than their calculation" in text and "about 20 s" in text
    assert "without a link" in text


@pytest.mark.parametrize("button, choice", [("build_button", True), ("without_button", False)])
def test_the_two_answers(qapp, parent, button, choice):
    from meg_qc.miscellaneous.GUI.missing_reports import BUILD, WITHOUT, MissingReportsDialog
    dialog = MissingReportsDialog(_missing(), parent)
    assert (dialog.build_button.text(), dialog.without_button.text()) == (BUILD, WITHOUT)
    getattr(dialog, button).click()
    assert dialog.choice is choice and dialog.result() == 1
    dialog.deleteLater()
    flush(qapp)


def _ask(qapp, parent, monkeypatch, found, answer):
    """Run ask_then with the search stubbed to ``found`` and the dialog answered with ``answer`` (a button attribute
    or None to cancel); the calls of ``start``, and how many dialogs were shown."""
    from meg_qc.miscellaneous.GUI import missing_reports as mr
    import meg_qc.report.multi_build as mb

    monkeypatch.setattr(mb, "missing_reports", lambda *a, **k: found)
    shown = []

    def exec_(self):
        shown.append(self)
        if answer:
            getattr(self, answer).click()
        else:
            self.reject()
        return 0

    monkeypatch.setattr(mr.MissingReportsDialog, "exec", exec_)
    started = []
    mr.ask_then(parent, ["/data/ds_a", "/data/ds_b"], None, "bids", ("legacy", None), started.append)
    thread = parent.findChild(mr._FindThread)
    assert thread is not None   # the search runs on its own QThread, never on the GUI thread
    thread.wait(5000)
    for _ in range(50):
        flush(qapp)
        if started or shown:
            break
    flush(qapp)
    return started, shown


def test_none_missing_starts_at_once_without_asking(qapp, parent, monkeypatch):
    started, shown = _ask(qapp, parent, monkeypatch, [], None)
    assert started == [True] and not shown


@pytest.mark.parametrize("answer, expected", [("build_button", [True]), ("without_button", [False]), (None, [])])
def test_one_question_then_the_run(qapp, parent, monkeypatch, answer, expected):
    started, shown = _ask(qapp, parent, monkeypatch, _missing(), answer)
    assert len(shown) == 1 and started == expected


@pytest.mark.parametrize("found, outcome", [("list", "found"), ("error", "failed")])
def test_the_search_hands_back_what_it_found_or_why_it_failed(qapp, monkeypatch, found, outcome):
    """The search's own work (run here on this thread, as QThread.run does on its own): the missing reports, or the
    error in a sentence, never an exception out of the thread."""
    import meg_qc.report.multi_build as mb
    from meg_qc.miscellaneous.GUI.missing_reports import _FindThread

    def search(*args):
        if found == "error":
            raise OSError("no such folder")
        return _missing()
    monkeypatch.setattr(mb, "missing_reports", search)
    thread = _FindThread(["/data/a", "/data/b"], None, "bids", "non-profile", None)
    got = {}
    thread.found.connect(lambda m: got.setdefault("found", m))
    thread.failed.connect(lambda why: got.setdefault("failed", why))
    thread.run()
    assert list(got) == [outcome]
    assert got[outcome] == (_missing() if outcome == "found" else "no such folder")
    thread.deleteLater()
    flush(qapp)
