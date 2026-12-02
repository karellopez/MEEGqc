"""M3.2a: the n_jobs spin boxes never offer or send 0 (3.1i's defect (b)).

joblib refuses ``n_jobs == 0`` at run time; the "Calculation n_jobs",
"Plotting n_jobs" and per-dataset "Calc n_jobs" spin boxes offered -1 to the
number of cores, 0 included. Now each steps from 1 straight to -1 and back,
takes no 0 typed in, keeps -1 for "All cores", and a 0 stored by an earlier
version is read as 1; what Run Calculation, Run Plotting and Run ALL send is
never 0.

Offscreen. Every widget a test makes is registered and closed and deleted at
its end (what qtbot.addWidget does: pytest-qt is not a dependency)."""
from __future__ import annotations

import json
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
def widgets(qapp):
    made = []
    yield made.append
    for w in made:
        w.close()
        w.deleteLater()
    flush(qapp)


@pytest.fixture
def spin(qapp, widgets):
    from meg_qc.miscellaneous.GUI.jobs_spin_box import JobsSpinBox
    box = JobsSpinBox(8)
    widgets(box)
    return box


def test_the_range_is_every_core_and_one_to_the_cores(spin):
    assert (spin.minimum(), spin.maximum()) == (-1, 8)


@pytest.mark.parametrize("start, steps, landed", [(1, -1, -1), (-1, 1, 1), (2, -2, -1), (3, -1, 2), (5, -10, -1),
                                                  (-1, 10, 8), (1, 1, 2), (-1, -1, -1), (8, 1, 8)])
def test_a_step_over_0_lands_beyond_it(spin, start, steps, landed):
    spin.setValue(start)
    spin.stepBy(steps)
    assert spin.value() == landed


def test_the_arrow_keys_and_the_wheel_never_show_0(spin, qapp):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    spin.setValue(1)
    seen = []
    spin.valueChanged.connect(seen.append)
    QTest.keyClick(spin, Qt.Key.Key_Down)
    QTest.keyClick(spin, Qt.Key.Key_Down)
    QTest.keyClick(spin, Qt.Key.Key_Up)
    QTest.keyClick(spin, Qt.Key.Key_PageDown)
    assert seen == [-1, 1, -1] and spin.value() == -1 and 0 not in seen


def test_0_typed_in_is_not_taken(spin, qapp):
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QValidator
    from PyQt6.QtTest import QTest
    assert spin.validate("0", 1)[0] == QValidator.State.Intermediate
    assert spin.validate("-0", 2)[0] == QValidator.State.Intermediate
    assert spin.validate("-1", 2)[0] == QValidator.State.Acceptable
    assert spin.validate("3", 1)[0] == QValidator.State.Acceptable
    spin.setValue(3)
    seen = []
    spin.valueChanged.connect(seen.append)
    spin.lineEdit().selectAll()
    QTest.keyClicks(spin, "0")
    QTest.keyClick(spin, Qt.Key.Key_Return)
    spin.clearFocus()
    flush(qapp)
    assert 0 not in seen and spin.value() == 3
    spin.lineEdit().selectAll()
    QTest.keyClicks(spin, "-1")
    QTest.keyClick(spin, Qt.Key.Key_Return)
    assert spin.value() == -1


def test_a_stored_value_reads_as_a_number_of_jobs():
    from meg_qc.miscellaneous.GUI.jobs_spin_box import stored_jobs
    assert [stored_jobs(v) for v in (0, "0", -1, None, "x", 1, 4, "6")] == [1, 1, 1, 1, 1, 1, 4, 6]


def test_a_box_restores_a_stored_value_as_a_number_of_jobs(spin):
    shown = []
    for stored in (0, "0", -1, None, "x", 4, "6", 99):
        spin.restore(stored)
        shown.append(spin.value())
    assert shown == [1, 1, 1, 1, 1, 4, 6, 8]


# --------------------------------------------------------------------------- #
# The window: its spin boxes, a stored 0, what the runs send
# --------------------------------------------------------------------------- #
@pytest.fixture
def store():
    from meg_qc.miscellaneous.GUI.settings_store import settings_store
    s = settings_store("MEEGqc")
    s.remove("run")
    s.remove("report_options")
    yield s
    s.remove("run")
    s.remove("report_options")


def _window(widgets):
    from meg_qc.miscellaneous.GUI.megqcGUI import MainWindow
    w = MainWindow()
    widgets(w)
    return w


def test_both_spin_boxes_and_the_per_dataset_ones_step_from_1_to_minus_1(qapp, widgets, store, monkeypatch, tmp_path):
    from meg_qc.miscellaneous.GUI.jobs_spin_box import JobsSpinBox
    w = _window(widgets)
    for box in (w.jobs, w.plot_jobs):
        assert isinstance(box, JobsSpinBox) and box.minimum() == -1 and box.maximum() == (os.cpu_count() or 1)
        box.setValue(1)
        box.stepBy(-1)
        assert box.value() == -1
        box.stepBy(1)
        assert box.value() == 1
    ds = tmp_path / "ds"
    ds.mkdir()
    monkeypatch.setattr(w, "_collect_dataset_paths", lambda: [str(ds)])
    w._refresh_calc_jobs_table()
    row_spin = w._calc_jobs_row_spin(0)
    assert isinstance(row_spin, JobsSpinBox) and row_spin.minimum() == -1
    row_spin.setValue(1)
    row_spin.stepBy(-1)
    assert row_spin.value() == -1


def test_a_stored_0_of_an_earlier_version_is_read_as_1(qapp, widgets, store):
    store.setValue("run/calc_jobs", 0)
    store.setValue("run/calc_all_cores", False)
    store.setValue("run/plot_jobs", 0)
    store.setValue("run/plot_all_cores", False)
    w = _window(widgets)
    assert (w.jobs.value(), w.plot_jobs.value()) == (1, 1)
    assert not w.chk_all_cores.isChecked() and not w.chk_plot_all_cores.isChecked()


def test_all_cores_still_holds_minus_1(qapp, widgets, store):
    store.setValue("run/calc_jobs", -1)
    store.setValue("run/calc_all_cores", True)
    store.setValue("run/plot_jobs", 3)
    store.setValue("run/plot_all_cores", False)
    w = _window(widgets)
    assert w.jobs.value() == -1 and w.chk_all_cores.isChecked() and not w.jobs.isEnabled()
    assert w.plot_jobs.value() == min(3, w.plot_jobs.maximum())
    w.chk_all_cores.setChecked(False)
    assert w.jobs.value() == 1 and w.jobs.isEnabled()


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


#: Where each run puts its jobs in what it sends: (name, args index).
_JOBS = {"start_calc": [("calculation", 4)], "start_plot": [("plotting", 5)],
         "start_all": [("calculation", 4), ("plotting", 5)]}
_OVERRIDES = {"start_calc": 6, "start_all": 7}


@pytest.mark.parametrize("button", sorted(_JOBS))
def test_what_the_runs_send_is_never_0(qapp, widgets, store, monkeypatch, tmp_path, button):
    w = _window(widgets)
    (tmp_path / "ds").mkdir()
    monkeypatch.setattr(w, "_collect_dataset_paths", lambda: [str(tmp_path / "ds")])
    w.chk_calc_per_dataset_jobs.setChecked(True)
    for box in (w.jobs, w.plot_jobs):
        box.setValue(1)
        box.stepBy(-1)
    row_spin = w._calc_jobs_row_spin(0)
    row_spin.setValue(1)
    row_spin.stepBy(-1)
    sent, said = _sent(w, monkeypatch, tmp_path, button)
    assert said == [] and len(sent) == 1, said
    args = sent[0]["args"]
    for name, index in _JOBS[button]:
        assert args[index] == -1, (name, args[index])
    if button in _OVERRIDES:
        overrides = args[_OVERRIDES[button]]
        assert overrides and 0 not in overrides.values() and set(overrides.values()) == {-1}
