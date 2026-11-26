"""The main window's subject selector (Scan... in the per-dataset table) reads
the dataset on a QThread: the dialog opens on the click and says it is
reading where the list will be, the window keeps responding, a dataset that
cannot be read is said in a sentence (MEEGQC_NEXT_ROUND_PLAN M2.2 step 8,
step 3's item (a); GUI_LOOK_AND_FEEL 4.14, 4.22, 4.34), offscreen."""
import os
import threading
import time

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
def window(qapp):
    """A full main window, closed and deleted at the end (its close waits for
    a scan still reading)."""
    from meg_qc.miscellaneous.GUI.megqcGUI import MainWindow
    w = MainWindow()
    yield w
    w.close()
    w.deleteLater()
    flush(qapp)


def wait_until(qapp, condition, timeout=30.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        qapp.processEvents()
        if condition():
            return
        time.sleep(0.005)
    raise AssertionError("timed out")


def dataset(path, subjects=("01", "02", "03")):
    path.mkdir(parents=True)
    (path / "dataset_description.json").write_text('{"Name": "ds", "BIDSVersion": "1.8.0"}')
    for sub in subjects:
        folder = path / f"sub-{sub}" / "meg"
        folder.mkdir(parents=True)
        (folder / f"sub-{sub}_task-rest_meg.fif").touch()
    return path


def open_selector(qapp, window, path):
    from meg_qc.miscellaneous.GUI.megqcGUI import SubjectSelectionDialog
    window._add_dataset_path(str(path))
    window.calc_jobs_table.cellWidget(0, 3).click()
    [dialog] = [d for d in window.findChildren(SubjectSelectionDialog) if d.isVisible()]
    return dialog


def slowed(monkeypatch, seconds, threads=None):
    from meg_qc.miscellaneous.GUI.megqcGUI import MainWindow
    real = MainWindow._scan_dataset_subjects

    def slow(path):
        if threads is not None:
            threads.append(threading.get_ident())
        time.sleep(seconds)
        return real(path)

    monkeypatch.setattr(MainWindow, "_scan_dataset_subjects", staticmethod(slow))


def test_the_selector_opens_on_the_click_and_the_window_keeps_responding(qapp, window, tmp_path,
                                                                          monkeypatch):
    from PyQt6.QtCore import QTimer
    path = dataset(tmp_path / "ds")
    threads = []
    slowed(monkeypatch, 1.0, threads)
    ticks = []
    timer = QTimer()
    timer.setInterval(50)
    timer.timeout.connect(lambda: ticks.append(time.monotonic()))
    timer.start()
    started = time.monotonic()
    dialog = open_selector(qapp, window, path)
    assert time.monotonic() - started < 0.5   # the click returns before the scan ends
    # Reading: said where the list will be; nothing to confirm yet.
    assert dialog.is_reading() and dialog.reading_label.text() == "Reading the subjects of ds..."
    assert not dialog.reading_bar.isHidden()
    assert not dialog.ok_button.isEnabled() and not dialog.chk_all.isEnabled()
    wait_until(qapp, lambda: not window._subject_scans)
    timer.stop()
    assert threads and threads[0] != threading.get_ident()
    gaps = [b - a for a, b in zip(ticks, ticks[1:])]
    assert len(ticks) >= 15 and max(gaps) < 0.25
    assert not dialog.is_reading()
    assert [dialog.list_widget.item(i).text() for i in range(dialog.list_widget.count())] == ["01", "02", "03"]
    assert dialog.ok_button.isEnabled() and dialog.chk_all.isChecked()
    dialog.chk_all.setChecked(False)
    dialog.list_widget.item(0).setSelected(True)
    dialog.list_widget.item(2).setSelected(True)
    dialog.accept()
    flush(qapp)
    assert window.calc_jobs_table.cellWidget(0, 2).text() == "01,03"


def test_the_choice_already_made_is_selected_when_the_list_arrives(qapp, window, tmp_path):
    path = dataset(tmp_path / "ds")
    window._add_dataset_path(str(path))
    window.calc_jobs_table.cellWidget(0, 2).setText("02")
    dialog = open_selector(qapp, window, path)
    wait_until(qapp, lambda: not window._subject_scans)
    assert not dialog.chk_all.isChecked()
    assert [i.text() for i in dialog.list_widget.selectedItems()] == ["02"]


@pytest.mark.parametrize("case", ["missing", "empty"])
def test_a_dataset_that_cannot_be_read_is_said_in_a_sentence(qapp, window, tmp_path, case):
    path = tmp_path / "ds"
    if case == "empty":
        dataset(path, subjects=())
    dialog = open_selector(qapp, window, path)
    wait_until(qapp, lambda: not window._subject_scans)
    expected = {"missing": f"The subjects of ds could not be read: the folder {path} does not exist.",
                "empty": "No subjects were found in ds."}[case]
    assert dialog.pages.currentWidget() is dialog.message_label
    assert dialog.message_label.text() == expected
    assert not dialog.ok_button.isEnabled()
    dialog.reject()
    flush(qapp)
    assert window.calc_jobs_table.cellWidget(0, 2).text() == "all"


def test_cancelling_while_it_reads_leaves_the_row_as_it_was(qapp, window, tmp_path, monkeypatch):
    path = dataset(tmp_path / "ds")
    slowed(monkeypatch, 0.5)
    dialog = open_selector(qapp, window, path)
    dialog.reject()   # deleted on close, before the scan ends
    flush(qapp)
    wait_until(qapp, lambda: not window._subject_scans)
    flush(qapp)
    assert window.calc_jobs_table.cellWidget(0, 2).text() == "all"
