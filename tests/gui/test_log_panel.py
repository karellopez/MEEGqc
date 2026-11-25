"""The main window's log panel (meg_qc/miscellaneous/GUI/log_panel.py), offscreen."""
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


@pytest.fixture
def panel(qapp):
    from meg_qc.miscellaneous.GUI.log_panel import LogPanel
    p = LogPanel()
    yield p
    p.deleteLater()


RUN = (
    "___MEGqc___: DS path: /data/ds\n"
    "Filtering raw data in 1 contiguous segment\n"            # MNE chatter: Live terminal only
    "___MEGqc___: Starting ECG...\n"
    "___MEGqc___: MEGnet gave no EOG reference: no component was classified as blink.\n"
    "___MEGqc___: Metric 'PSD' FAILED - subject will continue without this metric.\n"
    "ValueError: boom\n"
    "___MEGqc___: Log written to /data/ds/derivatives/MEEGqc/logs/2026-11-19_101010_calculation.log\n"
)


def test_meegqc_messages_warnings_and_errors_are_shown_library_chatter_is_not(panel):
    panel.feed(RUN)
    text = panel.visible_text()
    assert "Starting ECG..." in text and "DS path" in text
    assert "MEGnet gave no EOG reference" in text and "ValueError: boom" in text
    assert "Filtering raw data" not in text
    assert "___MEGqc___" not in text            # the prefix is dropped
    assert panel.counts() == {"WARNING": 1, "ERROR": 2}


def test_lines_split_across_pieces_are_joined(panel):
    panel.feed("___MEGqc___: Star")
    assert panel.visible_text() == ""
    panel.feed("ting STD...\n___MEGqc___: Warning: care")
    assert panel.visible_text().endswith("Starting STD...")
    panel.feed("ful\n")
    assert panel.visible_text().endswith("Warning: careful")


def test_the_filter_shows_warnings_and_errors_or_errors_only(panel):
    panel.feed(RUN)
    panel.message("Calculation finished in 12.0s.")
    panel.set_min_level("WARNING")
    shown = panel.visible_text()
    assert "Starting ECG" not in shown and "finished" not in shown
    assert "MEGnet gave no EOG reference" in shown and "FAILED" in shown
    panel.filter.setCurrentIndex(panel.filter.findData("ERROR"))
    shown = panel.visible_text()
    assert "MEGnet gave no EOG" not in shown and "ValueError: boom" in shown
    panel.set_min_level("INFO")
    assert "finished in 12.0s" in panel.visible_text()


def test_the_counts_are_shown_in_words(panel):
    panel.feed(RUN)
    assert "2 errors" in panel.summary.text() and "1 warning<" in panel.summary.text()


def test_the_run_log_file_can_be_opened(panel, monkeypatch):
    from PyQt6.QtGui import QDesktopServices
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", staticmethod(lambda url: opened.append(url.toLocalFile())))
    assert not panel.open_button.isEnabled()
    panel.feed(RUN)
    assert panel.open_button.isEnabled()
    path = Path("/data/ds/derivatives/MEEGqc/logs/2026-11-19_101010_calculation.log")
    assert panel.log_files() == [path]
    panel.open_latest()
    panel.show_folder()
    # Compared as paths: a URL's local file uses "/", str(Path) on Windows "\".
    assert [Path(p) for p in opened] == [path, path.parent]


def test_a_theme_change_recolors_the_levels(panel, qapp):
    from PyQt6.QtGui import QColor, QPalette
    from meg_qc.miscellaneous.GUI.log_panel import level_colors
    dark, light = QPalette(), QPalette()
    dark.setColor(QPalette.ColorRole.Window, QColor("#202020"))
    light.setColor(QPalette.ColorRole.Window, QColor("#f4f4f4"))
    assert level_colors(dark)[0] != level_colors(light)[0]
    panel.feed(RUN)
    panel.setPalette(light)       # repaints without raising, keeps the text
    assert "MEGnet gave no EOG" in panel.visible_text()


def test_the_main_window_shows_task_output_in_its_log(qapp):
    from PyQt6.QtCore import QObject, pyqtSignal
    from meg_qc.miscellaneous.GUI.megqcGUI import MainWindow

    class FakeWorker(QObject):
        output_ready = pyqtSignal(str)

    w = MainWindow()
    try:
        worker = FakeWorker()
        w._wire_worker_output(worker)
        worker.output_ready.emit("___MEGqc___: Head positions not estimated. No cHPI.\n")
        w._log("Calculation finished in 3.0s.")
        text = w.log_panel.visible_text()
        assert "Head positions not estimated" in text and "Calculation finished" in text
        assert w.log_panel.counts()["WARNING"] == 1
    finally:
        w.close()
