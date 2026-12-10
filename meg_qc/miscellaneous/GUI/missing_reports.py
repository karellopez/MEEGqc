"""The plotting tab asks once about the dataset reports a multi-dataset report needs (decision 16, M3.3c3).

A multi-dataset report links to each dataset's own report. Before a run that builds it (without the dataset reports
in the same run), :func:`ask_then` finds the dataset reports that are missing or older than their calculation on a
QThread (:class:`_FindThread`; it reads each dataset's outputs, seconds on many or large datasets, never on the GUI
thread and never on the thread pool: CLAUDE.md guard 8b), and when there are any shows one dialog listing them, each
with its modality, why it is built and about how long it takes, and the total: "Build them" (the run builds them
first, into each dataset's own reports folder, or beside the multi-dataset report when that folder cannot be
written) or "Continue without" (the report lists those datasets without a link, with the command that builds each
one's report). Cancel runs nothing. With none missing the run starts at once.
"""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence

from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QListWidget, QVBoxLayout, QWidget

from meg_qc.timing import format_duration

#: What each state of a dataset report is called in the list.
WHY = {"missing": "no dataset report", "older": "older than its calculation"}
#: The dialog's buttons.
BUILD, WITHOUT = "Build them", "Continue without"


class _FindThread(QThread):
    """Finds the missing dataset reports off the GUI thread (:func:`meg_qc.report.multi_build.missing_reports`)."""

    found = pyqtSignal(object)   # the missing reports (a list of multi_build.Missing)
    failed = pyqtSignal(str)

    def __init__(self, dataset_paths: Sequence[str], bases, output_layout: str, analysis_mode: str,
                 analysis_id: Optional[str]):
        super().__init__()
        self._args = (list(dataset_paths), bases, output_layout, analysis_mode, analysis_id)

    def run(self):
        from meg_qc.report.multi_build import missing_reports

        try:
            self.found.emit(missing_reports(*self._args))
        except Exception as exc:
            self.failed.emit(str(exc) or type(exc).__name__)


def lines_of(missing) -> List[str]:
    """One line per dataset report to build: the dataset, its modality, why, and about how long it takes."""
    return [f"{m.name} ({m.modality.upper()}, {m.recordings} recordings): {WHY.get(m.state, m.state)}, about "
            f"{format_duration(m.seconds)}" for m in missing]


def question(missing) -> str:
    """The sentence above the list."""
    total = sum(m.seconds for m in missing)
    return (f"The multi-dataset report links to each dataset's own report; {len(missing)} of them "
            f"{'is' if len(missing) == 1 else 'are'} missing or older than {'its' if len(missing) == 1 else 'their'} "
            f"calculation. Building {'it' if len(missing) == 1 else 'them'} first takes about "
            f"{format_duration(total)}. Without them, the report lists those datasets without a link, with the "
            "command that builds each one's report.")


class MissingReportsDialog(QDialog):
    """The one question: the dataset reports to build, "Build them" or "Continue without" (Cancel runs nothing)."""

    def __init__(self, missing, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("Dataset reports")
        self.choice: Optional[bool] = None
        lay = QVBoxLayout(self)
        text = QLabel(question(missing), self)
        text.setWordWrap(True)
        lay.addWidget(text)
        listing = QListWidget(self)
        listing.addItems(lines_of(missing))
        lay.addWidget(listing)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel, self)
        self.build_button = buttons.addButton(BUILD, QDialogButtonBox.ButtonRole.AcceptRole)
        self.without_button = buttons.addButton(WITHOUT, QDialogButtonBox.ButtonRole.ActionRole)
        self.build_button.clicked.connect(lambda: self._chosen(True))
        self.without_button.clicked.connect(lambda: self._chosen(False))
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        self.build_button.setDefault(True)

    def _chosen(self, build: bool) -> None:
        self.choice = build
        self.accept()


def ask_then(parent: QWidget, dataset_paths: Sequence[str], derivatives_dir: Optional[str], output_layout: str,
             profile: tuple, start: Callable[[bool], None]) -> None:
    """Find the missing dataset reports on a QThread, ask once when there are any, then ``start(build)``: True to
    build them first, False to continue without; nothing when the question is canceled. ``profile``: the analysis
    mode and id the run reads."""
    bases = [derivatives_dir] * len(dataset_paths) if derivatives_dir else None
    thread = _FindThread(dataset_paths, bases, output_layout, *profile)
    thread.setParent(parent)   # kept alive until it has run; deleted after
    thread.found.connect(lambda missing: _answer(parent, missing, start))
    thread.failed.connect(lambda _why: start(True))
    thread.finished.connect(thread.deleteLater)
    thread.start()


def _answer(parent: QWidget, missing, start: Callable[[bool], None]) -> None:
    if not missing:
        start(True)
        return
    dialog = MissingReportsDialog(missing, parent)
    dialog.exec()
    choice = dialog.choice
    dialog.deleteLater()   # a one-use dialog is deleted (CLAUDE.md guard 8g)
    if choice is not None:
        start(choice)


__all__ = ["BUILD", "MissingReportsDialog", "WITHOUT", "ask_then", "lines_of", "question"]
