"""The main window's log: what a run says, as it says it.

The panel shows the GUI's own messages and, from every running task,
MEEGqc's messages and every warning and error (the libraries' own chatter
stays in the Live terminal window). Lines are coloured by level with tones
taken from the active palette; a filter shows all lines, warnings and errors,
or errors only, and beside it the panel counts them. When a run writes its
log file (``meg_qc.logs``: "Log written to ..."), **Open log** opens it.

Levels come from :func:`meg_qc.logs.level_of`, the function the log files
use, so the panel and the files always agree on what is a warning.
"""
from __future__ import annotations

import collections
import re
import time
from pathlib import Path
from typing import Deque, List, Tuple

from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtGui import (
    QColor, QDesktopServices, QFontDatabase, QPalette, QSyntaxHighlighter, QTextCharFormat,
)
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QHBoxLayout, QLabel, QMenu, QPlainTextEdit, QPushButton,
    QSizePolicy, QVBoxLayout, QWidget,
)

from meg_qc.logs import clean, level_of

#: Lines kept (older ones are dropped, like a terminal's scrollback).
MAX_LINES = 20000

_LOG_WRITTEN = re.compile(r"Log written to (.+?\.log)\s*$")
_MEEGQC_LINE = re.compile(r"^\s*_{2,3}MEG_?[Qq][Cc]_{2,3}:|^\[(Calculation|Plotting|GQI|Run ALL)\]")
_STAMP = re.compile(r"^\[\d\d:\d\d:\d\d\] ")

#: The filter: what it is called, the lowest level it shows.
_FILTERS = (("All lines", "INFO"), ("Warnings and errors", "WARNING"), ("Errors only", "ERROR"))
_RANK = {"DEBUG": 0, "INFO": 1, "WARNING": 2, "ERROR": 3}


def _is_dark(palette: QPalette) -> bool:
    return palette.color(QPalette.ColorRole.Window).lightness() < 128


def level_colours(palette: QPalette) -> Tuple[QColor, QColor, QColor]:
    """Warning, error and time-stamp colours for a palette: an amber and a
    red that read on its base colour, and its dimmed text."""
    dark = _is_dark(palette)
    warning = QColor("#E8B04B") if dark else QColor("#9A5B00")
    error = QColor("#FF7A70") if dark else QColor("#C0261D")
    stamp = palette.color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text)
    return warning, error, stamp


class _LevelHighlighter(QSyntaxHighlighter):
    """Colours each line by its level, and its time stamp dimmed."""

    def __init__(self, document, palette: QPalette):
        super().__init__(document)
        self.set_palette(palette)

    def set_palette(self, palette: QPalette) -> None:
        warning, error, stamp = level_colours(palette)
        self._formats = {}
        for level, colour in (("WARNING", warning), ("ERROR", error)):
            fmt = QTextCharFormat()
            fmt.setForeground(colour)
            self._formats[level] = fmt
        self._stamp = QTextCharFormat()
        self._stamp.setForeground(stamp)
        self.rehighlight()

    def highlightBlock(self, text: str) -> None:
        match = _STAMP.match(text)
        body_start = match.end() if match else 0
        level = level_of(text[body_start:])
        if level in self._formats:
            self.setFormat(body_start, len(text) - body_start, self._formats[level])
        if match:
            self.setFormat(0, body_start, self._stamp)


class LogPanel(QWidget):
    """The log area of the main window (see the module's description)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._lines: Deque[Tuple[str, str]] = collections.deque(maxlen=MAX_LINES)
        self._counts = {"WARNING": 0, "ERROR": 0}
        self._partial = ""
        self._min_level = "INFO"
        self._log_files: List[Path] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 2)
        header.setSpacing(6)
        self.title = QLabel("Log:")
        header.addWidget(self.title)
        self.filter = QComboBox()
        for label, level in _FILTERS:
            self.filter.addItem(label, level)
        self.filter.setToolTip("Which lines to show. Every line is kept; the log file "
                               "a run writes has them all.")
        self.filter.currentIndexChanged.connect(
            lambda _i: self.set_min_level(self.filter.currentData()))
        header.addWidget(self.filter)
        self.summary = QLabel("")
        self.summary.setTextFormat(Qt.TextFormat.RichText)
        header.addWidget(self.summary)
        header.addStretch(1)
        self.open_button = QPushButton("Open log")
        self.open_button.setToolTip("The log file a run writes beside its results appears "
                                    "here when the run ends.")
        self.open_button.setEnabled(False)
        menu = QMenu(self.open_button)
        self._open_action = menu.addAction("Open the log file", self.open_latest)
        self._folder_action = menu.addAction("Show the logs folder", self.show_folder)
        self.open_button.setMenu(menu)
        header.addWidget(self.open_button)
        self.header_layout = header
        layout.addLayout(header)

        self.view = QPlainTextEdit()
        self.view.setReadOnly(True)
        self.view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.view.setMaximumBlockCount(MAX_LINES)
        self.view.setPlaceholderText("Messages, warnings and errors of the tasks you run appear here.")
        self.view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._apply_font()
        self._highlighter = _LevelHighlighter(self.view.document(), self.palette())
        layout.addWidget(self.view, 1)
        self._refresh_counts()

    # ── what goes in ────────────────────────────────────────────────────
    def message(self, text: str) -> None:
        """A message of the GUI itself, time-stamped."""
        self._add([f"[{time.strftime('%H:%M:%S')}] {text}"])

    def feed(self, chunk: str) -> None:
        """Output of a running task. Lines may arrive in pieces; MEEGqc's
        messages and every warning and error are shown, the rest stays in
        the Live terminal window."""
        text = self._partial + (chunk or "")
        *complete, self._partial = text.replace("\r\n", "\n").split("\n")
        shown = []
        for raw in complete:
            raw = raw.rsplit("\r", 1)[-1]
            if not raw.strip():
                continue
            written = _LOG_WRITTEN.search(raw)
            if written:
                self._remember_log(Path(written.group(1).strip()))
            if _MEEGQC_LINE.match(raw) or level_of(raw) != "INFO":
                shown.append(f"[{time.strftime('%H:%M:%S')}] {clean(raw)}")
        if shown:
            self._add(shown)

    def _add(self, lines: List[str]) -> None:
        visible = []
        for line in lines:
            level = level_of(_STAMP.sub("", line))
            self._lines.append((level, line))
            if level in self._counts:
                self._counts[level] += 1
            if _RANK[level] >= _RANK[self._min_level]:
                visible.append(line)
        if visible:
            bar = self.view.verticalScrollBar()
            at_end = bar.value() >= bar.maximum() - 2
            self.view.appendPlainText("\n".join(visible))
            if at_end:
                bar.setValue(bar.maximum())
        self._refresh_counts()

    def clear(self) -> None:
        self._lines.clear()
        self._counts = {"WARNING": 0, "ERROR": 0}
        self.view.clear()
        self._refresh_counts()

    # ── filter ──────────────────────────────────────────────────────────
    def set_min_level(self, level: str) -> None:
        self._min_level = level
        index = self.filter.findData(level)
        if index >= 0 and index != self.filter.currentIndex():
            self.filter.blockSignals(True)
            self.filter.setCurrentIndex(index)
            self.filter.blockSignals(False)
        lines = [text for lv, text in self._lines if _RANK[lv] >= _RANK[level]]
        self.view.setPlainText("\n".join(lines))
        self.view.verticalScrollBar().setValue(self.view.verticalScrollBar().maximum())

    def visible_text(self) -> str:
        return self.view.toPlainText()

    def counts(self) -> dict:
        return dict(self._counts)

    def _refresh_counts(self) -> None:
        """The counts beside the filter, in the colours the lines have."""
        warnings, errors = self._counts["WARNING"], self._counts["ERROR"]
        warning_colour, error_colour, _ = level_colours(self.palette())
        parts = []
        if errors:
            parts.append(f'<span style="color:{error_colour.name()}">'
                         f'{errors} error{"s" if errors != 1 else ""}</span>')
        if warnings:
            parts.append(f'<span style="color:{warning_colour.name()}">'
                         f'{warnings} warning{"s" if warnings != 1 else ""}</span>')
        self.summary.setText(", ".join(parts))

    # ── log files ───────────────────────────────────────────────────────
    def _remember_log(self, path: Path) -> None:
        if path not in self._log_files:
            self._log_files.append(path)
        self.open_button.setEnabled(True)
        self.open_button.setToolTip(f"Last log: {path}")

    def log_files(self) -> List[Path]:
        return list(self._log_files)

    def open_latest(self) -> None:
        if self._log_files:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._log_files[-1])))

    def show_folder(self) -> None:
        if self._log_files:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._log_files[-1].parent)))

    # ── look ────────────────────────────────────────────────────────────
    def _apply_font(self) -> None:
        """The system's fixed-width font at the application's text size."""
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        app_font = QApplication.font()
        if app_font.pointSizeF() > 0:
            font.setPointSizeF(app_font.pointSizeF() * 0.92)
        elif app_font.pixelSize() > 0:
            font.setPixelSize(max(9, round(app_font.pixelSize() * 0.92)))
        self.view.setFont(font)

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() in (event.Type.PaletteChange, event.Type.ApplicationPaletteChange):
            highlighter = getattr(self, "_highlighter", None)
            if highlighter is not None:
                highlighter.set_palette(self.palette())
                self._refresh_counts()
        elif event.type() in (event.Type.FontChange, event.Type.ApplicationFontChange):
            if getattr(self, "view", None) is not None:
                self._apply_font()
