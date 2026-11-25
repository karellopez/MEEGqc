"""The two typefaces MEEGqc draws its windows in, bundled with it.

Inter for the interface and JetBrains Mono NL for logs, the Live terminal and
command output, shipped under ``assets/fonts`` (SIL Open Font License) and
registered with Qt before the first window is built, so MEEGqc looks the
same on macOS, Windows and Linux. Before this the Live terminal named a font
per system (Menlo, Consolas, DejaVu Sans Mono), and the log panel took
whatever the system called its fixed-width font.

The monospace font is the NL ("no ligatures") build of JetBrains Mono: the
standard build joins "->", ">=", "!=" and similar pairs into one symbol, so a
log would show "mne≥1.6" where pip wrote "mne>=1.6". Logs show the
characters that were written.

Both follow the system's font size: the interface keeps the size the system
gives the application, and monospace text is set slightly smaller than it, as
code is read beside prose.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from PyQt6.QtGui import QFont, QFontDatabase
from PyQt6.QtWidgets import QApplication

log = logging.getLogger(__name__)

#: The interface typeface.
UI_FAMILY = "Inter"
#: The typeface for logs, the Live terminal and command output (no ligatures).
MONO_FAMILY = "JetBrains Mono NL"
#: Where the font files live.
FONT_DIR = Path(__file__).parent / "assets" / "fonts"
#: Monospace text relative to the interface's size.
MONO_SCALE = 0.92

def load() -> bool:
    """Register the bundled fonts with Qt unless both families are already
    there. True when both are available; a file that cannot be registered
    leaves the system's own font in its place rather than failing.

    Qt is asked each time rather than a flag kept here: fonts registered for
    one QApplication are gone when it is destroyed, and a process can build
    another (the test suite does, one per test file)."""
    wanted = {UI_FAMILY, MONO_FAMILY}
    if wanted <= set(QFontDatabase.families()):
        return True
    for path in sorted(FONT_DIR.glob("*.ttf")):
        if QFontDatabase.addApplicationFont(str(path)) < 0:
            log.warning("could not register the font %s", path.name)
    return wanted <= set(QFontDatabase.families())


def apply_to(app: QApplication) -> None:
    """Make Inter the application's font, at the size the system gives it."""
    if not load():
        return
    size = app.font().pointSizeF()
    font = QFont(UI_FAMILY)
    font.setStyleHint(QFont.StyleHint.SansSerif)
    if size > 0:
        font.setPointSizeF(size)
    app.setFont(font)


def mono_font(reference: Optional[QFont] = None) -> QFont:
    """JetBrains Mono NL sized from ``reference`` (default: the application's
    font), slightly smaller than it."""
    load()
    reference = reference or QApplication.font()
    font = QFont(MONO_FAMILY)
    font.setStyleHint(QFont.StyleHint.Monospace)
    font.setFixedPitch(True)
    if reference.pointSizeF() > 0:
        font.setPointSizeF(round(reference.pointSizeF() * MONO_SCALE, 1))
    elif reference.pixelSize() > 0:
        font.setPixelSize(max(9, round(reference.pixelSize() * MONO_SCALE)))
    return font
