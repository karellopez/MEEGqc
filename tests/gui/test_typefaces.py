"""The bundled typefaces: registered, used by the windows, shipped with the package."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytestmark = pytest.mark.gui


@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication
    yield QApplication.instance() or QApplication([])


def test_both_typefaces_are_bundled_with_their_licenses():
    from meg_qc.miscellaneous.GUI import typefaces
    names = {p.name for p in typefaces.FONT_DIR.iterdir()}
    assert {"Inter-Regular.ttf", "Inter-SemiBold.ttf",
            "JetBrainsMonoNL-Regular.ttf", "JetBrainsMonoNL-Bold.ttf"} <= names
    assert {"Inter-OFL.txt", "JetBrainsMono-OFL.txt", "README.md"} <= names
    # The ligature build is not shipped beside the NL one.
    assert not {"JetBrainsMono-Regular.ttf", "JetBrainsMono-Bold.ttf"} & names


def test_both_typefaces_register(qapp):
    from PyQt6.QtGui import QFontDatabase
    from meg_qc.miscellaneous.GUI import typefaces
    assert typefaces.load()
    families = set(QFontDatabase.families())
    assert typefaces.UI_FAMILY in families and typefaces.MONO_FAMILY in families


def test_the_fonts_are_registered_again_for_an_application_without_them(qapp):
    """Fonts registered for one QApplication are gone with it; a process that
    builds another (the test suite does) must not be told they are there."""
    from PyQt6.QtGui import QFontDatabase
    from meg_qc.miscellaneous.GUI import typefaces
    assert typefaces.load()
    QFontDatabase.removeAllApplicationFonts()
    assert typefaces.load()
    families = set(QFontDatabase.families())
    assert typefaces.UI_FAMILY in families and typefaces.MONO_FAMILY in families


def test_the_interface_keeps_the_systems_size(qapp):
    from meg_qc.miscellaneous.GUI import typefaces
    size = qapp.font().pointSizeF()
    typefaces.apply_to(qapp)
    assert qapp.font().family() == "Inter"
    assert qapp.font().pointSizeF() == pytest.approx(size)


def test_monospace_text_is_jetbrains_mono_nl_a_little_smaller(qapp):
    from PyQt6.QtGui import QFont, QFontInfo
    from meg_qc.miscellaneous.GUI import typefaces
    reference = QFont("Inter")
    reference.setPointSizeF(13.0)
    mono = typefaces.mono_font(reference)
    assert QFontInfo(mono).family() == "JetBrains Mono NL"
    assert mono.pointSizeF() == pytest.approx(13.0 * typefaces.MONO_SCALE, abs=0.1)


def _glyphs(font, text):
    """The glyphs Qt shapes ``text`` into with ``font``: (family, glyph index) pairs."""
    from PyQt6.QtGui import QTextLayout
    layout = QTextLayout(text, font)
    layout.beginLayout()
    layout.createLine()
    layout.endLayout()
    return [(run.rawFont().familyName(), index)
            for run in layout.glyphRuns() for index in run.glyphIndexes()]


@pytest.mark.parametrize("bold", [False, True], ids=["regular", "bold"])
@pytest.mark.parametrize("text", ["->", ">=", "<=", "!=", "==", "...", "::",
                                  "mne>=1.6", "X -> Y"])
def test_monospace_text_shows_the_characters_that_were_written(qapp, text, bold):
    """No programming ligatures: pip's "mne>=1.6" must not read "mne≥1.6", nor
    "X -> Y" show an arrow. Shaped together, the characters are the same glyphs
    as each one shaped alone."""
    from meg_qc.miscellaneous.GUI import typefaces
    font = typefaces.mono_font()
    font.setBold(bold)
    together = _glyphs(font, text)
    one_by_one = [glyph for char in text for glyph in _glyphs(font, char)]
    assert {family for family, _index in together} == {typefaces.MONO_FAMILY}
    assert together == one_by_one


def test_the_log_and_the_live_terminal_use_the_bundled_monospace(qapp):
    from PyQt6.QtGui import QFontInfo
    from meg_qc.miscellaneous.GUI.log_panel import LogPanel
    from meg_qc.miscellaneous.GUI.output_monitoring.live_terminal import LiveTerminalDialog
    panel = LogPanel()
    terminal = LiveTerminalDialog()
    try:
        assert QFontInfo(panel.view.font()).family() == "JetBrains Mono NL"
        assert QFontInfo(terminal.output.font()).family() == "JetBrains Mono NL"
    finally:
        panel.deleteLater()
        terminal.deleteLater()
