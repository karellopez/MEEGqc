"""No em dash and no en dash in what MEEGqc writes for a user to read
(MEEGQC_NEXT_ROUND_PLAN M3.0): a sentence takes a colon, a period, a comma
or parentheses, and a range is written with a hyphen ("1-40 Hz").

Every string literal of the package is read (messages, logs, report texts
and HTML, labels, tooltips, help texts, column descriptions, and the
docstrings too: some are shown, as ``--help`` texts, and the rest cost
nothing to keep plain), and so are its settings files, whose comments the
settings editor shows. Comments in the code are not read. Nothing is allowed
by name.
"""

from __future__ import annotations

import io
import tokenize
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1] / "meg_qc"
DASHES = {"\u2014": "em dash", "\u2013": "en dash"}
#: The tokens a string literal is made of (Python 3.12 splits an f-string
#: into parts; 3.11 keeps it one STRING token).
STRING_TOKENS = {tokenize.STRING} | ({tokenize.FSTRING_MIDDLE} if hasattr(tokenize, "FSTRING_MIDDLE") else set())


def dashes_in_strings(source: str):
    """``(line, what, the string's start)`` of every dash in a string
    literal of ``source`` (comments are not read)."""
    out = []
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type not in STRING_TOKENS:
            continue
        for dash, what in DASHES.items():
            if dash in token.string:
                out.append((token.start[0], what, token.string[:60]))
    return out


def test_the_reader_finds_a_dash_in_a_string_and_not_in_a_comment():
    em, en = "\u2014", "\u2013"
    source = (f'x = "a {em} b"  # c {em} d\n'
              f'y = f"{{x}} {en} {{x}}"\n'
              f'# e {em} f\n'
              f'def f():\n    """g {em} h."""\n')
    assert [(line, what) for line, what, _ in dashes_in_strings(source)] == [
        (1, "em dash"), (2, "en dash"), (5, "em dash")]


@pytest.mark.parametrize("path", sorted(PACKAGE.rglob("*.py")), ids=lambda p: p.relative_to(PACKAGE).as_posix())
def test_no_string_of_the_package_holds_a_dash(path):
    found = dashes_in_strings(path.read_text(encoding="utf-8"))
    assert not found, "\n".join(f"{path.relative_to(PACKAGE.parent)}:{line}: an {what} in {text!r}"
                                for line, what, text in found)


@pytest.mark.parametrize("path", sorted(PACKAGE.rglob("*.ini")), ids=lambda p: p.relative_to(PACKAGE).as_posix())
def test_no_settings_file_holds_a_dash(path):
    lines = [(n, what) for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
             for dash, what in DASHES.items() if dash in line]
    assert not lines, f"{path.relative_to(PACKAGE.parent)}: " + ", ".join(f"line {n}: an {w}" for n, w in lines)
