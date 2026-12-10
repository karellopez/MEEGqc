"""M3.2a: the explanations of the figures (``meg_qc.plotting.explanations``).

One module holds what every figure shows, how to read it, what a problem looks
like and the settings that change it. Checked here: every explanation has its
four parts, each of one to three sentences; every function it names as
computing what its figure draws imports; every setting it names exists where
MEEGqc reads it from; its texts hold no banned word, no em or en dash, no
British spelling or misspelling codespell knows, and spell out every acronym
the first time they use it; the module gives every explanation as plain data
and nothing of Qt or plotly.
"""
from __future__ import annotations

import ast
import configparser
import importlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from meg_qc.plotting import explanations
from meg_qc.plotting.explanations import EXPLANATIONS, PARTS

PACKAGE = Path(explanations.__file__).resolve().parents[1]
#: Where settings are read from: the settings file, the internal settings and
#: a plugin's settings (its own section of the settings file).
SETTINGS_FILES = [PACKAGE / "settings" / "settings.ini", PACKAGE / "settings" / "settings_internal.ini",
                  *sorted((PACKAGE / "plugins").glob("*/settings.ini"))]
#: Words the documentation does not use (MEGQC_DOCS_CONTEXT section 6).
BANNED = ("burden", "spectral content", "footprint", "cohort")
#: Each acronym and what it stands for, written out the first time an
#: explanation uses it.
ACRONYMS = {"STD": "standard deviation", "PtP": "peak-to-peak amplitude", "PSD": "power spectral density",
            "ECG": "electrocardiogram", "EOG": "electrooculogram", "cHPI": "continuous head localization",
            "GQI": "Global Quality Index", "ICA": "independent component analysis", "FD": "framewise displacement"}
#: A setting named in a text: [Section] key.
SETTING = re.compile(r"\[([A-Za-z_]+)\] ([A-Za-z_][A-Za-z0-9_]*)")


def _text(e) -> str:
    return " ".join(getattr(e, field) for field, _heading in PARTS)


def _known_settings() -> set:
    known = set()
    for path in SETTINGS_FILES:
        parser = configparser.ConfigParser(inline_comment_prefixes=None)
        parser.optionxform = str
        parser.read(path, encoding="utf-8")
        known |= {(section, key) for section in parser.sections() for key in parser[section]}
    return known


@pytest.mark.parametrize("ident", sorted(EXPLANATIONS))
def test_an_explanation_has_its_four_parts_each_of_one_to_three_sentences(ident):
    e = explanations.explanation(ident)
    assert e.id == ident and e.levels
    for field, _heading in PARTS:
        text = getattr(e, field)
        assert text.strip(), (ident, field)
        sentences = [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\[])", text.strip()) if s]
        assert 1 <= len(sentences) <= 3, (ident, field, len(sentences), sentences)
        assert text == text.strip() and "  " not in text, (ident, field)


def test_the_parts_and_their_headings():
    assert [heading for _field, heading in PARTS] == [
        "What it shows", "How to read it", "What a problem looks like", "Settings that change it"]


@pytest.mark.parametrize("ident", sorted(EXPLANATIONS))
def test_every_function_named_as_computing_the_figure_imports(ident):
    e = explanations.explanation(ident)
    assert e.computed_by, ident
    for path in e.computed_by:
        module, name = path.rsplit(".", 1)
        assert callable(getattr(importlib.import_module(module), name)), path


@pytest.mark.parametrize("ident", sorted(EXPLANATIONS))
def test_every_setting_named_exists_where_it_is_read(ident):
    named = SETTING.findall(_text(explanations.explanation(ident)))
    missing = sorted(set(named) - _known_settings())
    assert not missing, (ident, missing)


def test_the_settings_part_names_a_setting_or_says_none_changes_it():
    for e in EXPLANATIONS.values():
        assert SETTING.search(e.settings) or "No setting changes it" in e.settings, e.id


def test_a_misnamed_setting_is_found():
    assert ("STD", "std_level") not in _known_settings() and ("STD", "std_lvl") in _known_settings()


@pytest.mark.parametrize("ident", sorted(EXPLANATIONS))
def test_no_banned_word_and_no_dash(ident):
    text = _text(explanations.explanation(ident)).lower()
    assert not [word for word in BANNED if word in text], ident
    assert "\u2014" not in text and "\u2013" not in text, ident


def _without_settings(text: str) -> str:
    """A text without the settings it names ([ECG] gaussian_sigma names a
    section, not the acronym)."""
    return SETTING.sub("SETTING", text)


@pytest.mark.parametrize("ident", sorted(EXPLANATIONS))
def test_every_acronym_is_written_out_the_first_time_it_is_used(ident):
    text = _without_settings(_text(explanations.explanation(ident)))
    for acronym, words in ACRONYMS.items():
        first = re.search(rf"(?<![A-Za-z]){re.escape(acronym)}(?![A-Za-z])", text)
        if first is None:
            continue
        written_out = f"{words} ({acronym})"
        assert text[first.start() - len(words) - 2:first.end() + 1] == written_out, (ident, acronym)


def test_the_acronym_check_finds_an_acronym_not_written_out():
    text = "The STD of a channel, then the standard deviation (STD)."
    first = re.search(r"(?<![A-Za-z])STD(?![A-Za-z])", text)
    assert text[first.start() - len("standard deviation") - 2:first.end() + 1] != "standard deviation (STD)"


def _codespell_words():
    """Codespell's dictionaries as MEEGqc runs them (pyproject: clear, rare
    and en-GB_to_en-US): every misspelling and British form it knows."""
    codespell = pytest.importorskip("codespell_lib")
    data = Path(codespell.__file__).parent / "data"
    words = {}
    for name in ("dictionary.txt", "dictionary_rare.txt", "dictionary_en-GB_to_en-US.txt"):
        for line in (data / name).read_text(encoding="utf-8").splitlines():
            if "->" in line:
                wrong, right = line.split("->", 1)
                words[wrong.strip().lower()] = right.strip()
    return words


def test_us_spelling_and_no_misspelling_codespell_knows():
    words = _codespell_words()
    found = []
    for e in EXPLANATIONS.values():
        for word in re.findall(r"[\w\-'\u2019]+", _text(e)):  # codespell's own word pattern
            if word.lower() in words:
                found.append((e.id, word, words[word.lower()]))
    assert not found, found
    british = ("locali" + "sation", "arte" + "fact")  # spelled apart so codespell does not flag this file
    assert all(word in words for word in british), "the British forms are in the dictionaries read"


def test_every_explanation_as_plain_data_for_the_documentation():
    data = explanations.every_explanation()
    assert [d["id"] for d in data] == list(EXPLANATIONS)
    assert json.loads(json.dumps(data)) == [dict(d, levels=list(d["levels"]), computed_by=list(d["computed_by"]))
                                            for d in data]
    assert set(data[0]) == {"id", "levels", "shows", "read", "problem", "settings", "computed_by"}


def test_an_id_without_an_explanation_raises():
    with pytest.raises(KeyError):
        explanations.explanation("no_such_figure")


def test_the_module_is_data_only_and_imports_nothing_of_qt_or_plotly():
    """The explanations and the dataset and multi-dataset levels' (their data modules, 3.3c2 and 3.3c3) import nothing
    but each other and the standard library's typing and dataclasses."""
    from meg_qc.plotting import explanations_dataset, explanations_multi

    for module in (explanations, explanations_dataset, explanations_multi):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)} | {
            alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        assert imported <= {"__future__", "dataclasses", "typing", "meg_qc.plotting.explanations_dataset",
                            "meg_qc.plotting.explanations_multi"}, imported
    code = ("import sys; import meg_qc.plotting.explanations; "
            "print(sorted(m for m in sys.modules if m.split('.')[0] in ('PyQt6', 'plotly', 'numpy')))")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.replace("'", '"')) == []
