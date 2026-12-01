"""The sections the report page being built holds (the report option
``sections``), and what the page says of its options.

A dataset-level page is built one at a time (as its figures are,
:func:`meg_qc.plotting.lazy_figures.start_page`): :func:`start` sets the
sections the page builds, and the code that builds a section of a metric
family asks :func:`builds`, or keeps the parts of a list that are built with
:func:`kept`, before it builds anything, so a section left out costs nothing.
Each page module maps its own labels to the families
(:data:`meg_qc.plotting.report_options.SECTIONS`) in one place
(``SECTION_OF``); a label it does not map is the page's frame, always built.

:func:`note_html` is what a page built with any option that is not its
default says near its top: the sections it leaves out (when it leaves any
out) and the options it was built with.
"""
from __future__ import annotations

import html
from typing import Callable, Iterable, List, Mapping, Optional

from meg_qc.plotting.report_flags import given, shown
from meg_qc.plotting.report_options import SECTIONS, ReportOptions

#: The page being built: the sections it holds.
_page = {"sections": ReportOptions().sections}


def start(sections=None) -> None:
    """Start a page that builds ``sections`` (every section when None)."""
    _page["sections"] = ReportOptions().sections if sections is None else frozenset(sections)


def builds(family: Optional[str]) -> bool:
    """True when the page builds the section of ``family`` (a page's frame,
    None, is always built)."""
    return family is None or family in _page["sections"]


def _first(item):
    return item[0]


def kept(items: Iterable, section_of: Mapping[str, str], label: Callable = _first) -> List:
    """The ``items`` the page builds: those whose ``label(item)`` names a
    family the page builds (``section_of``: a page module's labels by
    family), or no family. Their order is kept."""
    return [item for item in items if builds(section_of.get(label(item)))]


def note_html(options: ReportOptions, families: Iterable[str]) -> str:
    """What a page built with ``options`` says near its top: "" for the
    default options (the page as before); else the sentence naming the
    sections of ``families`` (this kind of report's) it leaves out, when it
    leaves any out, and the line listing its options."""
    flags = given(options)
    if not flags:
        return ""
    families = set(families)
    left_out = [label for key, label, _tooltip in SECTIONS if key in families and key not in options.sections]
    sentence = ""
    if left_out:
        sentence = (f"<p><strong>Sections left out:</strong> this report leaves out {html.escape(_listed(left_out))}"
                    f" because it was built with --sections {html.escape(shown(options.sections))}; "
                    "what it leaves out says nothing about the data.</p>")
    return sentence + f"<p><strong>Report options:</strong> {html.escape(flags)}</p>"


def _listed(labels: List[str]) -> str:
    """``labels`` as a sentence lists them (``STD, PtP and ECG``)."""
    return labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]
