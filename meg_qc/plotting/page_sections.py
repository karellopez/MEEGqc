"""The metric families the dataset-level report page being built holds (the
report options ``parts``, ``skip_parts`` and ``add_parts``, through
:func:`meg_qc.report.parts.families` at the page's level), and what the page
says of its options.

A page is built one at a time (:func:`meg_qc.plotting.lazy_figures.start_page`):
:func:`start` sets its families, and the code that builds a section of a
metric family asks :func:`builds`, or keeps the parts of a list that are
built with :func:`kept`, before it builds anything, so a family left out
costs nothing. Each page module maps its own labels to the families
(:data:`meg_qc.report.parts.FAMILIES`) in ``SECTION_OF``; a label it does not
map is the page's frame, always built. :func:`note_html` is what a page built
with options says near its top.
"""
from __future__ import annotations

import html
from typing import Callable, Iterable, List, Mapping

from meg_qc.plotting import lossy_arrays
from meg_qc.plotting.report_flags import given
from meg_qc.plotting.report_options import ReportOptions
from meg_qc.report.parts import FAMILIES, FAMILY_KEYS, Selection, families

#: The page being built: the families it holds.
_page = {"families": frozenset(FAMILY_KEYS)}


def selection_of(options: ReportOptions) -> Selection:
    """The selection of parts ``options`` give."""
    return Selection(tuple(options.parts), tuple(options.skip_parts), tuple(options.add_parts))


def start(options: ReportOptions = ReportOptions(), level: str = "dataset") -> None:
    """Start a page of ``level`` ("dataset" or "multi") that builds the families ``options`` select."""
    selection = selection_of(options)
    _page["families"] = frozenset(FAMILY_KEYS) if selection.default else families(level, selection)


def builds(family) -> bool:
    """True when the page builds the section of ``family`` (a page's frame,
    None, is always built; a tuple of families, as :data:`PROVENANCE`, when
    it builds any of them)."""
    return family is None or not _page["families"].isdisjoint((family,) if isinstance(family, str) else family)


#: The families of the dataset-level pages' ECG/EOG signal provenance.
PROVENANCE = ("ecg", "eog")


def _first(item):
    return item[0]


def kept(items: Iterable, section_of: Mapping[str, str], label: Callable = _first) -> List:
    """The ``items`` the page builds: those whose ``label(item)`` names a
    family the page builds (``section_of``: a page module's labels by
    family), or no family. Their order is kept."""
    return [item for item in items if builds(section_of.get(label(item)))]


def note_html(options: ReportOptions, page_families: Iterable[str]) -> str:
    """What a page built with ``options`` says near its top: "" for the
    default options (the page as before); else the sentence naming the
    families of ``page_families`` (this kind of report's) it leaves out, when
    it leaves any out, the lossy options' (:mod:`meg_qc.plotting.lossy_arrays`),
    and the line listing its options."""
    flags = given(options)
    if not flags:
        return ""
    page_families = set(page_families)
    built = _page["families"]
    left_out = [label for key, label, _tooltip in FAMILIES if key in page_families and key not in built]
    sentence = ""
    if left_out:
        sentence = (f"<p><strong>Parts left out:</strong> this report leaves out {html.escape(_listed(left_out))}"
                    f" because it was built with {html.escape(flags)}; "
                    "what it leaves out says nothing about the data.</p>")
    return sentence + lossy_arrays.sentences_html(options) + f"<p><strong>Report options:</strong> {html.escape(flags)}</p>"


def _listed(labels: List[str]) -> str:
    """``labels`` as a sentence lists them (``STD, PtP and ECG``)."""
    return labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]
