"""What a report built with a selection of parts says at its top (M3.3; the pages and parts it leaves out since
3.3c2; what it adds when it leaves out nothing since 3.3c3): :func:`parts_note` for every level alike.
"""
from __future__ import annotations

from typing import List, Tuple

from meg_qc.plotting.page_sections import selection_of
from meg_qc.plotting.report_options import ReportOptions
from meg_qc.report.parts import entries, parts_of, selected, selection_text


#: How a level draws the parts off by default it holds (only the multi-dataset report has such parts).
ADDED_HOW = {"multi": "the dataset reports' own figures, one dataset (and task) at a time as the top bar chooses it"}


def parts_note(options: ReportOptions, level: str = "subject") -> str:
    """What a report built with a selection of parts says at its top: the selection and what it leaves out (the
    pages, and the parts of the pages it keeps), or, when it leaves out nothing, what it adds; "" for every part."""
    selection = selection_of(options)
    if selection.default:
        return ""
    missing = left_out(level, selection)
    if missing == "nothing":
        how = f", {ADDED_HOW[level]}" if level in ADDED_HOW else ""
        return (f"This report holds every part built by default and those {selection_text(selection)} adds{how}: "
                f"{added(level, selection)}.")
    return (f"This report holds only the parts {selection_text(selection)} gives: it leaves out "
            f"{missing}. What it leaves out says nothing about the data.")


def added(level: str, selection) -> str:
    """The parts off by default a selection adds, in words: each with the pages it is on ("nothing" for none)."""
    chosen = selected(level, selection)
    pages: dict = {}
    for entry in entries(level):
        for p in parts_of(entry.id):
            if not p.default and p.id in chosen:
                pages.setdefault(p.label, []).append(entry.label)
    return " and ".join(f"{label} on the page{'s' if len(on) > 1 else ''} {', '.join(on)}"
                        for label, on in pages.items()) or "nothing"


def _missing(level: str, selection) -> Tuple[List[str], List[str]]:
    """The menu entries of ``level`` a selection leaves out whole, and those it leaves parts of (with the parts)."""
    chosen = selected(level, selection)
    pages, parts = [], []
    for entry in entries(level):
        default = [p for p in parts_of(entry.id) if p.default]
        missing = [p for p in default if p.id not in chosen]
        if not missing:
            continue
        if len(missing) == len(default):
            pages.append(entry.label)
        else:
            parts.append(f"{entry.label}: " + ", ".join(p.label for p in missing))
    return pages, parts


def left_out(level: str, selection) -> str:
    """The pages and the parts of ``level`` a selection leaves out, in words ("nothing" for none)."""
    pages, parts = _missing(level, selection)
    words = (["the pages " + ", ".join(pages)] if pages else []) + \
        (["of the pages it holds " + "; ".join(parts)] if parts else [])
    return " and ".join(words) or "nothing"


__all__ = ["ADDED_HOW", "added", "left_out", "parts_note"]
