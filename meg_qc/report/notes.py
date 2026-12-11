"""A measure's note as every page shows it (M3.3c2): one box, its label and its lines together, each on a line of
its own (the Overview showed each line of a multi-line note as a box of its own). Every line is shown: a long note
folds the lines after its first ones under a line saying how many more, which Read mode and print open."""
from __future__ import annotations

from typing import Sequence

from meg_qc.report.markup import E

#: How many lines a note of more than :data:`UNFOLDED_UP_TO` shows before the rest folds ("3 more lines").
SHOWN_LINES = 10
#: A note of at most this many lines shows them all, unfolded: folding one or two would hide them for nothing.
UNFOLDED_UP_TO = 12


def note_box(lines: Sequence[str], label: str = "", warn: bool = False) -> str:
    """One measure's note as one box: its label (when given) and its lines together, each on its own line, the lines
    of a long note after its first :data:`SHOWN_LINES` folded (``details.nl-more``, opened in Read mode and in
    print), none left out; ``warn`` colors it as a warning."""
    lines = list(lines)
    shown, rest = (lines, []) if len(lines) <= UNFOLDED_UP_TO else (lines[:SHOWN_LINES], lines[SHOWN_LINES:])
    head = f"<b>{E(label)}</b>" if label else ""
    folded = (f"<details class='nl-more'><summary>{len(rest)} more lines</summary>{_lines(rest)}</details>"
              if rest else "")
    return f"<div class='notebox{' warn' if warn else ''}'>{head}{_lines(shown)}{folded}</div>"


def _lines(lines: Sequence[str]) -> str:
    return "".join(f"<span class='nl'>{E(ln)}</span>" for ln in lines)


def grouped_note_boxes(items: Sequence[tuple], warn: bool = False) -> str:
    """The notes of several recordings (``items``: (a recording's words, its lines)), one box per distinct note, labeled
    with the recordings that have it (up to four by name, more counted), the most common first ("" for none)."""
    groups: dict = {}
    for label, lines in items:
        groups.setdefault(tuple(lines), []).append(label)
    boxes = []
    for lines, labels in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        named = "; ".join(labels) if len(labels) <= 4 else f"{len(labels)} recordings"
        boxes.append(note_box(list(lines), named, warn))
    return f"<div class='notes'>{''.join(boxes)}</div>" if boxes else ""


__all__ = ["grouped_note_boxes", "note_box"]
