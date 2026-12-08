"""A measure's note as every page shows it (M3.3c2): one box, its label and its lines together, each on a line of
its own (the Overview showed each line of a multi-line note as a box of its own)."""
from __future__ import annotations

from typing import Sequence

from meg_qc.report.markup import E


def note_box(lines: Sequence[str], label: str = "", warn: bool = False) -> str:
    """One measure's note as one box: its label (when given) and its lines together, each on its own line; ``warn``
    colors it as a warning."""
    head = f"<b>{E(label)}</b>" if label else ""
    body = "".join(f"<span class='nl'>{E(ln)}</span>" for ln in lines)
    return f"<div class='notebox{' warn' if warn else ''}'>{head}{body}</div>"


__all__ = ["note_box"]
