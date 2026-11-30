"""Files in MEEGqc's folders that MEEGqc did not write (a user's notes, a
file a layout conversion kept unchanged), and the ``.bidsignore`` lines that
name them, so that a BIDS validator leaves them out (MEEGQC_NEXT_ROUND_PLAN
M3.0b item 9).

Each is named on a line of its own, by its path from the folder of the
``.bidsignore``, anchored and with its wildcards written as literals, so
that the line names that file alone: in the derivative dataset's
``.bidsignore``, each file a scan matches to no kind (the scan's
``unknown``, all in the results folder); in the MEEGqc folder's, each file
and folder at its top that is neither its description, its README, nor
named by the lines MEEGqc writes there
(:func:`meg_qc.outputs.dataset_files.bidsignore_lines`). Every writer of
those files (:func:`meg_qc.derivative_description.write_description`) asks
here. A hidden name is never listed (BIDS validators skip them), nor what is
nobody's file: the operating system's, a run's temporary folders. Qt-free.
"""
from __future__ import annotations

import os
from fnmatch import fnmatchcase
from typing import Iterable, List

from . import kinds as K
from .dataset_files import bidsignore_lines

#: A ``.bidsignore`` pattern's wildcards, each as the class that matches it alone.
_LITERAL = str.maketrans({"*": "[*]", "?": "[?]", "[": "[[]"})
#: What is nobody's file at the top of a MEEGqc folder: the operating
#: system's, and a run's temporary folders (the hidden ones are skipped anyway).
_NOBODYS = frozenset({"Thumbs.db", "desktop.ini", K.TEMPORARY + "/", K.OLD_TEMPORARY + "/"})


def literal(rel: str) -> str:
    """The ``.bidsignore`` line that names the path ``rel`` (from the
    ``.bidsignore``'s folder) alone: anchored, its wildcards as literals."""
    return "/" + rel.translate(_LITERAL)


def in_results(unknown: Iterable[str]) -> List[str]:
    """The lines of the derivative dataset's ``.bidsignore`` for the files
    of a scan's ``unknown`` (paths from the analysis folder, all in its
    results folder), each from the results folder."""
    return [literal(rel.split("/", 1)[1]) for rel in unknown]


def entries(folder) -> List[str]:
    """The names at the top of ``folder``, a folder's with ``/`` at its end,
    sorted; [] when it is not there."""
    try:
        found = [(e.name, e.is_dir(follow_symlinks=False)) for e in os.scandir(folder)]
    except (FileNotFoundError, NotADirectoryError, PermissionError):
        return []
    return sorted(name + "/" * is_dir for name, is_dir in found)


def at_top(folder, layout_name: str) -> List[str]:
    """The lines of the ``.bidsignore`` of the MEEGqc folder ``folder`` (in
    the layout ``layout_name``) for what is at its top and is not MEEGqc's:
    neither its description nor its README, nor named by the lines MEEGqc
    writes there, nor hidden, nor nobody's file."""
    named = bidsignore_lines(layout_name, "holder_bidsignore") + [K.DESCRIPTION_FILE, K.README_FILE]
    return [literal(entry) for entry in entries(folder)
            if not entry.startswith(".") and entry not in _NOBODYS
            and not any(fnmatchcase(entry, line) for line in named)]
