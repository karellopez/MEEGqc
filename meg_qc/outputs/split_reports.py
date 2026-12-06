"""Reports written as a folder (the report option ``split_output``, M3.1f).

A report is one HTML file, ``<name>.html``; split, it is the folder
``<name>/`` where the file would be: ``index.html`` (the page's header, its
first tab, its settings and links to the other files), one file per other
top tab (``NN-<tab>.html``) and the installed plotly's plotly.js once
(``plotly-<version>.min.js``), which every page of the folder loads by its
name, so the folder opens offline as long as it is kept whole.

* :func:`write_page` and :func:`write_folder` write a report in either form,
  through a temporary sibling put in place when complete, and remove what an
  earlier run left at that name in the other form, as a report replaces an
  earlier report of its name: a folder only when it holds a split report's
  files and nothing else (:func:`is_split_folder`), so no folder of the
  user's is ever removed.
* The layouts read a split report's ``index.html`` as the report itself
  (:func:`meg_qc.outputs.formats.single_form`: where the single file would
  be; :func:`meg_qc.outputs.formats.split_match`: a report of today's form), so
  a scan finds it as its kind, its path the index; :func:`is_split` tells the
  forms apart and :func:`as_split` names the other form's place, for a
  conversion.

Every name in the folder is POSIX and relative, and holds no folder, so the
pages link to one another the same way on Windows.
"""
from __future__ import annotations

import os
import re
import shutil
import time
from dataclasses import replace
from pathlib import Path
from typing import Callable, Dict

from .formats import SPLIT_INDEX

#: The other files a split report's folder holds: a page per tab (per menu entry), plotly.js, and the style
#: sheet (with the typefaces) and the script the pages of a subject report share (meg_qc.report.page).
_TAB_PAGE = re.compile(r"\d{2}-[a-z0-9]+(?:-[a-z0-9]+)*\.html")
_PLOTLY = re.compile(r"plotly-[0-9A-Za-z.+-]+\.min\.js")
_ASSET = re.compile(r"meegqc-report-[0-9A-Za-z.+-]+\.(?:css|js)")


def folder_of(path) -> Path:
    """The folder of the split form of the report file ``path``: its name
    without its last suffix, where the file would be."""
    path = Path(path)
    return path.with_name(path.stem)


def is_split_folder(folder) -> bool:
    """True when ``folder`` is a split report's: it holds ``index.html`` and
    nothing but a split report's files."""
    folder = Path(folder)
    try:
        names = os.listdir(folder)
    except (FileNotFoundError, NotADirectoryError):
        return False
    return SPLIT_INDEX in names and all(name == SPLIT_INDEX or _TAB_PAGE.fullmatch(name) or _PLOTLY.fullmatch(name)
                                        or _ASSET.fullmatch(name) for name in names)


def is_split(found) -> bool:
    """True when ``found`` (a report a scan found) is a split report's index."""
    return found.relpath.rpartition("/")[2] == SPLIT_INDEX


def split_folders(moves) -> Dict[Path, Path]:
    """The folder of each split report a conversion moves (``moves``: its
    source and target :class:`~meg_qc.outputs.files.Found`), by the
    folder it goes to: its other pages and plotly.js go with its index."""
    return {Path(m.source.path).parent: Path(m.target.path).parent for m in moves if is_split(m.source)}


def as_split(found):
    """``found`` (a report's single file, :class:`meg_qc.outputs.files.Found`)
    named in the split form: its folder's ``index.html``."""
    folder = folder_of(found.path)
    rel = found.relpath[:-len(Path(found.relpath).suffix)] if Path(found.relpath).suffix else found.relpath
    return replace(found, path=folder / SPLIT_INDEX, relpath=f"{rel}/{SPLIT_INDEX}")


def _os(path) -> str:
    from .files import os_path
    return os_path(os.fspath(path))


def _put(tmp: Path, path: Path) -> None:
    """Put ``tmp`` at ``path`` (a file or a folder), as every output is put
    in place (Windows: retried while another program holds it)."""
    from .files import _replace
    _replace(tmp, path)


def _temporary(path: Path) -> Path:
    return path.with_name(f".{path.name}.{os.getpid()}.{time.monotonic_ns()}.tmp")


def _drop_folder(folder: Path) -> None:
    """Remove an earlier split report's folder (renamed aside first, so the
    name is free at once)."""
    aside = _temporary(folder)
    _put(folder, aside)
    shutil.rmtree(_os(aside), ignore_errors=True)


def drop_other_form(path) -> None:
    """Remove the split report an earlier run left where the report file
    ``path`` was just written (its :func:`folder_of`), if one is there."""
    if is_split_folder(folder_of(path)):
        _drop_folder(folder_of(path))


def write_page(path, text: str) -> Path:
    """Write a report's page ``text`` at ``path`` (UTF-8, through a temporary
    sibling), and remove the split report an earlier run left there
    (:func:`drop_other_form`). Returns ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temporary(path)
    try:
        with open(_os(tmp), "w", encoding="utf-8") as fh:
            fh.write(text)
        _put(tmp, path)
    except BaseException:
        if os.path.exists(_os(tmp)):
            os.remove(_os(tmp))
        raise
    drop_other_form(path)
    return path


def write_folder(path, fill: Callable[[Path], None]) -> Path:
    """Write the split form of the report file ``path``: ``fill`` writes the
    folder's files into the (temporary) folder it is given; the folder is
    then put at :func:`folder_of` ``(path)``, replacing an earlier split
    report there, and the single file an earlier run left at ``path`` is
    removed. A folder there that is not a split report's is never touched:
    FileExistsError. Returns the folder's ``index.html``."""
    path = Path(path)
    folder = folder_of(path)
    if folder.exists() and not is_split_folder(folder):
        raise FileExistsError(f"{folder} exists and is not a split report's folder, so the report is not "
                              "written there; give another report path or move that folder")
    folder.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temporary(folder)
    os.mkdir(_os(tmp))
    try:
        fill(tmp)
        if folder.exists():
            _drop_folder(folder)
        _put(tmp, folder)
    except BaseException:
        shutil.rmtree(_os(tmp), ignore_errors=True)
        raise
    if path.is_file():
        os.remove(_os(path))
    return folder / SPLIT_INDEX
