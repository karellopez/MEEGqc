"""Finding, reading and writing MEEGqc's outputs by kind.

* :func:`path_for` names the file of a kind (no I/O); :func:`beside` names
  the file of another kind of the same recording, in the same folder.
* :func:`scan` walks an analysis folder ONCE (``os.scandir``) and says what
  it holds: an :class:`Inventory` of :class:`Found` files, in today's form
  and every released one. :func:`select` picks from it; :func:`find` and
  :func:`find_one` are a scan and a pick. Absence is the normal case: a file
  set differs from recording to recording (21 to 54 files), so a kind that
  is not there gives ``[]`` or None, never an error. Nothing is cached: a
  scan is cheap and a cache would go stale during a run.
* :func:`detect` says which layouts and released forms a folder holds, from
  names alone.
* :func:`read` gives a file's content as today's readers hold it,
  :func:`write` writes one exactly as today's writers do (the same bytes),
  through a temporary sibling replaced at the end, so a killed run leaves no
  half-written file.

Paths are spelled from the folder the caller gave (never resolved here,
CROSS_PLATFORM_RULES 1.5), ``Found.relpath`` is POSIX, and names are taken
exactly as the file system lists them.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, FrozenSet, Iterator, List, Optional, Tuple

from . import kinds as K
from . import layout_bids, layout_meegqc
from .location import MEEGQC_FOLDER, OLD_MEEGQC_FOLDER, PROFILES_FOLDER, DERIVATIVES_FOLDER, Analysis
from .names import Matched, Recording, UnknownEntity, ordered, parse_name

#: The layouts, by name: each a module with ``relpath`` and ``match``.
LAYOUTS = {layout_meegqc.LAYOUT: layout_meegqc, layout_bids.LAYOUT: layout_bids}
#: The order a path is offered to the layouts' ``match``.
_MATCH_ORDER = (layout_meegqc, layout_bids)

#: Files the operating system leaves in folders.
_OS_FILES = frozenset({".DS_Store", "Thumbs.db", "desktop.ini"})
#: Dot-named folders and files that are outputs.
_DOT_OUTPUTS = frozenset({K.PROGRESS, K.BIDSIGNORE_FILE})
#: Folders a scan does not enter: a run's temporary files.
_TEMPORARY = frozenset({K.TEMPORARY, K.OLD_TEMPORARY})
#: The newest form a folder named Meg_QC can hold (renamed in 1.0.8).
_OLD_FOLDER_GENERATION = "0.9.0"

#: The folder a kind's path is relative to, when it is not the analysis folder.
_BASE = {"holder_description": "holder", "external_root_description": "external_root"}


@dataclass(frozen=True)
class Found:
    """One output file an analysis holds."""

    kind: str
    #: Spelled from the folder the caller passed.
    path: Path
    #: POSIX, relative to the folder scanned (``..`` for the descriptions of
    #: the holder and the external root).
    relpath: str
    #: None above the recording level.
    recording: Optional[Recording]
    params: Tuple[Tuple[str, str], ...]
    #: "meegqc" or "bids".
    layout: str
    #: Which form: the generation (kinds.GENERATIONS), or "unreleased".
    variant: str

    def param(self, name: str) -> Optional[str]:
        return dict(self.params).get(name)


@dataclass(frozen=True)
class Inventory:
    """What a scan found."""

    #: Sorted by relpath; for each (kind, recording, values) the newest file.
    found: Tuple[Found, ...]
    #: Older copies of one (kind, recording, values), left by an older version.
    duplicates: Tuple[Found, ...] = ()
    #: Files under ``calculation/`` no kind matches.
    unknown: Tuple[str, ...] = ()
    #: The (layout, variant) pairs present.
    layouts: FrozenSet[Tuple[str, str]] = field(default_factory=frozenset)


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
def _base_of(analysis: Analysis, kind_name: str) -> Path:
    attribute = _BASE.get(kind_name, "root")
    base = getattr(analysis, attribute)
    if base is None:
        what = {"holder": "is not a profile, so it has no MEEGqc folder above it",
                "external_root": "has no external BIDS-style output folder"}[attribute]
        raise ValueError(f"{kind_name}: the analysis in {analysis.root} {what}")
    return Path(base)


def path_for(analysis: Analysis, kind, recording: Optional[Recording] = None, **params) -> Path:
    """Where ``kind`` is or will be, in the analysis's layout. No I/O."""
    k = K.kind(kind)
    rel = LAYOUTS[analysis.layout].relpath(k, recording, params)
    return _base_of(analysis, k.name).joinpath(*rel.split("/"))


def beside(path, kind, **params) -> Optional[Path]:
    """The file of ``kind`` (a kind of a recording's calculation folder) of
    the recording whose output ``path`` is, in the same folder: a per-channel
    table's reference table, for example. None when ``path`` is not named as
    a recording's output. No I/O: the file may not exist."""
    k = K.kind(kind)
    if k.name not in K.IN_RECORDING_FOLDER:
        raise ValueError(f"{k.name} is not written into a recording's calculation folder")
    path = Path(path)
    parts = parse_name(path.name)
    if parts is None or parts.desc is None or parts.suffix not in K.MODALITIES:
        return None
    try:
        recording = ordered(parts.entities, parts.suffix)
    except UnknownEntity:
        return None
    # Every layout names the files of a recording's folder alike.
    return path.with_name(layout_meegqc.relpath(k, recording, params).rsplit("/", 1)[-1])


# --------------------------------------------------------------------------- #
# Scanning
# --------------------------------------------------------------------------- #
def _skipped(name: str, is_dir: bool, top: bool, skip_profiles: bool) -> bool:
    if name in _OS_FILES or name.startswith("._"):
        return True
    if top and is_dir and (name in _TEMPORARY or (skip_profiles and name == PROFILES_FOLDER)):
        return True
    if name.startswith(".") and name not in _DOT_OUTPUTS:
        return True  # hidden files, and the temporary siblings of a write
    return False


def _walk(base: Path, skip_profiles: bool) -> Iterator[Tuple[str, Path, os.DirEntry]]:
    """``(POSIX relpath, path, entry)`` of every file below ``base``: one
    ``os.scandir`` per folder, no symbolic link to a folder followed."""
    stack = [((), base)]
    while stack:
        prefix, folder = stack.pop()
        try:
            entries = list(os.scandir(folder))
        except (FileNotFoundError, NotADirectoryError, PermissionError):
            continue
        for entry in entries:
            is_dir = entry.is_dir(follow_symlinks=False)
            if _skipped(entry.name, is_dir, not prefix, skip_profiles):
                continue
            parts = prefix + (entry.name,)
            if is_dir:
                stack.append((parts, folder / entry.name))
            elif entry.is_file():
                yield "/".join(parts), folder / entry.name, entry


def _match(rel: str) -> Optional[Matched]:
    for layout in _MATCH_ORDER:
        found = layout.match(rel)
        if found is not None:
            return found
    return None


def _under_old_folder(folder: Path) -> bool:
    return OLD_MEEGQC_FOLDER in folder.parts[-3:]


def _capped(variant: str, old_folder: bool) -> str:
    if old_folder and variant in K.GENERATIONS:
        return min(variant, _OLD_FOLDER_GENERATION, key=K.GENERATIONS.index)
    return variant


def _same_folder(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return Path(a).resolve() == Path(b).resolve()


def _found(m: Matched, path: Path, rel: str, old_folder: bool) -> Found:
    return Found(m.kind, path, rel, m.recording, m.params, m.layout, _capped(m.variant, old_folder))


def scan(analysis: Analysis) -> Inventory:
    """Everything the analysis holds: one walk of ``analysis.source``, and of
    ``analysis.root`` when that is another folder; plus the descriptions of
    the MEEGqc folder above a profile and of an external output folder.

    A file no kind matches is listed in ``unknown`` when it is under
    ``calculation/``; a folder's temporary files, other profiles' folders
    (non-profile mode) and the operating system's files are not looked at.
    """
    bases = [Path(analysis.source)]
    if not _same_folder(analysis.source, analysis.root):
        bases.append(Path(analysis.root))
    candidates: List[Tuple[int, Found]] = []
    entries: Dict[Path, os.DirEntry] = {}
    unknown = []
    for index, base in enumerate(bases):
        old = _under_old_folder(base)
        for rel, path, entry in _walk(base, skip_profiles=analysis.profile is None):
            m = _match(rel)
            if m is None:
                if rel.startswith(K.CALCULATION + "/"):
                    unknown.append(rel)
                continue
            entries[path] = entry
            candidates.append((index, _found(m, path, rel, old)))
    for kind_name in _BASE:
        try:
            base = _base_of(analysis, kind_name)
        except ValueError:
            continue
        path = base / K.DESCRIPTION_FILE
        if path.is_file():
            rel = Path(os.path.relpath(path, analysis.root)).as_posix()
            candidates.append((0, Found(kind_name, path, rel, None, (), layout_meegqc.LAYOUT, K.CURRENT)))

    groups: Dict[tuple, List[Found]] = {}
    for index, f in candidates:
        groups.setdefault((index, f.kind, f.recording, f.params), []).append(f)
    found, duplicates = [], []
    for group in groups.values():
        if len(group) > 1:
            group.sort(key=lambda f: _mtime(f, entries), reverse=True)
            duplicates.extend(group[1:])
        found.append(group[0])
    found.sort(key=lambda f: (f.relpath, str(f.path)))
    duplicates.sort(key=lambda f: (f.relpath, str(f.path)))
    layouts = frozenset((f.layout, f.variant) for f in found + duplicates)
    return Inventory(tuple(found), tuple(duplicates), tuple(sorted(unknown)), layouts)


def _mtime(found: Found, entries: Dict[Path, os.DirEntry]) -> float:
    try:
        entry = entries.get(found.path)
        return entry.stat().st_mtime if entry is not None else found.path.stat().st_mtime
    except OSError:
        return 0.0


def select(inventory: Inventory, kind=None, *, recording: Optional[Recording] = None,
           subject: Optional[str] = None, **params) -> List[Found]:
    """The files of ``inventory`` of ``kind`` (any kind when None), of one
    ``recording`` or ``subject``, with the given values of their names
    (``ch="Mag"``, ``source=""`` for the recording's own reference). ``[]``
    when there are none: absence is normal."""
    name = None if kind is None else K.kind(kind).name
    wanted = {key: "" if value is None else str(value) for key, value in params.items()}
    out = []
    for f in inventory.found:
        if name is not None and f.kind != name:
            continue
        if recording is not None and f.recording != recording:
            continue
        if subject is not None:
            has = f.recording.subject if f.recording is not None else f.param("subject")
            if has != subject:
                continue
        values = dict(f.params)
        if any(values.get(key) != value for key, value in wanted.items()):
            continue
        out.append(f)
    return out


def newest_first(found) -> List[Found]:
    """``found`` (files of a kind whose name carries a ``stamp``, the settings
    snapshots) newest first, by the stamp in their names: a copy of a folder
    changes modification times, not names (decision D10)."""
    return sorted(found, key=lambda f: f.param("stamp") or "", reverse=True)


def find(analysis: Analysis, kind=None, **filters) -> List[Found]:
    """:func:`scan` and :func:`select`, for a single lookup."""
    return select(scan(analysis), kind, **filters)


def find_one(analysis: Analysis, kind, **filters) -> Optional[Found]:
    """The one file of ``kind`` with ``filters``; None when there is none, an
    error when there are several (give more filters)."""
    found = find(analysis, kind, **filters)
    if len(found) > 1:
        names = ", ".join(f.relpath for f in found[:5])
        raise LookupError(f"{len(found)} files of {K.kind(kind).name} match {filters or 'no filter'}: "
                          f"{names}{', ...' if len(found) > 5 else ''}; give more filters")
    return found[0] if found else None


#: What an analysis folder holds at its top (one is enough to be one).
_ANALYSIS_ENTRIES = (K.CALCULATION, K.SUMMARY_REPORTS, K.REPORTS, K.CONFIG, K.LOGS, K.PROGRESS,
                     K.PROFILE_MANIFEST_FILE, PROFILES_FOLDER)


def _is_analysis_folder(folder: Path) -> bool:
    if folder.name in (MEEGQC_FOLDER, OLD_MEEGQC_FOLDER) or folder.parent.name == PROFILES_FOLDER:
        return True
    return any((folder / name).exists() for name in _ANALYSIS_ENTRIES)


def _analysis_folders(folder: Path) -> List[Path]:
    """The analysis folders in ``folder``: itself when it is one, the MEEGqc
    folders (today's name or the old one) in it or in its ``derivatives``,
    and the profiles of each. A dataset's own files are never walked."""
    holders = [folder] if _is_analysis_folder(folder) else []
    for name in (MEEGQC_FOLDER, OLD_MEEGQC_FOLDER):
        holders += [folder / name, folder / DERIVATIVES_FOLDER / name]
    out = []
    for holder in holders:
        if not holder.is_dir() or holder in out:
            continue
        out.append(holder)
        profiles = holder / PROFILES_FOLDER
        if profiles.is_dir():
            out += sorted(p for p in profiles.iterdir() if p.is_dir())
    return out


def detect(folder) -> FrozenSet[Tuple[str, str]]:
    """The (layout, variant) pairs the outputs in ``folder`` have: an analysis
    folder, a MEEGqc folder with profiles, a dataset or an output folder.
    From names only; no file is opened. The version that wrote a folder is
    in its profile manifest (``meg_qc_version``, 0.7.0 on)."""
    pairs = set()
    for base in _analysis_folders(Path(folder)):
        old = _under_old_folder(base)
        for rel, _path, _entry in _walk(base, skip_profiles=True):
            m = _match(rel)
            if m is not None:
                pairs.add((m.layout, _capped(m.variant, old)))
    return frozenset(pairs)


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #
def _text(path: Path) -> str:
    import locale
    data = path.read_bytes()
    for encoding in ("utf-8", locale.getpreferredencoding(False), "latin-1"):
        try:
            return data.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
    return data.decode("latin-1")


def read(found: Found, *, columns=None, rows=None, dtype=None):
    """``found``'s content as today's readers hold it: a table as
    ``pd.read_csv(path, sep="\\t")`` (``columns``, ``rows`` and ``dtype`` are
    its ``usecols``, ``nrows`` and ``dtype``), JSON as ``json.load``, JSON
    Lines as a list, a recording's Info as ``mne.io.read_info``, the rest as
    text."""
    form = K.kind(found.kind).form
    path = Path(found.path)
    if form == "table":
        import pandas as pd
        return pd.read_csv(path, sep="\t", usecols=columns, nrows=rows, dtype=dtype)
    if form == "json":
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    if form == "jsonl":
        with open(path, "r", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
    if form == "info":
        import mne
        return mne.io.read_info(path, verbose="ERROR")
    if form in ("ini", "text", "html", "log"):
        return _text(path)
    raise ValueError(f"{found.kind} ({form}) has no content to read: {found.relpath}")


# --------------------------------------------------------------------------- #
# Writing
# --------------------------------------------------------------------------- #
#: How today's writers spell each JSON kind: (indent, ensure_ascii, a final
#: newline). Every other kind: indent 4, ASCII, no final newline (the
#: calculation's, the settings snapshot's, the GQI's and the error log's).
_JSON_STYLE = {
    "profile_manifest": (2, True, False),
    "metric_log": (2, False, False),
    "description": (2, True, True),
    "holder_description": (2, True, True),
    "external_root_description": (2, True, False),
}
_JSON_DEFAULT = (4, True, False)

#: How long a replace waits for a file another program holds open (Windows).
_REPLACE_TRIES = 10
_REPLACE_WAIT = 0.2


def _settings_copy(given: str, path: str) -> None:
    """The settings snapshot: the run's settings file ``given``, completed
    with the section (or keys) of every installed plugin it lacks (the
    plugin then ran with those defaults, and the copy should say so). Byte
    for byte when nothing is missing; otherwise in the file's own encoding
    (configparser reads with the locale's, so a Windows file saved as ANSI is
    not UTF-8)."""
    import locale
    import shutil
    from meg_qc.plugins.registry import with_plugin_sections

    with open(given, "rb") as src:
        data = src.read()
    # latin-1 decodes any bytes and writes them back unchanged: the last resort.
    for encoding in ("utf-8", locale.getpreferredencoding(False), "latin-1"):
        try:
            text = data.decode(encoding)
            break
        except (UnicodeDecodeError, LookupError):
            continue
    else:
        shutil.copy(given, path)
        return
    completed = with_plugin_sections(text)
    if completed == text:
        shutil.copy(given, path)
        return
    with open(path, "w", encoding=encoding, newline="") as dst:
        dst.write(completed)


def _write_content(kind: K.Kind, content, path: Path) -> None:
    """Serialize ``content`` into ``path`` as today's writer of ``kind`` does."""
    form = kind.form
    if kind.name == "timings":
        # Rows (dicts), as the run's timing writes them.
        from meg_qc.timing import write_timings
        write_timings(path, content)
    elif form == "table":
        import pandas as pd
        content.to_csv(path, sep="\t", index=not isinstance(content.index, pd.RangeIndex))
    elif form == "json":
        indent, ascii_only, newline = _JSON_STYLE.get(kind.name, _JSON_DEFAULT)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(content, fh, indent=indent, ensure_ascii=ascii_only)
            if newline:
                fh.write("\n")
    elif form == "jsonl":
        with open(path, "w", encoding="utf-8") as fh:
            for entry in content:
                fh.write(json.dumps(entry) + "\n")
    elif form == "info":
        import mne
        mne.io.write_info(path, content, overwrite=True)
    elif form == "ini" and kind.name == "used_settings":
        _settings_copy(os.fspath(content), os.fspath(path))
    elif form == "ini" and not isinstance(content, str):
        with open(path, "w") as fh:  # the locale's encoding, as configparser reads it
            content.write(fh)
    elif form in ("ini", "text", "html", "log"):
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(content)
    else:
        raise ValueError(f"{kind.name} ({form}) is not written as one file")


def os_path(path: str, windows: bool = os.name == "nt") -> str:
    """``path`` as handed to the operating system: on Windows, a path near the
    260-character limit gets the ``\\\\?\\`` prefix (CROSS_PLATFORM_RULES 1.2)."""
    if not windows or len(path) < 240 or path.startswith("\\\\?\\"):
        return path
    import ntpath
    absolute = ntpath.abspath(path)
    if absolute.startswith("\\\\"):
        return "\\\\?\\UNC\\" + absolute[2:]
    return "\\\\?\\" + absolute


def _replace(tmp: Path, path: Path) -> None:
    for attempt in range(_REPLACE_TRIES):
        try:
            os.replace(os_path(os.fspath(tmp)), os_path(os.fspath(path)))
            return
        except PermissionError as exc:
            if attempt == _REPLACE_TRIES - 1:
                raise PermissionError(
                    f"could not write {path}: another program holds it open ({exc})") from exc
            time.sleep(_REPLACE_WAIT)


def write(analysis: Analysis, kind, content, *, recording: Optional[Recording] = None, **params) -> Path:
    """Write ``content`` as ``kind`` where :func:`path_for` says, exactly as
    today's writer of that kind does, through a temporary sibling that
    replaces the file only when complete. Returns the path."""
    k = K.kind(kind)
    if k.until is not None:
        raise ValueError(f"{k.name} is not written since MEEGqc {k.until}")
    path = path_for(analysis, k, recording, **params)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.monotonic_ns()}.tmp")
    try:
        _write_content(k, content, Path(os_path(os.fspath(tmp))))
        _replace(tmp, path)
    except BaseException:
        try:
            os.remove(os_path(os.fspath(tmp)))
        except OSError:
            pass
        raise
    return path


def next_attempt(analysis: Analysis) -> int:
    """The number of the next GQI attempt: one more than the highest
    ``global_quality_index_<N>`` in ``summary_reports`` or the highest
    attempt whose settings are in ``summary_reports/config`` (an attempt
    that found no recording writes only its settings); 1 when none."""
    folder = Path(analysis.root) / K.SUMMARY_REPORTS
    prefix = K.GQI_ATTEMPT_FOLDER.split("{", 1)[0]
    numbers = []
    try:
        for entry in os.scandir(folder):
            tail = entry.name[len(prefix):] if entry.name.startswith(prefix) else ""
            if tail.isdigit():
                numbers.append(int(tail))
    except (FileNotFoundError, NotADirectoryError):
        pass
    try:
        for entry in os.scandir(folder / K.CONFIG):
            m = _match(f"{K.SUMMARY_REPORTS}/{K.CONFIG}/{entry.name}")
            if m is not None and m.kind == "gqi_settings":
                numbers.append(int(dict(m.params)["attempt"]))
    except (FileNotFoundError, NotADirectoryError):
        pass
    return max(numbers) + 1 if numbers else 1
