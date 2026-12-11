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
  names alone, each analysis folder judged by :func:`held` (by the files
  only one layout writes, :mod:`meg_qc.outputs.formats`); :func:`scan`
  reads a file both layouts write as the analysis's own layout's.
* :func:`read` gives a file's content as today's readers hold it,
  :func:`write` writes one exactly as today's writers do (the same bytes),
  through a temporary sibling replaced at the end, so a killed run leaves no
  half-written file; :func:`write_beside` writes a recording's file beside
  another of its files.

Paths are spelled from the folder the caller gave (never resolved here,
CROSS_PLATFORM_RULES 1.5), ``Found.relpath`` is POSIX, and names are taken
exactly as the file system lists them.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, FrozenSet, Iterator, List, Optional, Tuple

from . import formats
from . import kinds as K
from . import layout_bids, layout_meegqc
from .folders import MEEGQC_FOLDER, OLD_MEEGQC_FOLDER, PROFILES_FOLDER, DERIVATIVES_FOLDER, Analysis
from .names import Matched, Recording, parse_name

#: The layouts, by name: each a module with ``relpath``, ``match``,
#: ``LAYOUT``, ``VARIANT``, ``RESULTS_FOLDER`` and ``BIDS_DEFINED`` (see
#: :mod:`meg_qc.outputs.layout_meegqc`). A path is offered to their ``match``
#: in this order.
LAYOUTS = {layout_meegqc.LAYOUT: layout_meegqc, layout_bids.LAYOUT: layout_bids}

#: Files the operating system leaves in folders.
_OS_FILES = frozenset({".DS_Store", "Thumbs.db", "desktop.ini"})
#: Dot-named folders and files that are outputs.
_DOT_OUTPUTS = frozenset({K.PROGRESS, K.BIDSIGNORE_FILE})
#: Folders a scan does not enter: a run's temporary files.
_TEMPORARY = frozenset({K.TEMPORARY, K.OLD_TEMPORARY})
#: The newest form a folder named Meg_QC can hold (renamed in 1.0.8).
_OLD_FOLDER_GENERATION = "0.9.0"

#: The MEEGqc folder's own files (relative to ``Analysis.holder``), each with
#: the kind of the analysis folder it would be in non-profile mode, where the
#: MEEGqc folder is the analysis folder (see :func:`_base_of`).
_MEEGQC_FOLDER_FILES = {"holder_description": "description", "holder_readme": "readme",
                        "holder_bidsignore": "bidsignore"}
#: Their kinds, in that order.
MEEGQC_FOLDER_FILES = tuple(_MEEGQC_FOLDER_FILES)
#: The kinds of the files at the top of a MEEGqc folder that are its own
#: (the MEEGqc layout without profiles names its description "description").
_FOLDER_KINDS = frozenset(MEEGQC_FOLDER_FILES) | {"description"}
#: The folder a kind's path is relative to, when it is not the analysis folder.
_BASE = {**{name: "holder" for name in _MEEGQC_FOLDER_FILES}, "external_root_description": "external_root"}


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

    #: Sorted by :func:`listed_as` (in the MEEGqc layout: by relpath); for
    #: each (kind, recording, values) the newest file.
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
def _apart(analysis: Analysis, kind_name: str) -> bool:
    """True when the analysis's layout puts the MEEGqc folder's file
    ``kind_name`` at another place than the analysis's file of the same name
    (the BIDS layout: MEEGqc's own description at the top, the derivative
    dataset's in its results folder); False when the two are one file (the
    MEEGqc layout's description)."""
    layout = LAYOUTS[analysis.layout]
    own = _MEEGQC_FOLDER_FILES[kind_name]
    try:
        return layout.relpath(kind_name) != layout.relpath(own)
    except K.NotInLayout:
        return True


def _base_of(analysis: Analysis, kind_name: str) -> Path:
    attribute = _BASE.get(kind_name, "root")
    base = getattr(analysis, attribute)
    if base is None and attribute == "holder" and analysis.profile is None and _apart(analysis, kind_name):
        # Without profiles the analysis folder is the MEEGqc folder.
        base = analysis.root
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


def report_path(given, modality: str, default_name: str) -> Path:
    """Where one modality's report goes when a command was given a path for
    it (``--output_report``; one rule for every report): beside a file path,
    the modality in its name (``report.html`` gives ``report_meg.html``: a
    dataset can yield a MEG and an EEG report); into a folder (an existing
    one, a path ending in a separator, or one without a suffix) under its
    name in the analysis folder, ``default_name``."""
    path = Path(given)
    return path.with_name(f"{path.stem}_{modality}{path.suffix}") if names_a_file(given) else path / default_name


def names_a_file(given) -> bool:
    """True when a report path given names a file (:func:`report_path`)."""
    path = Path(given)
    return bool(path.suffix) and not str(given).endswith(("/", os.sep)) and not path.is_dir()


def _values(k: K.Kind, params) -> Tuple[Tuple[str, str], ...]:
    """A kind's values as a :class:`Found` holds them (strings, in its order)."""
    return tuple((p, "" if params.get(p) is None else str(params[p])) for p in k.params)


def found_for(analysis: Analysis, kind, recording: Optional[Recording] = None, **params) -> Found:
    """The :class:`Found` of the file :func:`path_for` names, without looking
    at the disk: what :func:`read` takes for a file this run has written."""
    k = K.kind(kind)
    layout = LAYOUTS[analysis.layout]
    rel = layout.relpath(k, recording, params)
    return Found(k.name, _base_of(analysis, k.name).joinpath(*rel.split("/")), rel, recording,
                 _values(k, params), layout.LAYOUT, layout.VARIANT)


def _layout_relpath(layout, found: Found) -> Optional[str]:
    """Where ``layout`` puts the file ``found`` is (None when it has no
    place for it: a retired kind, an undecided one)."""
    try:
        return layout.relpath(found.kind, found.recording, dict(found.params))
    except (K.NotInLayout, KeyError, ValueError):
        return None


def beside(found: Found, kind, **params) -> Optional[Found]:
    """The file of ``kind`` (a kind of a recording's calculation folder) of
    the recording ``found`` is an output of, where ``found``'s layout puts
    it: a per-channel table's reference table, for example. A file of a
    released form (an older MEEGqc layout) gives the name that form gives
    the other file, in its own folder, where that version wrote its other
    files: today's name with the entities as ``found``'s name spells them
    (a split recording's ``split-01`` of 1.2.0). None when ``found`` is not a
    recording's output. No I/O: the file may not exist."""
    return _beside(found, kind, params, as_written=True)


def _beside(found: Found, kind, params, *, as_written: bool) -> Optional[Found]:
    """:func:`beside`; ``as_written`` False names a file of a released form's
    folder as today's version names it (what it writes there)."""
    k = K.kind(kind)
    if k.name not in K.IN_RECORDING_FOLDER:
        raise ValueError(f"{k.name} is not written into a recording's calculation folder")
    if found.recording is None:
        return None
    layout = LAYOUTS.get(found.layout, layout_meegqc)
    if _layout_relpath(layout, found) == found.relpath:
        # Today's form of its layout: the layout names the other file.
        rel = layout.relpath(k, found.recording, params)
        depth = len(found.relpath.split("/"))
        base = Path(found.path).parents[depth - 1]
        return Found(k.name, base.joinpath(*rel.split("/")), rel, found.recording, _values(k, params),
                     found.layout, found.variant)
    name = layout_meegqc.relpath(k, found.recording, params).rsplit("/", 1)[-1]
    spelled = _entities_spelled(found)
    if as_written and spelled is not None and spelled != found.recording.stem:
        name = spelled + name[len(found.recording.stem):]
    folder, _, _ = found.relpath.rpartition("/")
    rel = f"{folder}/{name}" if folder else name
    # The form of that name in that folder (another than ``found``'s when
    # ``found`` has a released version's name).
    m = _match(rel)
    variant = m.variant if m is not None and m.kind == k.name else found.variant
    return Found(k.name, Path(found.path).with_name(name), rel, found.recording, _values(k, params),
                 found.layout, variant)


def _entities_spelled(found: Found) -> Optional[str]:
    """The entities of ``found``'s file name as it spells them
    (``sub-1_task-x_split-01``); None when the name does not begin with them."""
    parts = parse_name(found.relpath.rpartition("/")[2])
    if parts is None or not parts.entities:
        return None
    return "_".join(f"{key}-{label}" for key, label in parts.entities)


def listed_as(found: Found) -> str:
    """The path ``found`` is listed and sorted by: its own relpath in the
    MEEGqc layout (today's or a released form), else the path today's MEEGqc
    layout gives its kind, recording and values. Reports and the GQI order
    files by it, so every layout lists the same files in the same order,
    the order MEEGqc has always listed them in."""
    if found.layout == layout_meegqc.LAYOUT:
        return found.relpath
    rel = _layout_relpath(layout_meegqc, found)
    if rel is None:
        return found.relpath
    # The descriptions of the folders around the analysis are listed from
    # the analysis folder (``../../``), as a scan spells their relpath.
    up = 0
    for part in found.relpath.split("/"):
        if part != "..":
            break
        up += 1
    return "/".join([".."] * up + [rel])


def listed_name(found: Found) -> str:
    """The file name of :func:`listed_as`: what files sorted by name are
    sorted by."""
    return listed_as(found).rpartition("/")[2]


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
    for layout in LAYOUTS.values():
        found = layout.match(rel)
        if found is not None:
            return found
    return None


def _as_layout(m: Optional[Matched], rel: str, layout: str) -> Optional[Matched]:
    """``m`` (the first layout's reading of ``rel``) as ``layout``'s when that
    layout writes the same file there too: a file both layouts write is the
    analysis's own layout's."""
    own = LAYOUTS.get(layout)
    if m is None or own is None or m.layout == layout:
        return m
    return replace(m, layout=layout, variant=own.VARIANT) if formats.placed_at(own, m, rel) else m


def held(folder) -> formats.Held:
    """Which layouts the outputs of the analysis folder ``folder`` (its own,
    not its profiles') are written in, judged by the files only one layout
    writes at their place (:func:`meg_qc.outputs.formats.judge`). Names only;
    no file is opened."""
    base = Path(folder)
    old = _under_old_folder(base)
    top = base.parent.name != PROFILES_FOLDER
    listed = (formats.claims(rel, LAYOUTS, MEEGQC_FOLDER_FILES, top)
              for rel, _path, _entry in _walk(base, skip_profiles=True))
    return formats.judge(listed, _FOLDER_KINDS, lambda variant: _capped(variant, old))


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
    ``analysis.root`` when that is another folder; plus the files of the
    folders around the analysis where its layout puts them: the MEEGqc
    folder's own (its description, and in the BIDS layout its README and
    ``.bidsignore``; above a profile, or in the analysis folder itself
    without profiles where the layout puts them apart from the analysis's
    own) and the external output folder's description, each listed by its
    kind.

    A file both layouts write at its place (most of them) is listed as the
    analysis's layout's (``Found.layout``), so :func:`beside` and every
    reader follow the layout the analysis is in.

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
    # The files of the folders around the analysis (the MEEGqc folder's own,
    # which is the analysis folder without profiles, and the external
    # folder's description), where its layout puts them: listed by their
    # kind, never by what their name would be in the analysis folder.
    around: Dict[Path, Found] = {}
    for kind_name in _BASE:
        try:
            outside = found_for(analysis, kind_name)
        except (ValueError, K.NotInLayout):
            continue  # not a profile, no external folder, or a layout without that file
        if outside.path.is_file():
            rel = Path(os.path.relpath(outside.path, analysis.root)).as_posix()
            around[outside.path] = Found(kind_name, outside.path, rel, None, (), outside.layout,
                                         outside.variant)
    for index, base in enumerate(bases):
        old = _under_old_folder(base)
        for rel, path, entry in _walk(base, skip_profiles=analysis.profile is None):
            if path in around:
                continue
            m = _as_layout(_match(rel), rel, analysis.layout)
            if m is None:
                if rel.startswith(K.CALCULATION + "/"):
                    unknown.append(rel)
                continue
            entries[path] = entry
            candidates.append((index, _found(m, path, rel, old)))
    candidates += [(0, f) for f in around.values()]

    groups: Dict[tuple, List[Found]] = {}
    for index, f in candidates:
        groups.setdefault((index, f.kind, f.recording, f.params), []).append(f)
    found, duplicates = [], []
    for group in groups.values():
        if len(group) > 1:
            group.sort(key=lambda f: _mtime(f, entries), reverse=True)
            duplicates.extend(group[1:])
        found.append(group[0])
    found.sort(key=lambda f: (listed_as(f), str(f.path)))
    duplicates.sort(key=lambda f: (listed_as(f), str(f.path)))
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


def _listed_from(found: Found, folder: Path) -> bool:
    """True when ``found`` was listed from ``folder`` (a scan spells each
    path from the folder it walked)."""
    return found.path == Path(folder).joinpath(*found.relpath.split("/"))


def gqi_of(analysis: Analysis, inventory: Inventory) -> Tuple[Path, List[Found], List[Found]]:
    """The Global Quality Index an analysis's reports show: the folder whose
    attempts they are, its tables (``gqi_table``) and the settings of its
    attempts (``gqi_settings``). The analysis folder's own when it holds a
    table; else, with the reports apart from the calculation (decision D4),
    the GQI beside the calculation it reads. One folder, so two folders'
    attempts are never shown together, and the subject and QC reports show
    the same attempts."""
    tables = select(inventory, "gqi_table")
    root = Path(analysis.root)
    folder = root if any(_listed_from(f, root) for f in tables) else Path(analysis.source)
    return (folder, [f for f in tables if _listed_from(f, folder)],
            [f for f in select(inventory, "gqi_settings") if _listed_from(f, folder)])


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


def is_analysis_folder(folder) -> bool:
    """True when ``folder`` is a MEEGqc folder (today's name or the old one),
    a profile's folder, or holds what an analysis folder holds at its top
    (one entry is enough). Names only."""
    folder = Path(folder)
    if folder.name in (MEEGQC_FOLDER, OLD_MEEGQC_FOLDER) or folder.parent.name == PROFILES_FOLDER:
        return True
    results = tuple(layout.RESULTS_FOLDER for layout in LAYOUTS.values())
    return any((folder / name).exists() for name in _ANALYSIS_ENTRIES + results)


def _analysis_folders(folder: Path) -> List[Path]:
    """The analysis folders in ``folder``: itself when it is one, the MEEGqc
    folders (today's name or the old one) in it or in its ``derivatives``,
    and the profiles of each (a hidden folder is none). A dataset's own
    files are never walked."""
    holders = [folder] if is_analysis_folder(folder) else []
    for name in (MEEGQC_FOLDER, OLD_MEEGQC_FOLDER):
        holders += [folder / name, folder / DERIVATIVES_FOLDER / name]
    out = []
    for holder in holders:
        if not holder.is_dir() or holder in out:
            continue
        out.append(holder)
        profiles = holder / PROFILES_FOLDER
        if profiles.is_dir():
            out += sorted(p for p in profiles.iterdir() if p.is_dir() and not p.name.startswith("."))
    return out


def detect(folder) -> FrozenSet[Tuple[str, str]]:
    """The (layout, variant) pairs the outputs in ``folder`` have: an analysis
    folder, a MEEGqc folder with profiles, a dataset or an output folder,
    each analysis folder in it judged by :func:`held`. From names only; no
    file is opened. The version that wrote a folder is in its profile
    manifest (``meg_qc_version``, 0.7.0 on), the layout its calculation
    chose too (``output_format``)."""
    return frozenset(pair for base in _analysis_folders(Path(folder)) for pair in held(base).pairs)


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


def _columns_named(found: Found) -> List[str]:
    """The column names of the table without a header row ``found``, from
    the file that names them (:data:`meg_qc.outputs.kinds.COLUMNS_NAMED_BY`),
    beside it where its layout puts that file: a physio file's sidecar
    ``Columns``, a motion file's ``_channels.tsv`` ``name`` column."""
    import csv

    other = K.kind(K.COLUMNS_NAMED_BY[found.kind])
    rel = LAYOUTS[found.layout].relpath(other, found.recording, dict(found.params))
    base = Path(found.path).parents[len(found.relpath.split("/")) - 1]
    path = base.joinpath(*rel.split("/"))
    if other.form == "json":
        with open(path, "r", encoding="utf-8") as fh:
            return list(json.load(fh)["Columns"])
    with open(path, "r", encoding="utf-8", newline="") as fh:
        return [row["name"] for row in csv.DictReader(fh, delimiter="\t")]


def read(found: Found, *, columns=None, rows=None, dtype=None, verbatim: bool = False,
         appended: bool = False):
    """``found``'s content as today's readers hold it: a table as
    ``pd.read_csv(path, sep="\\t")`` (``columns``, ``rows`` and ``dtype`` are
    its ``usecols``, ``nrows`` and ``dtype``), JSON as ``json.load``, JSON
    Lines as a list, a recording's Info as ``mne.io.read_info``, the rest as
    text. A table without a header row (a BIDS physio or motion file) is
    read with the column names its sidecar or ``_channels.tsv`` gives
    (:func:`_columns_named`): this is MEEGqc's own reader of the motion
    files, which MNE-BIDS 0.20.0 does not find (its ``find_matching_paths``
    never returns a file carrying ``tracksys``, and its
    ``get_entities_from_fname`` refuses the order BIDS gives ``tracksys``).
    BIDS writes a missing value as ``n/a``, which pandas reads as missing.

    ``appended``: a file that processes append to as they go and that a
    killed process can leave torn (a subject's progress record, a
    recording's log). JSON Lines then skip a line that does not parse (every
    line before and after it is good), and text is read as UTF-8 with a
    character a kill cut in half replaced by U+FFFD (``errors="replace"``).
    Without it the torn line raises, and a torn character makes the whole
    text be decoded in another encoding.

    A table is parsed whole (pandas' ``low_memory=False``), so a column's type
    never depends on where the parser cut a long file. ``verbatim`` gives
    every cell as the text the file holds, an empty one as ``""`` (what
    ``csv.DictReader`` gives): for the first row of a reference table, whose
    "n/a" or "None" must not become a missing value."""
    form = K.kind(found.kind).form
    path = Path(found.path)
    if form == "headerless":
        import pandas as pd
        names = _columns_named(found)
        options = dict(dtype=str, na_filter=False) if verbatim else dict(dtype=dtype)
        return pd.read_csv(path, sep="\t", header=None, names=names, usecols=columns, nrows=rows,
                           low_memory=False, **options)
    if form == "table":
        import pandas as pd
        if verbatim:
            return pd.read_csv(path, sep="\t", usecols=columns, nrows=rows, dtype=str, na_filter=False,
                               low_memory=False)
        return pd.read_csv(path, sep="\t", usecols=columns, nrows=rows, dtype=dtype, low_memory=False)
    if form == "json":
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    if form == "jsonl":
        entries = []
        with open(path, "r", encoding="utf-8", errors="replace" if appended else "strict") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    entries.append(json.loads(line))
                except ValueError:
                    if not appended:
                        raise
        return entries
    if form == "info":
        import mne
        return mne.io.read_info(path, verbose="ERROR")
    if form in ("ini", "text", "html", "log"):
        return path.read_bytes().decode("utf-8", errors="replace") if appended else _text(path)
    raise ValueError(f"{found.kind} ({form}) has no content to read: {found.relpath}")


def read_pieces(found: Found, columns, rows: int):
    """The ``columns`` of the table ``found`` in pieces of ``rows`` rows,
    each cell as the text the file holds (as :func:`read` gives it with
    ``verbatim``): a reader to use in a ``with`` statement, which closes the
    file. A recording's tables of one row per sample (its ECG and EOG
    references, its muscle z-scores) hold about 1.2 million rows for 20
    minutes, and pandas reads every cell of a table read whole before it
    keeps the columns asked for: about 0.5 GB for one reference table."""
    import pandas as pd
    if K.kind(found.kind).form != "table":
        raise ValueError(f"{found.kind} is not a table: {found.relpath}")
    return pd.read_csv(Path(found.path), sep="\t", usecols=columns, dtype=str, na_filter=False, chunksize=rows)


def header(found: Found) -> List[str]:
    """The column names of the table ``found``, as its first line spells them
    (an unnamed index column as ``""``, which pandas would call
    ``Unnamed: 0``); ``[]`` for an empty file. Reads one line, so it is cheap
    on the largest tables."""
    import csv

    if K.kind(found.kind).form != "table":
        raise ValueError(f"{found.kind} is not a table: {found.relpath}")
    with open(Path(found.path), "r", encoding="utf-8", errors="replace", newline="") as fh:
        return next(csv.reader(fh, delimiter="\t"), [])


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
    "column_descriptions": (4, False, True),
    # The sidecars of the files a BIDS rule defines, as the column descriptions.
    **{name: (4, False, True) for name in K.BIDS_FILES if K.kind(name).form == "json"},
}
_JSON_DEFAULT = (4, True, False)

#: How long a replace waits for a file another program holds open (Windows).
_REPLACE_TRIES = 10
_REPLACE_WAIT = 0.2


def bids_table_bytes(kind, content) -> bytes:
    """The bytes of the BIDS-defined table ``content`` (a DataFrame) of
    ``kind``: tab separated, UTF-8, ``\\n`` line ends, no index column,
    ``n/a`` for a missing value; one header row, none for a table without
    one (form ``headerless``), gzipped for a ``.tsv.gz`` (with no time or
    file name in the gzip header, so equal content gives equal bytes).

    ``content`` may also be the table's rows in pieces (an iterable of
    DataFrames with the same columns, the first holding the header row's
    names): their text is made one piece at a time into one buffer, the
    same bytes, without the table's cells ever held as Python objects
    whole (a physio file of a 20-minute recording holds 1.2 million rows)."""
    import gzip

    k = K.kind(kind)
    with_header = k.form != "headerless"
    if hasattr(content, "to_csv"):
        data = content.to_csv(sep="\t", index=False, header=with_header, na_rep="n/a",
                              lineterminator="\n").encode("utf-8")
    else:
        data = bytearray()
        for piece in content:
            data += piece.to_csv(sep="\t", index=False, header=with_header and not data, na_rep="n/a",
                                 lineterminator="\n").encode("utf-8")
    return gzip.compress(data, compresslevel=6, mtime=0) if k.extension.endswith(".gz") else bytes(data)


def _write_content(kind: K.Kind, content, path: Path) -> None:
    """Serialize ``content`` into ``path`` as today's writer of ``kind`` does.
    Bytes are written as they are (a copy of another file; a run's settings
    snapshot, :func:`meg_qc.calculation.settings_reading.settings_snapshot`;
    a log's timings, :func:`meg_qc.timing.timings_tsv`)."""
    form = kind.form
    if isinstance(content, (bytes, bytearray)):
        with open(path, "wb") as fh:
            fh.write(content)
    elif kind.name in K.BIDS_FILES and form in ("table", "headerless"):
        with open(path, "wb") as fh:
            fh.write(bids_table_bytes(kind, content))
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
    if k.name == "used_settings" and not isinstance(content, (bytes, bytearray)):
        raise TypeError("a settings snapshot is written from its bytes: "
                        "meg_qc.calculation.settings_reading.settings_snapshot(<the settings file>)")
    if k.name in K.TIMINGS and not isinstance(content, (bytes, bytearray)):
        raise TypeError(f"a log's {k.name} file is written from its bytes: meg_qc.timing.timings_tsv(<its levels>) "
                        "or meg_qc.timing.stage_timings_tsv(<its stages>)")
    return _write_at(k, content, path_for(analysis, k, recording, **params))


def write_beside(found: Found, kind, content, **params) -> Path:
    """Write ``content`` as ``kind`` (a kind of a recording's calculation
    folder) beside ``found``, a file of the same recording, in the folder its
    other results are in, whichever layout or released form wrote them,
    under the name today's version gives it (a split recording's file
    without ``split``, beside 1.2.0's that have it). Returns the path."""
    other = _beside(found, kind, params, as_written=False)
    if other is None:
        raise ValueError(f"{found.relpath} is not a recording's output, so nothing is written beside it")
    return _write_at(K.kind(kind), content, Path(other.path))


def _write_at(k: K.Kind, content, path: Path) -> Path:
    """Write ``content`` as ``k`` into ``path`` through a temporary sibling."""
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


#: The kinds of a GQI attempt (their ``attempt`` value numbers it).
_ATTEMPT_KINDS = ("gqi_recording", "gqi_table", "gqi_settings")


def next_attempt(analysis: Analysis, inventory: Optional[Inventory] = None) -> int:
    """The number of the next GQI attempt: one more than the highest attempt
    the analysis folder holds a file of (a recording's summary, a group
    table, or the settings, which an attempt that found no recording writes
    alone), in any layout; 1 when none. ``inventory``: a scan of the
    analysis made already (:func:`scan`); only files in ``analysis.root``
    count. MEEGqc 1.2.0 made an empty ``summary_reports/global_quality_index_<N>``
    folder when an attempt found no recording: such a folder counts too."""
    inventory = scan(analysis) if inventory is None else inventory
    root = Path(analysis.root)
    numbers = [int(f.param("attempt")) for f in inventory.found + inventory.duplicates
               if f.kind in _ATTEMPT_KINDS and f.param("attempt") and _listed_from(f, root)]
    prefix = K.GQI_ATTEMPT_FOLDER.split("{", 1)[0]
    try:
        for entry in os.scandir(root / K.SUMMARY_REPORTS):
            tail = entry.name[len(prefix):] if entry.name.startswith(prefix) else ""
            if tail.isdigit() and entry.is_dir():
                numbers.append(int(tail))
    except (FileNotFoundError, NotADirectoryError):
        pass
    return max(numbers) + 1 if numbers else 1
