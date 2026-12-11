"""What a conversion from one file layout to the other does, before it does
it (roadmap 2.6a, :mod:`meg_qc.outputs.convert`): what converts, where the
converted folder goes, and what becomes of each file; and how that is said.

What converts (:func:`unit_of`): a MEEGqc folder as a whole (its own
analysis and every profile, the profile hierarchy kept; a folder named as up
to 1.0.7, ``Meg_QC``, too), or one profile's folder. Where it goes
(:func:`destination_of`): a copy beside it, ``<name>-<layout>`` (the profile
``<id>-<layout>`` beside a profile); a copy ``<DIR>/MEEGqc`` (``output``); or
the folder itself (``in_place``). It is written into a hidden folder first
(:func:`staging_of`), beside the destination on the same disk, never in a
``profiles`` folder, where it would be listed as a profile. Refused
(:class:`Refused`, nothing written): a destination that exists, a copy
inside the folder it converts, and a profile that would need the MEEGqc
folder files of its layout beside an analysis of the other one (MEEGqc never
mixes the two layouts in one folder, roadmap 2.5).

What becomes of each file (:func:`plan`), from one scan of each analysis
folder (:func:`meg_qc.outputs.scan`, the folder's layout and form as
:func:`meg_qc.outputs.held` judges them; a folder of both layouts is read as
the BIDS layout's): a file of a kind the target layout places is a
:class:`Move` to that place, a recording's file named as its raw file is
(:func:`meg_qc.outputs.released.raw_named`); the descriptions, the READMEs and
``.bidsignore`` files and the files a BIDS rule defines are made for the
target layout (:mod:`meg_qc.outputs.convert`); a file no kind matches, or of
a kind the target layout has no place for, is copied unchanged to the same
place; what is not carried over is listed with its reason (an older copy of
a converted file, a run's temporary files, the operating system's files).
A file an earlier version wrote that the target layout has no place for (a
kind no version writes any more, a name without a value today's names need)
is kept unchanged too, read by no command: at its place, unless the target
layout's folder would then hold a file another layout writes there (MEEGqc
never mixes two layouts in one folder); then in the analysis folder's
``retired/`` folder (:data:`meg_qc.outputs.kinds.RETIRED`), at its relative
path below it, where no kind names a file and which the BIDS layout's
``.bidsignore`` leaves out. An analysis folder already in the target
layout's form is copied as it is.
"""
from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, FrozenSet, Iterator, List, Optional, Tuple

from . import convert_changes as C
from . import formats
from . import kinds as K
from . import released
from .released import RETIRED_WHY
from .files import (LAYOUTS, MEEGQC_FOLDER_FILES, Found, Inventory, found_for, held, is_analysis_folder, read,
                    scan)
from .folders import DERIVATIVES_FOLDER, MEEGQC_FOLDER, OLD_MEEGQC_FOLDER, PROFILES_FOLDER, Analysis
from .split_reports import as_split, is_split, split_folders

#: An analysis's descriptions, and the files a layout writes beside them.
DESCRIPTIONS = ("description", "holder_description")
LAYOUT_TEXTS = ("readme", "bidsignore", "holder_readme", "holder_bidsignore")
#: Files the operating system leaves in folders.
_OS_FILES = frozenset({".DS_Store", "Thumbs.db", "desktop.ini"})
#: A run's temporary folders at the top of an analysis folder.
_TEMPORARY = frozenset({K.TEMPORARY, K.OLD_TEMPORARY})
#: Why a split report's other pages and its plotly.js are copied unchanged:
#: its settings row, which a conversion changes, is in its index.
SPLIT_WHY = "a page of a split report, or its plotly.js"
#: Why a run's temporary files are not carried over.
_TEMPORARY_WHY = "a run's temporary files, deleted by the next run"


class Refused(ValueError):
    """A conversion that is not started; the text says why and what to do."""


@dataclass(frozen=True)
class Unit:
    """What a conversion converts: the MEEGqc folder ``holder`` as a whole,
    or its profile ``profile`` (``folder``: as given)."""

    folder: Path
    holder: Path
    profile: Optional[str]
    dataset: Path


@dataclass(frozen=True)
class Move:
    """A file of the source, and the same file in the converted folder."""

    source: Found
    target: Found


@dataclass
class Part:
    """One analysis folder of a conversion: where it is read and written,
    and what becomes of each of its files."""

    source: Analysis
    target: Analysis
    #: The (layout, form) pairs its own files are in.
    pairs: FrozenSet[Tuple[str, str]]
    #: Converted (its layout or form is not the target's; the MEEGqc
    #: folder's own files convert whenever a profile does), or copied as it is.
    converts: bool = True
    moves: List[Move] = field(default_factory=list)
    #: Copied unchanged: (relpath, source, target, why).
    kept: List[Tuple[str, Path, Path, str]] = field(default_factory=list)
    #: Not carried over: (relpath, why).
    left: List[Tuple[str, str]] = field(default_factory=list)
    #: The source's files a BIDS rule defines (made again from the converted
    #: tables, and compared).
    derived: List[Found] = field(default_factory=list)
    #: The source's descriptions by kind, and its READMEs and .bidsignore files.
    descriptions: Dict[str, Found] = field(default_factory=dict)
    texts: List[Found] = field(default_factory=list)
    #: Its recordings with results, and those without a Summary.
    recordings: int = 0
    unsummarized: int = 0
    #: A profile folder's (access, modification) times in ns, which the copy keeps.
    times: Optional[Tuple[int, int]] = None
    #: The recordings of its raw files (:class:`meg_qc.outputs.Recording`), as
    #: they name them: what a converted file of a recording is named after
    #: (:func:`meg_qc.outputs.released.raw_named`).
    raws: tuple = ()
    #: What was said about it (its run log's lines).
    notes: List[str] = field(default_factory=list)


@dataclass
class Plan:
    """A conversion of ``unit`` to ``layout``, made as ``mode`` says (``beside``,
    ``output``, ``in-place``): ``destination`` is put in place at the end,
    written into ``staging`` first."""

    unit: Unit
    layout: str
    mode: str
    destination: Path
    staging: Path
    parts: List[Part]
    #: Files beside the profiles' folders in ``profiles/``: (relpath, source, target).
    loose: List[Tuple[str, Path, Path]] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# What converts, and where it goes
# --------------------------------------------------------------------------- #
def _dataset_of(holder: Path) -> Path:
    return holder.parent.parent if holder.parent.name == DERIVATIVES_FOLDER else holder.parent


def _holders_in(folder: Path) -> List[str]:
    """The MEEGqc folders in ``folder`` or its ``derivatives``."""
    places = [folder / name for name in (MEEGQC_FOLDER, OLD_MEEGQC_FOLDER)]
    places += [folder / DERIVATIVES_FOLDER / name for name in (MEEGQC_FOLDER, OLD_MEEGQC_FOLDER)]
    return [str(p) for p in places if p.is_dir()]


def unit_of(folder) -> Unit:
    """What converting ``folder`` converts; :class:`Refused` for a folder
    that is neither a MEEGqc folder nor a profile's folder (naming the
    MEEGqc folders in it)."""
    folder = Path(folder)
    if not folder.is_dir():
        raise Refused(f"{folder} is not a folder.")
    if folder.parent.name == PROFILES_FOLDER:
        holder = folder.parent.parent
        return Unit(folder, holder, folder.name, _dataset_of(holder))
    if is_analysis_folder(folder):
        return Unit(folder, folder, None, _dataset_of(folder))
    inside = _holders_in(folder)
    hint = f": give the MEEGqc folder itself ({', '.join(inside)})" if inside else ""
    raise Refused(f"{folder} is neither a MEEGqc folder nor a profile's folder{hint}.")


def destination_of(unit: Unit, layout: str, output=None, in_place: bool = False) -> Path:
    """Where the converted folder is put: ``<output>/MEEGqc``; the folder
    itself in place (one named ``Meg_QC``, as up to 1.0.7, becomes
    ``MEEGqc``); else a copy beside it, ``<name>-<layout>``."""
    name = MEEGQC_FOLDER if unit.holder.name == OLD_MEEGQC_FOLDER else unit.holder.name
    if output is not None:
        return Path(output) / MEEGQC_FOLDER
    if in_place:
        return unit.folder if unit.profile is not None else unit.folder.parent / name
    return unit.folder.parent / f"{unit.profile or name}-{layout}"


def staging_of(destination: Path, what: str) -> Path:
    """A hidden folder beside ``destination`` (beside the MEEGqc folder for a
    profile, so that the profiles' folder never lists it), on the same disk."""
    parent = destination.parent
    if parent.name == PROFILES_FOLDER:
        parent = parent.parent
    return parent / f".{destination.name}.{os.getpid()}.{what}"


def _inside(a: Path, b: Path) -> bool:
    """True when ``a`` is ``b`` or lies in it (both resolved, on one side)."""
    a, b = Path(os.path.abspath(a)).resolve(), Path(os.path.abspath(b)).resolve()
    return a == b or b in a.parents


def _refuse_destination(unit: Unit, destination: Path, in_place: bool) -> None:
    if in_place and unit.folder.is_symlink():
        raise Refused(f"{unit.folder} is a link: convert the folder it points to in place, or make a copy.")
    if in_place and destination == unit.folder:
        return
    if destination.exists():
        raise Refused(f"{destination} exists already: remove or rename it, or choose another folder with "
                      "--output.")
    if _inside(destination, unit.folder) or _inside(unit.folder, destination):
        raise Refused(f"the copy {destination} would be inside {unit.folder}: choose a folder outside it "
                      "with --output.")


def _refuse_beside_other(unit: Unit, layout: str, output) -> None:
    """A profile converted where it is needs the MEEGqc folder files of its
    layout beside the MEEGqc folder's own analysis: refused when that is of
    a layout without them (never two layouts in one folder, roadmap 2.5)."""
    if unit.profile is None or output is not None:
        return
    own = formats.holder_files(LAYOUTS[layout], MEEGQC_FOLDER_FILES)
    for other in sorted(held(unit.holder).layouts - {layout}):
        extra = own - formats.holder_files(LAYOUTS[other], MEEGQC_FOLDER_FILES)
        if extra:
            names = " and ".join(LAYOUTS[layout].relpath(kind) for kind in MEEGQC_FOLDER_FILES if kind in extra)
            raise Refused(f"{unit.holder} holds an analysis in {formats.layout_name(other)}, and the profile "
                          f"{unit.profile} in {formats.layout_name(layout)} needs {names} beside it: MEEGqc "
                          f"never mixes the two layouts in one folder. Convert {unit.holder} as a whole, or "
                          "the profile into another folder with --output.")


# --------------------------------------------------------------------------- #
# What becomes of each file
# --------------------------------------------------------------------------- #
def _reading_layout(layouts: FrozenSet[str], layout: str) -> str:
    """The layout a folder's shared files are read in: its own; for a folder
    of both, the one registered last (the BIDS layout's, which reads the
    MEEGqc folder's description apart from the derivative dataset's)."""
    present = [name for name in LAYOUTS if name in layouts]
    return present[-1] if present else layout


def key(found: Found) -> tuple:
    """What one file of an analysis is, whatever its layout: kind, recording, values."""
    return found.kind, found.recording, found.params


def _files_below(root: Path, skip_profiles: bool) -> Iterator[Tuple[str, Path, bool]]:
    """``(POSIX relpath, path, is a link to a folder)`` of every file below
    ``root``, spelled from ``root``; a link to a folder is not entered."""
    for top, dirs, names in os.walk(root):
        rel_top = Path(top).relative_to(root).parts
        if skip_profiles and not rel_top and PROFILES_FOLDER in dirs:
            dirs.remove(PROFILES_FOLDER)
        links = [d for d in dirs if os.path.islink(os.path.join(top, d))]
        dirs[:] = sorted(d for d in dirs if d not in links)
        for name in sorted(names) + sorted(links):
            parts = rel_top + (name,)
            yield "/".join(parts), Path(root).joinpath(*parts), name in links


def _unmatched(rel: str, is_link: bool) -> Optional[str]:
    """Why a file no kind matches is not carried over; None: it is copied."""
    name, top = rel.rpartition("/")[2], rel.split("/", 1)[0]
    if is_link:
        return "a link to a folder, not followed"
    if "/" in rel and top in _TEMPORARY:
        return _TEMPORARY_WHY
    if name in _OS_FILES or name.startswith("._"):
        return "a file the operating system keeps"
    return None


def _leave(part: Part, rel: str, why: str) -> None:
    """``rel`` not carried over; a run's temporary folder listed once."""
    if why == _TEMPORARY_WHY:
        rel = rel.split("/", 1)[0] + "/"
        if (rel, why) in part.left:
            return
    part.left.append((rel, why))


def _walk_unmatched(part: Part, inventory: Inventory) -> None:
    """The files of a part no kind matches: copied unchanged, or left out."""
    known = {Path(f.path) for f in inventory.found + inventory.duplicates}
    taken = {Path(m.target.path) for m in part.moves}
    pages = split_folders(part.moves)
    for rel, path, is_link in _files_below(Path(part.source.root), part.source.profile is None):
        if path in known or _with_its_index(part, rel, path, pages):
            continue
        target = Path(part.target.root).joinpath(*rel.split("/"))
        why = _unmatched(rel, is_link) or ("its place in the converted folder is a converted file's"
                                           if target in taken else None)
        if why is None:
            # Kept by an earlier conversion (in retired/), or a file of the user's.
            part.kept.append((rel, path, target, RETIRED_WHY if rel.startswith(K.RETIRED + "/")
                              else "no kind of MEEGqc's"))
        else:
            _leave(part, rel, why)


def _with_its_index(part: Part, rel: str, path: Path, pages: Dict[Path, Path]) -> bool:
    """A split report's other page or plotly.js (``pages``: each split
    report's folder, by the converted one's) is kept beside its index: True."""
    if path.parent not in pages:
        return False
    part.kept.append((rel, path, pages[path.parent] / path.name, SPLIT_WHY))
    return True


def _add_move(part: Part, found: Found) -> None:
    try:
        recording = released.raw_named(found.recording, part.raws)
        target = found_for(part.target, found.kind, recording, **dict(found.params))
        target = as_split(target) if is_split(found) else target
    except (K.NotInLayout, ValueError, KeyError):
        place = released.retired_place(part.target, found.relpath)
        part.kept.append((found.relpath, Path(found.path), Path(part.target.root).joinpath(*place.split("/")),
                          RETIRED_WHY))
        return
    part.moves.append(Move(found, target))


def _sort(part: Part, found: Found) -> None:
    """Where a file of the source goes in the plan."""
    if not part.converts:
        _add_move(part, found)
    elif released.empty_table(found):
        part.left.append((found.relpath, released.EMPTY_WHY))
    elif found.kind in DESCRIPTIONS:
        part.descriptions[found.kind] = found
    elif found.kind in LAYOUT_TEXTS:
        part.texts.append(found)
    elif found.kind in K.BIDS_FILES:
        part.derived.append(found)
    else:
        _add_move(part, found)


def _count_recordings(part: Part, inventory: Inventory) -> None:
    from meg_qc.summary_records import run_records

    records = run_records(inventory)
    part.recordings = len(records)
    part.unsummarized = sum("Summary" not in record.files for record in records.values())


def _new_part(unit: Unit, layout: str, source_root: Path, target_root: Path, profile: Optional[str],
              converts: Optional[bool]) -> Part:
    pairs = frozenset(held(source_root).pairs)
    reading = _reading_layout(frozenset(name for name, _variant in pairs), layout)
    source = Analysis(root=source_root, source=source_root, dataset=unit.dataset, layout=reading,
                      holder=unit.holder if profile is not None else None, profile=profile)
    target = Analysis(root=target_root, source=target_root, dataset=unit.dataset, layout=layout, profile=profile)
    if converts is None:
        converts = not pairs <= {(layout, LAYOUTS[layout].VARIANT)}
    return Part(source, target, pairs, converts)


def _part(unit: Unit, layout: str, source_root: Path, target_root: Path, *, profile: Optional[str],
          converts: Optional[bool] = None) -> Part:
    """One analysis folder's plan, from one scan."""
    part = _new_part(unit, layout, source_root, target_root, profile, converts)
    inventory = scan(part.source)
    part.raws = released.raw_recordings(part.source, inventory)
    for found in inventory.found:
        if not found.relpath.startswith(".."):  # the folders around: a profile's MEEGqc folder, an external one
            _sort(part, found)
    part.left += [(f.relpath, "an older copy of a file that is converted (the newest one)")
                  for f in inventory.duplicates]
    _walk_unmatched(part, inventory)
    _one_description(part)
    if part.converts:
        part.left += released.raw_copies(part.descriptions.values())
    _count_recordings(part, inventory)
    if profile is not None:
        stat = os.stat(source_root)
        part.times = (stat.st_atime_ns, stat.st_mtime_ns)
    return part


def apart(layout: str) -> bool:
    """True when ``layout`` puts the MEEGqc folder's description apart from
    the analysis's in a folder without profiles (the BIDS layout: the
    derivative dataset's is in ``calculation/``)."""
    try:
        return LAYOUTS[layout].relpath("holder_description") != LAYOUTS[layout].relpath("description")
    except K.NotInLayout:
        return True


def _one_description(part: Part) -> None:
    """In a layout that keeps one description in a MEEGqc folder without
    profiles, the source's derivative dataset's description is not carried
    over (the MEEGqc folder's is): said, with whether it says the same."""
    own, folder = part.descriptions.get("description"), part.descriptions.get("holder_description")
    if own is None or folder is None or part.target.profile is not None or apart(part.target.layout):
        return
    same = "it says the same" if read(own) == read(folder) else "its own GeneratedBy is not kept"
    part.left.append((own.relpath, f"the derivative dataset's description: {formats.layout_name(part.target.layout)} "
                                   f"keeps one here, the MEEGqc folder's ({same})"))


def _folder_part(unit: Unit, layout: str, staging: Path, converts: bool) -> Part:
    """The MEEGqc folder's own descriptions alone, for a profile copied into
    a new MEEGqc folder (``output``): what a profile's analysis keeps
    there."""
    part = _new_part(unit, layout, unit.holder, staging, None, converts)
    part.pairs = frozenset()
    for found in scan(part.source).found:
        if found.kind in DESCRIPTIONS:
            part.descriptions[found.kind] = found
    return part


def _profiles_of(holder: Path) -> Tuple[List[Path], List[Path]]:
    """The profiles' folders of a MEEGqc folder, and the other entries of its
    ``profiles`` folder."""
    folder = holder / PROFILES_FOLDER
    entries = sorted(folder.iterdir()) if folder.is_dir() else []
    profiles = [p for p in entries if p.is_dir() and not p.is_symlink() and not p.name.startswith(".")]
    return profiles, [p for p in entries if p not in profiles]


def _parts(unit: Unit, layout: str, staging: Path, output) -> Tuple[List[Part], List[Tuple[str, Path, Path]]]:
    if unit.profile is not None:
        target = staging / PROFILES_FOLDER / unit.profile if output is not None else staging
        part = _part(unit, layout, unit.folder, target, profile=unit.profile)
        return ([_folder_part(unit, layout, staging, part.converts), part] if output is not None else [part]), []
    profiles, others = _profiles_of(unit.holder)
    parts = [_part(unit, layout, p, staging / PROFILES_FOLDER / p.name, profile=p.name) for p in profiles]
    converts = True if any(p.converts for p in parts) else None
    own = _part(unit, layout, unit.holder, staging, profile=None, converts=converts)
    loose = [(f"{PROFILES_FOLDER}/{p.name}", p, staging / PROFILES_FOLDER / p.name) for p in others]
    return [own] + parts, loose


def plan(folder, layout: str, *, output=None, in_place: bool = False) -> Plan:
    """What converting ``folder`` to ``layout`` writes, copies and leaves
    out, and where (nothing is written); :class:`Refused` when it cannot
    start."""
    unit = unit_of(folder)
    destination = destination_of(unit, layout, output, in_place)
    _refuse_destination(unit, destination, in_place)
    _refuse_beside_other(unit, layout, output)
    staging = staging_of(destination, "converting")
    parts, loose = _parts(unit, layout, staging, output)
    mode = "in-place" if in_place else ("output" if output is not None else "beside")
    return Plan(unit, layout, mode, destination, staging, parts, loose)


def final_root(plan: Plan, part: Part) -> Path:
    """Where a part's analysis folder is once the converted folder is in place."""
    rel = Path(part.target.root).relative_to(plan.staging)
    return plan.destination.joinpath(*rel.parts)


# --------------------------------------------------------------------------- #
# How it is said
# --------------------------------------------------------------------------- #
def _forms(pairs) -> str:
    if not pairs:
        return "no output of its own"
    return " and ".join(f"{formats.layout_name(layout)} (form {variant})" for layout, variant in sorted(pairs))


def _by_kind(part: Part) -> str:
    counts = Counter(m.source.kind for m in part.moves)
    counts.update(f.kind for f in part.derived + part.texts + list(part.descriptions.values()))
    order = [k.name for k in K.KINDS]
    return ", ".join(f"{kind} {n}" for kind, n in sorted(counts.items(), key=lambda kv: order.index(kv[0])))


def _listed(title: str, items: List[Tuple[str, str]], at_most: int = 10) -> List[str]:
    if not items:
        return []
    lines = [f"___MEGqc___:   {title} ({len(items)}):"]
    lines += [f"___MEGqc___:     {rel}: {why}" for rel, why in items[:at_most]]
    return lines + ([f"___MEGqc___:     ... and {len(items) - at_most} more"] if len(items) > at_most else [])


def writes(layout: str, kind: str) -> bool:
    """True when ``layout`` has a place for ``kind`` (a file of an analysis folder's own)."""
    try:
        LAYOUTS[layout].relpath(kind)
    except K.NotInLayout:
        return False
    return True


def _made(part: Part, layout: str) -> str:
    """What the conversion makes in a part."""
    made = []
    if part.unsummarized:
        made.append(f"the summaries of {part.unsummarized} recording(s) that lack them")
    if LAYOUTS[layout].BIDS_DEFINED and part.recordings:
        made.append(f"the files a BIDS rule defines, for each of its {part.recordings} recording(s)")
    texts = ", README and .bidsignore files" if writes(layout, "readme") else ""
    return "; ".join(made + [f"its descriptions (each with the conversion's GeneratedBy entry){texts}"])


def _not_carried(part: Part, layout: str) -> List[Tuple[str, str]]:
    left = list(part.left)
    for found in part.texts:
        if not writes(layout, found.kind):
            left.append((found.relpath, f"made from the folder's names by {formats.layout_name(found.layout)}"))
    if not LAYOUTS[layout].BIDS_DEFINED:
        left += [(f.relpath, f"made from the tables by {formats.layout_name(f.layout)}: checked to be made again "
                             "equal from the converted tables") for f in part.derived]
    return left


def part_lines(part: Part, layout: str) -> List[str]:
    """What becomes of a part's files, in a few lines."""
    name = formats.layout_name(layout)
    files = len(part.moves) + len(part.kept) + len(part.derived) + len(part.texts) + len(part.descriptions)
    out = [f"___MEGqc___: {part.source.root}: {files} file(s) in {_forms(part.pairs)}."]
    if not part.converts:
        return out + [f"___MEGqc___:   in {name} already: copied as it is."]
    moved = sum(m.target.relpath != m.source.relpath for m in part.moves)
    changed = sorted({C.CHANGES[m.source.kind] for m in part.moves if m.source.kind in C.CHANGES})
    out += [f"___MEGqc___:   by kind: {_by_kind(part) or 'none'}.",
            f"___MEGqc___:   written in {name}: {len(part.moves)} file(s), {moved} at another place, changed "
            f"where they name the layout or a file's hash: {', '.join(changed) or 'none'}.",
            f"___MEGqc___:   made: {_made(part, layout)}."]
    out += _listed("copied unchanged to the same place",
                   [(rel, why) for rel, _s, _t, why in part.kept if why != RETIRED_WHY])
    out += _listed(f"kept unchanged, {RETIRED_WHY}", released.kept_where(part.kept, part.target.root))
    out += _listed("named as the raw file names its recording", released.renamed(part.moves))
    return out + _listed("not carried over", _not_carried(part, layout))


def plan_lines(plan: Plan) -> List[str]:
    """What the conversion does, part by part, and where it goes; each part's
    lines are also its notes (its log's)."""
    lines = []
    for part in plan.parts:
        part.notes = part_lines(part, plan.layout)
        lines += part.notes
    if plan.loose:
        lines.append(f"___MEGqc___: {len(plan.loose)} other file(s) in {plan.unit.holder / PROFILES_FOLDER}: "
                     "copied unchanged.")
    where = f"in place of {plan.unit.folder}" if plan.mode == "in-place" else f"a copy, {plan.destination}"
    lines.append(f"___MEGqc___: The converted folder, in {formats.layout_name(plan.layout)}: {where}.")
    return lines


def how_to_use(plan: Plan) -> str:
    """The last line: where the converted folder is and how to read it."""
    name, unit = formats.layout_name(plan.layout), plan.unit
    if plan.mode == "in-place":
        renamed = f" (now {plan.destination})" if plan.destination != unit.folder else ""
        return f"___MEGqc___: {unit.folder}{renamed} is in {name} now; every command reads it as before."
    if plan.mode == "output":
        profile = f" --analysis_mode reuse-profile --analysis_id {unit.profile}" if unit.profile else ""
        return (f"___MEGqc___: The copy is {plan.destination}: every command reads it with --derivatives_output "
                f"{plan.destination.parent} --output_layout literal{profile}.")
    if unit.profile:
        return (f"___MEGqc___: The copy is {plan.destination}, the profile {plan.destination.name}: every command "
                f"reads it with --analysis_mode reuse-profile --analysis_id {plan.destination.name}.")
    return (f"___MEGqc___: The copy is {plan.destination}. The QC Viewer and meegqc-summarize read it there; to use "
            f"it in place of {unit.folder}, move that away and rename the copy "
            f"{destination_of(unit, plan.layout, in_place=True).name} (or convert with --in-place).")
