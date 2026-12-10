"""What MEEGqc does with what only RELEASED versions wrote (roadmap 2.6b):
the forms their output folders have that today's writers never produce,
found by running those versions (``scripts/released_outputs.py``).

* The reports and the Global Quality Index build nothing from a folder
  named as up to 1.0.7 (``Meg_QC``, decision D3): :func:`legacy_refusal`
  says so and gives, for each dataset, the command that converts its folder.
* In a layout conversion (:mod:`meg_qc.outputs.convert_plan`,
  :mod:`meg_qc.outputs.convert`):

  - a file of a kind no version writes any more, or named without a value
    today's names need (0.6.4's per-metric reports and GQI figures), is kept
    unchanged, read by no command (:data:`RETIRED_WHY`): at its place, unless
    the target layout's folder would then hold a file another layout writes
    there (a folder of two layouts, which every later run refuses); then in
    the analysis folder's ``retired/`` (:data:`meg_qc.outputs.kinds.RETIRED`,
    :func:`retired_place`);
  - a table that holds nothing, not even a header (the one-byte stimulus
    file up to 1.2.0 wrote for a recording without a stimulus channel), is
    left out (:func:`empty_table`, :data:`EMPTY_WHY`);
  - a description MEEGqc did not write itself (every version up to 1.2.0 let
    ancpbids copy the raw dataset's description into the MEEGqc folder, and
    0.7.x wrote a stub into a profile's) is replaced by MEEGqc's own, as the
    next step of today's version would write it (:func:`description_of`),
    the raw dataset's name and DOI taken from that copy when no dataset is
    beside the folder (a literal output folder);
  - a recording's outputs are named as its raw file is (:func:`raw_named`):
    1.0.7 and 1.1.0 named, through ancpbids, the outputs of a raw ``run-01``
    with ``run-1``, so a later calculation would name the same recording
    ``run-01`` beside them and later reports count it twice.
"""
from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from . import formats
from . import kinds as K
from .files import LAYOUTS, MEEGQC_FOLDER_FILES, Found, Inventory, found_for, read, select
from .location import (CONVERT_COMMAND, DERIVATIVES_FOLDER, LEGACY_DERIVATIVES_HINT, OLD_MEEGQC_FOLDER, Analysis,
                       has_only_legacy_derivatives, output_roots)
from .names import Recording, recording_from_raw, same_entities

#: Why a file is kept unchanged that the target layout has no place for.
RETIRED_WHY = "written by an earlier version, read by no command"
#: Why an empty table is not carried over.
EMPTY_WHY = ("an empty table, no header and no value: what versions up to 1.2.0 wrote for a recording without a "
             "stimulus channel, where today's version writes no file")
#: Why a description MEEGqc did not write itself is not carried over.
RAW_COPY_WHY = ("a description that names no version of MEEGqc (an earlier version's: ancpbids' copy of the raw "
                "dataset's description, or a profile's stub): MEEGqc's own description of this folder is written "
                "in its place, the raw dataset's DOI as its SourceDatasets")
#: The program ancpbids named in the GeneratedBy of its copy of the raw
#: dataset's description.
_ANCPBIDS_GENERATOR = "MEG QC Pipeline"
#: The largest file read to tell whether a table is empty.
_EMPTY_AT_MOST = 64


# --------------------------------------------------------------------------- #
# The reports refuse a Meg_QC folder (decision D3)
# --------------------------------------------------------------------------- #
def old_meegqc_folder(dataset: str, external: Optional[str] = None, output_layout: str = "bids") -> Optional[str]:
    """The ``Meg_QC`` folder the reports of ``dataset`` would read when
    :func:`meg_qc.outputs.location.has_only_legacy_derivatives` says it holds
    only outputs of 1.0.7 or earlier; None otherwise. Reads only."""
    if not has_only_legacy_derivatives(dataset, external, output_layout=output_layout):
        return None
    _root, derivatives = output_roots(dataset, external, output_layout=output_layout)
    for base in (derivatives, os.path.join(dataset, DERIVATIVES_FOLDER)):
        if os.path.isdir(os.path.join(base, OLD_MEEGQC_FOLDER)):
            return os.path.join(base, OLD_MEEGQC_FOLDER)
    return None


def legacy_refusal(datasets, outputs: Dict, output_layout: str = "bids") -> List[str]:
    """What the reports and the GQI say instead of reading ``datasets`` when
    one holds only outputs of 1.0.7 or earlier (``outputs`` maps a dataset to
    its output folder, or None): the hint and, for each such dataset, the
    command that converts its folder; ``[]`` when none does."""
    found = [(ds, old_meegqc_folder(ds, outputs.get(ds), output_layout)) for ds in datasets]
    lines = [f"___MEGqc___:   {ds}: {CONVERT_COMMAND} {folder} --to meegqc --in-place"
             for ds, folder in found if folder is not None]
    return ["___MEGqc___: " + LEGACY_DERIVATIVES_HINT] + lines if lines else []


# --------------------------------------------------------------------------- #
# Files only earlier versions wrote, in a conversion
# --------------------------------------------------------------------------- #
def retired_place(target: Analysis, rel: str) -> str:
    """Where a file the layout of ``target`` (a converted analysis folder) has
    no place for is kept, its relpath there: ``rel`` itself, unless that
    layout's folder would then hold a file another layout writes at that
    place (the MEEGqc layout's GQI figure of 0.6.4 in the BIDS layout); then
    ``retired/<rel>``."""
    claims = formats.claims(rel, LAYOUTS, frozenset(MEEGQC_FOLDER_FILES), target.profile is None)
    return f"{K.RETIRED}/{rel}" if {m.layout for m in claims} - {target.layout} else rel


def kept_where(kept, root) -> List[Tuple[str, str]]:
    """Of a part's files copied unchanged, ``kept`` (``(relpath, source,
    target, why)``, written below ``root``), those an earlier version wrote
    and no command reads, each with where it is kept."""
    out = []
    for rel, _source, target, why in kept:
        if why == RETIRED_WHY:
            place = Path(target).relative_to(root).as_posix()
            out.append((rel, "at its place" if place == rel else f"in {place}"))
    return out


def kept_line(parts) -> Optional[str]:
    """The line that says how many files an earlier version wrote are kept
    unchanged, read by no command, and where; ``parts``: for each part of a
    conversion, its folder once in place, its files copied unchanged and the
    folder they were written below. None when there are none."""
    places = [str(final / K.RETIRED) if Path(target).relative_to(root).parts[0] == K.RETIRED
              else f"{final} (at their places)"
              for final, kept, root in parts for _rel, _source, target, why in kept if why == RETIRED_WHY]
    if not places:
        return None
    return (f"___MEGqc___: Kept unchanged, {RETIRED_WHY}: {len(places)} file(s), in "
            f"{', '.join(sorted(set(places)))}.")


def empty_table(found: Found) -> bool:
    """True when ``found`` is a table that holds nothing, not even a header."""
    if K.kind(found.kind).form != "table":
        return False
    try:
        return os.path.getsize(found.path) <= _EMPTY_AT_MOST and not Path(found.path).read_bytes().strip()
    except OSError:
        return False


def written_by_meegqc(description) -> bool:
    """True when ``description`` (a ``dataset_description.json``'s content)
    is one MEEGqc wrote itself: its GeneratedBy names a version of MEEGqc."""
    from meg_qc.derivative_description import meegqc_entries

    return isinstance(description, dict) and bool(meegqc_entries(description))


def raw_copy(description) -> dict:
    """The raw dataset's description ``description`` is a copy of (ancpbids'
    copy up to 1.2.0: the raw dataset's own keys and one GeneratedBy object
    naming "MEG QC Pipeline"); {} for any other."""
    entries = description.get("GeneratedBy") if isinstance(description, dict) else None
    return description if isinstance(entries, dict) and entries.get("Name") == _ANCPBIDS_GENERATOR else {}


def raw_copies(descriptions: Iterable[Found]) -> List[Tuple[str, str]]:
    """The descriptions of ``descriptions`` MEEGqc did not write itself, each
    with why it is not carried over: ``(relpath, why)``."""
    out = []
    for found in descriptions:
        try:
            content = read(found)
        except ValueError:
            continue
        if isinstance(content, dict) and not written_by_meegqc(content):
            out.append((found.relpath, RAW_COPY_WHY))
    return out


def raw_copy_of(source: Analysis) -> Optional[Path]:
    """The MEEGqc folder of the analysis ``source`` when its description (at
    that folder's top, in either layout) is an earlier version's copy of the
    raw dataset's (:func:`raw_copy`): where the raw dataset's description is
    when no dataset is beside the folder. None otherwise."""
    holder = Path(source.holder or source.root)
    folder = replace(source, root=holder, source=holder, holder=None, profile=None)
    for kind in ("holder_description", "description"):
        try:
            found = found_for(folder, kind)
        except (K.NotInLayout, ValueError):
            continue
        if Path(found.path) == holder / K.DESCRIPTION_FILE:
            try:
                return holder if raw_copy(read(found)) else None
            except (OSError, ValueError):
                return None
    return None


def recorded_description(analysis: Analysis, kind: str = "description", raw: Optional[Path] = None) -> dict:
    """The description :func:`meg_qc.derivative_description.describe` gives
    ``analysis`` from what it records (the versions its profile manifests
    name, the raw dataset's description; the one in the folder ``raw`` when
    the dataset's folder holds none: a MEEGqc folder in a literal output
    folder), without the entry it would open for this version when no step
    is named: what a conversion adds its entry to."""
    from meg_qc.derivative_description import describe

    if raw is not None and not (Path(analysis.dataset) / K.DESCRIPTION_FILE).is_file():
        analysis = replace(analysis, dataset=raw)
    out = describe(analysis, kind)
    history = out["GeneratedBy"]
    if history and "Description" not in history[-1]:
        history.pop()
    return out


def description_of(found: Optional[Found], source: Analysis, target: Analysis, kind: str,
                   raw: Optional[Path]) -> dict:
    """The content a conversion gives the description ``kind`` of ``target``
    before its own entry: ``found``'s (the source's file), MEEGqc's own of the
    source in place of one MEEGqc did not write itself, or, without a file, as
    a step describes the target. ``raw``: :func:`raw_copy_of` the source."""
    if found is None:
        return recorded_description(target, kind, raw)
    content = read(found)
    return content if written_by_meegqc(content) else recorded_description(source, raw=raw)


# --------------------------------------------------------------------------- #
# A recording named as its raw file is (open question 3, answered 2026-12-10)
# --------------------------------------------------------------------------- #
#: Where a raw dataset's recordings are, below it (a subject's datatype
#: folder, with or without a session).
_RAW_FILES = ("sub-*/*/*_meg.*", "sub-*/*/*_eeg.*", "sub-*/ses-*/*/*_meg.*", "sub-*/ses-*/*/*_eeg.*")


def _named(names) -> List[Recording]:
    out = []
    for name in names:
        try:
            out.append(recording_from_raw(name))
        except (KeyError, ValueError):  # a name no output is named after
            continue
    return out


def raw_recordings(analysis: Analysis, inventory: Inventory) -> Tuple[Recording, ...]:
    """The recordings of the raw files the analysis was computed from, as
    their files name them: those of the raw dataset beside it, else (a
    literal output folder, or a dataset no longer there) those its settings
    snapshots list."""
    dataset = Path(analysis.dataset)
    names = ([p.name for pattern in _RAW_FILES for p in dataset.glob(pattern)]
             if (dataset / K.DESCRIPTION_FILE).is_file() else [])
    return tuple(dict.fromkeys(_named(names or _listed(inventory))))


def _listed(inventory: Inventory) -> List[str]:
    """The raw files the settings snapshots of ``inventory`` list."""
    names: List[str] = []
    for found in select(inventory, "used_settings_recordings"):
        try:
            names += [n for listed in (read(found) or {}).values() for n in (listed or [])]
        except (OSError, ValueError, AttributeError):
            continue
    return names


def raw_named(recording: Optional[Recording], raws: Iterable[Recording]) -> Optional[Recording]:
    """``recording`` (an output's) named as its raw file of ``raws`` is, its
    modality kept: the raw recording with the same entities, an index's label
    read as the number it is (``run-1`` is a raw ``run-01``). ``recording``
    itself when none, or more than one, is."""
    if recording is None:
        return None
    same = {raw.entities for raw in raws if same_entities(raw.entities, recording.entities)}
    return Recording(same.pop(), recording.modality) if len(same) == 1 else recording


def renamed(moves) -> List[Tuple[str, str]]:
    """The moves of a conversion (:class:`meg_qc.outputs.convert_plan.Move`)
    whose file is named after its raw file's recording, not as it was:
    ``(relpath, its new name)``."""
    return [(m.source.relpath, f"now {m.target.relpath}") for m in moves
            if m.target.recording is not None and m.target.recording != m.source.recording]
