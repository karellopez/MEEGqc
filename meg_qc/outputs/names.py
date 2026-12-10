"""What a recording is called, and what a file name says.

An output of a recording is named after the recording's raw file: its BIDS
entities, labels verbatim (``run-01`` stays ``run-01``), in
:data:`ENTITY_ORDER`, then ``desc-<what>`` and the modality
(``sub-009_ses-1_task-deduction_run-1_desc-STDs_meg.tsv``). ``split`` is not
one of them: a FIF recording saved in parts (``split-01``, ``split-02``) is
one recording, which MNE reads as one, so its outputs are named without it
(MEEGQC_NEXT_ROUND_PLAN 14e). Versions up to 1.2.0 kept ``split-01`` in the
names; the layouts read those names as the same recording. This module turns
a raw file into a :class:`Recording` and a file name into its parts; it does
no I/O.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Optional, Tuple

from .kinds import MODALITIES

#: The order of the BIDS entities in a name: the union of the three schema
#: models ancpbids writes with (1.8.0, 1.9.0, 1.10.0), each of which orders
#: its own entities the same way (a test checks). 1.8.0 has ``atlas`` where
#: the later two have ``seg``; neither is in a MEG or EEG raw name.
ENTITY_ORDER: Tuple[str, ...] = (
    "sub", "ses", "sample", "task", "tracksys", "acq", "nuc", "voi", "ce", "trc", "stain",
    "rec", "dir", "run", "mod", "echo", "flip", "inv", "mt", "part", "proc", "hemi", "space",
    "split", "recording", "chunk", "seg", "atlas", "res", "den", "label", "desc",
)
_RANK = {key: i for i, key in enumerate(ENTITY_ORDER)}

#: A ``key-label`` pair in a raw file name: the rule by which 1.1.1 to 1.2.0
#: put the raw labels back onto what ancpbids named (``_raw_entities``), and by
#: which the calculation names its outputs now.
_RAW_ENTITY = re.compile(r"([a-zA-Z]+)-([a-zA-Z0-9]+)")
_ENTITY = re.compile(r"([a-zA-Z]+)-([a-zA-Z0-9]+)")
_SUFFIX = re.compile(r"[a-zA-Z0-9]+")


class UnknownEntity(KeyError):
    """A raw file name holds an entity that no BIDS schema MEEGqc writes with
    knows, so no output name can be made for it."""

    def __str__(self):
        return str(self.args[0]) if self.args else ""


#: The entity of a recording saved in parts, which no output name carries.
SPLIT = "split"

#: The entities whose label is an index (BIDS: a non-negative integer, with
#: or without leading zeros): ``run-01`` and ``run-1`` are one run.
INDEX_ENTITIES = frozenset({"run", "echo", "flip", "inv", "chunk"})


def _as_index(key: str, label: str) -> str:
    return str(int(label)) if key in INDEX_ENTITIES and label.isdigit() else label


def same_entities(a, b) -> bool:
    """True when the ``(key, label)`` pairs ``a`` and ``b`` name one
    recording: the same keys in the same order, each label the same, an
    index's (:data:`INDEX_ENTITIES`) as the number it is."""
    return len(a) == len(b) and all(key == other and _as_index(key, label) == _as_index(other, its)
                                    for (key, label), (other, its) in zip(a, b))


@dataclass(frozen=True)
class Recording:
    """One recording, as its outputs are named: its entities (labels verbatim,
    in :data:`ENTITY_ORDER`, without ``desc`` and ``split``) and its modality."""

    entities: Tuple[Tuple[str, str], ...]
    #: "meg" or "eeg": the folder and suffix of its outputs (an EEG-typed
    #: channel of a MEG recording writes ``_meg`` files).
    modality: str

    def entity(self, key: str) -> Optional[str]:
        """The label of entity ``key``, None when the name has none."""
        for k, v in self.entities:
            if k == key:
                return v
        return None

    @property
    def subject(self) -> Optional[str]:
        return self.entity("sub")

    @property
    def session(self) -> Optional[str]:
        return self.entity("ses")

    @property
    def stem(self) -> str:
        """``sub-009_ses-1_task-deduction_run-1``: the entities as a name."""
        return "_".join(f"{k}-{v}" for k, v in self.entities)


def ordered(entities, modality: str) -> Recording:
    """A :class:`Recording` from ``(key, label)`` pairs in any order, without
    ``desc`` and ``split`` (:data:`SPLIT`: the parts of a recording are one
    recording); :class:`UnknownEntity` for a key outside :data:`ENTITY_ORDER`."""
    pairs = dict(entities)
    pairs.pop("desc", None)
    pairs.pop(SPLIT, None)
    unknown = [k for k in pairs if k not in _RANK]
    if unknown:
        raise UnknownEntity(
            f"the entity {unknown[0]!r} is not a BIDS entity MEEGqc can name an output with "
            f"(it knows {', '.join(ENTITY_ORDER)})")
    if "sub" not in pairs:
        raise UnknownEntity("a recording's name must have a subject (sub-<label>)")
    return Recording(tuple(sorted(pairs.items(), key=lambda kv: _RANK[kv[0]])), modality)


def recording_from_raw(raw_path, modality: Optional[str] = None) -> Recording:
    """The recording of the raw file ``raw_path`` (a FIF, a CTF ``.ds``
    folder, an EEG file): its entities from its name, labels verbatim; a
    ``desc`` in a raw name is not kept (the output's desc replaces it, as
    ancpbids did), nor ``split`` (every part of a split recording is the
    same recording). :class:`UnknownEntity` (a ``KeyError``, as ancpbids
    raised) for a key no schema has.

    ``modality`` is "meg" or "eeg"; None takes the raw name's BIDS suffix
    (``_meg``, ``_eeg``), which is what the calculation knows before it has
    read the recording (a ``ValueError`` when the name has neither)."""
    name = os.path.basename(os.fspath(raw_path).rstrip("/\\"))
    stem = name.split(".")[0]
    if modality is None:
        modality = stem.rpartition("_")[2]
        if modality not in MODALITIES:
            raise ValueError(f"the raw file name {name!r} ends in neither _meg nor _eeg, "
                             "so it says no modality")
    return ordered(_RAW_ENTITY.findall(stem), modality)


def in_order(pairs) -> bool:
    """True when the ``(key, label)`` pairs of a name are each a key of
    :data:`ENTITY_ORDER`, once, in its order (``split`` included: where
    versions up to 1.2.0 put it)."""
    ranks = [_RANK.get(key) for key, _label in pairs]
    return None not in ranks and all(a < b for a, b in zip(ranks, ranks[1:]))


def has_split(pairs) -> bool:
    """True when the ``(key, label)`` pairs of a name hold :data:`SPLIT`: a
    name of a version up to 1.2.0 (no name carries it since)."""
    return any(key == SPLIT for key, _label in pairs)


@dataclass(frozen=True)
class NameParts:
    """A BIDS-like file name taken apart: ``<entities>[_desc-<desc>]_<suffix><extension>``."""

    entities: Tuple[Tuple[str, str], ...]
    desc: Optional[str]
    suffix: str
    extension: str


def parse_name(file_name: str) -> Optional[NameParts]:
    """``sub-009_ses-1_desc-STDs_meg.tsv`` as its parts, or None when the name
    is not ``[<key>-<label>_...][desc-<desc>_]<suffix><extension>``. The desc
    is everything between ``desc-`` and the suffix, so released versions'
    names with underscores in it (``desc-Noisy_epochs_on_std_base_mag``) are
    read too. The extension starts at the first dot."""
    if not file_name or file_name.startswith("."):
        return None
    body, dot, rest = file_name.partition(".")
    extension = dot + rest
    desc = None
    if body.startswith("desc-"):
        head, tail = "", body[len("desc-"):]
    else:
        head, sep, tail = body.partition("_desc-")
        if not sep:
            head, tail = body, None
    if tail is not None:
        desc, sep, suffix = tail.rpartition("_")
        if not sep or not desc:
            return None
    else:
        head, sep, suffix = head.rpartition("_")
        if not sep and _ENTITY.fullmatch(suffix):
            return None
    if not _SUFFIX.fullmatch(suffix):
        return None
    entities = []
    for token in head.split("_") if head else ():
        found = _ENTITY.fullmatch(token)
        if not found:
            return None
        entities.append((found.group(1), found.group(2)))
    return NameParts(tuple(entities), desc, suffix, extension)


@dataclass(frozen=True)
class Matched:
    """What a layout read from a path: the kind, the recording (None above the
    recording level), the values of its name, and which released form."""

    kind: str
    recording: Optional[Recording]
    params: Tuple[Tuple[str, str], ...]
    layout: str
    variant: str
