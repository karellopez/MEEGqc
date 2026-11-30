"""The names a derivative dataset's own files are made of: the patterns of
its ``.bidsignore`` and the places its README names (roadmap 2.4).

Both are asked of the layout that writes them, kind by kind, with wildcards
for the values of a name, so neither is typed by hand and both follow the
layout and the registry: a kind added to the registry is in the
``.bidsignore`` of every layout that places it in a derivative dataset.
:mod:`meg_qc.derivative_description` writes the files. Qt-free; no I/O.
"""
from __future__ import annotations

import itertools
import posixpath
from typing import Dict, Iterator, List

from . import kinds as K
from .files import LAYOUTS
from .location import PROFILES_FOLDER
from .names import ENTITY_ORDER, SPLIT, Recording

#: The derivative dataset's own files, and the MEEGqc folder's.
OWN_FILES = ("description", "readme", "bidsignore")
MEEGQC_FOLDER_FILES = ("holder_description", "holder_readme", "holder_bidsignore")
#: Files of a folder around the analysis that no ``.bidsignore`` lists.
_AROUND = frozenset(MEEGQC_FOLDER_FILES + ("external_root_description",))

_WILDCARD = "*"
#: Entities no output's name carries.
_NEVER_NAMED = ("desc", SPLIT)


def _relpaths(layout, k: K.Kind, wildcard: str, recordings) -> Iterator[str]:
    """Every relpath ``layout`` names ``k`` with, each value of its name the
    ``wildcard``, empty, or a modality; a name the layout refuses is left out."""
    choices = [K.MODALITIES + ("",) if p == "modality" else (wildcard, "") for p in k.params]
    for recording in (recordings if k.level in ("recording", "temporary") else (None,)):
        for combo in itertools.product(*choices):
            try:
                yield layout.relpath(k, recording, dict(zip(k.params, combo)))
            except (K.NotInLayout, KeyError, ValueError):
                continue


def _wild_recordings(subject: str):
    return [Recording((("sub", subject),), modality) for modality in K.MODALITIES]


def _kinds_of_a_run():
    return [k for k in K.KINDS if k.until is None and k.level != "temporary" and k.name not in _AROUND]


def _rule_lines(layout, home: str) -> List[str]:
    """The ``.bidsignore`` lines of the files a BIDS rule defines
    (``layout.BIDS_DEFINED``): such a file is outside its rule when its name
    carries an entity the rule does not allow (a recording keeps every
    entity of its raw name). An entity no rule allows gives one name
    pattern, ``*_<key>-*``; one another rule allows (``proc`` is a MEG
    recording's channels' and physio's, not an EEG recording's, nor any
    events' or motion file's) a pattern for each folder and suffix whose rule
    lacks it, ``**/<folder>/*_<key>-*_<suffix>.*`` (the data file and its
    sidecar), so that no file its rule defines is hidden. ``split`` and
    ``desc`` are in no recording's name."""
    defined = layout.BIDS_DEFINED
    allowed_somewhere = {key for by_modality in defined.values() for allowed in by_modality.values()
                         for key in allowed}
    keys = [key for key in ENTITY_ORDER if key not in _NEVER_NAMED]
    lines = [f"{_WILDCARD}_{key}-{_WILDCARD}" for key in keys if key not in allowed_somewhere]
    for name, by_modality in defined.items():
        for modality, allowed in by_modality.items():
            recording = Recording((("sub", _WILDCARD), ("task", _WILDCARD)), modality)
            for rel in _relpaths(layout, K.kind(name), _WILDCARD, [recording]):
                if not rel.startswith(home + "/"):
                    continue
                folder = posixpath.basename(posixpath.dirname(rel))
                suffix = posixpath.basename(rel).rpartition("_")[2].split(".", 1)[0]
                for key in keys:
                    line = f"**/{folder}/{_WILDCARD}_{key}-{_WILDCARD}_{suffix}.{_WILDCARD}"
                    if key in allowed_somewhere and key not in allowed and line not in lines:
                        lines.append(line)
    return lines


def bidsignore_lines(layout_name: str, kind: str = "bidsignore") -> List[str]:
    """The lines of the ``.bidsignore`` ``kind`` of layout ``layout_name``.

    ``bidsignore``, the derivative dataset's: a name pattern (``*`` for any
    value, matched at any depth) for every file of a kind the layout puts in
    the dataset's folder or below, except the dataset's own description,
    README and ``.bidsignore`` and the files a BIDS rule defines
    (``BIDS_DEFINED``): every MEEGqc table, JSON file and recording
    information, and the column descriptions; then the patterns of the files
    a BIDS rule defines whose names put them outside their rule
    (:func:`_rule_lines`). ``holder_bidsignore``, the MEEGqc folder's: the
    profiles' folder, every folder and file an analysis puts at its top
    (without profiles the MEEGqc folder is the analysis folder) and the
    folder a layout conversion keeps earlier versions' files in, so that a
    BIDS validator reads the MEEGqc folder as the derivative dataset its
    description says it is and each analysis's derivative dataset on its
    own. Hidden names are left out: BIDS validators skip them."""
    layout = LAYOUTS[layout_name]
    lines: List[str] = []
    if kind == "bidsignore":
        home = posixpath.dirname(layout.relpath("bidsignore"))
        for k in _kinds_of_a_run():
            if k.name in OWN_FILES or k.name in layout.BIDS_DEFINED:
                continue
            for rel in _relpaths(layout, k, _WILDCARD, _wild_recordings(_WILDCARD)):
                if posixpath.dirname(rel) == home or rel.startswith(home + "/"):
                    pattern = posixpath.basename(rel)
                    if pattern not in lines:
                        lines.append(pattern)
        return lines + [line for line in _rule_lines(layout, home) if line not in lines]
    if kind != "holder_bidsignore":
        raise ValueError(f"{kind} is not a .bidsignore")
    lines.append(PROFILES_FOLDER + "/")
    for k in _kinds_of_a_run():
        for rel in _relpaths(layout, k, _WILDCARD, _wild_recordings(_WILDCARD)):
            top, sep, _rest = rel.partition("/")
            entry = top + sep
            if not top.startswith(".") and entry not in lines:
                lines.append(entry)
    # Where a layout conversion keeps the files earlier versions wrote.
    return lines + [K.RETIRED + "/"]


def places(layout_name: str) -> Dict[str, str]:
    """The places a README of layout ``layout_name`` names, each relative to
    the folder of the README that names it (``<label>`` for a label):

    * ``recording``, ``motion``: a recording's results folder and its head
      motion's (``sub-<label>/ses-<label>/meg/``), from the derivative
      dataset's README; ``channels``, ``events``, ``physio``,
      ``motion_file``: example names of the files a BIDS rule defines there
      (``physio`` of the plugin ``<plugin>``; empty in a layout that writes
      none);
    * ``dataset_summaries``, ``column_descriptions``: example names of the
      dataset's summaries and of a column description there;
    * ``results``, ``report_folder``, ``subject_report_folder``,
      ``multi_report_folder``, ``gqi``, ``settings``, ``logs``, ``profiles``:
      the folders an analysis has, from the MEEGqc folder's README (the
      analysis's results, its reports, a subject's and those across
      datasets, the Global Quality Index, the settings snapshots, the logs,
      and the profiles' folder)."""
    layout = LAYOUTS[layout_name]
    home = posixpath.dirname(layout.relpath("readme"))
    recording = Recording((("sub", "<label>"), ("ses", "<label>")), "meg")

    def folder(kind, rec=None, base=home, **values):
        rel = layout.relpath(kind, rec, values)
        return posixpath.relpath(posixpath.dirname(rel), base or ".") + "/"

    def name(kind, base=home, **values):
        return posixpath.relpath(layout.relpath(kind, None, values), base or ".")

    named = Recording((("sub", "<label>"), ("task", "<label>")), "meg")

    def file(kind, **values):
        try:
            return posixpath.basename(layout.relpath(kind, named, values))
        except K.NotInLayout:
            return ""

    out = {
        "recording": folder("std_per_channel", recording),
        "motion": (folder("bids_motion", Recording(recording.entities + (("task", "<label>"),), "meg"))
                   if "bids_motion" in layout.BIDS_DEFINED else ""),
        "channels": file("bids_channels"),
        "events": file("bids_events"),
        "physio": file("bids_physio", source="<plugin>"),
        "motion_file": file("bids_motion"),
        "dataset_summaries": name("dataset_recordings", modality="meg"),
        "column_descriptions": name("column_descriptions", table="<table>", modality="meg"),
    }
    top = {"results": folder("readme", base=""), "report_folder": folder("dataset_qa_report", base="", modality="meg"),
           "subject_report_folder": folder("subject_report", base="", subject="<label>", modality="meg"),
           "multi_report_folder": folder("multi_qa_report", base="", stamp="x", modality="meg"),
           "gqi": layout.relpath("gqi_settings", None, {"attempt": "1"}).split("/")[0] + "/",
           "settings": layout.relpath("used_settings", None, {"stamp": "x"}).split("/")[0] + "/",
           "logs": layout.relpath("run_log", None, {"started": "x", "run": "x"}).split("/")[0] + "/",
           "profiles": PROFILES_FOLDER + "/<id>/"}
    out.update(top)
    return out
