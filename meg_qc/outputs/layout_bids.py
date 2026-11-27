"""The BIDS layout: every kind at the place MEEGQC_NEXT_ROUND_PLAN decided
(sections 14, 14b, 14c and the 2.4 decisions of 14d).

The same two functions and four names as :mod:`meg_qc.outputs.layout_meegqc`.
``calculation/`` is the analysis's BIDS derivative dataset (a profile's, or
the MEEGqc folder's without profiles):

* a recording's results and their summaries:
  ``calculation/sub-X/[ses-Y/]<mod>/<stem>_desc-<desc>_<mod><ext>``, today's
  names and contents, where the MEEGqc layout puts them;
* its head motion in the motion datatype:
  ``calculation/sub-X/[ses-Y/]motion/<stem with tracksys-chpi>_motion.tsv``
  (entities in BIDS order; a recording's ``proc`` or ``recording``, which
  the motion rule lacks, are kept, since they mark other data, and such a
  file is listed in ``.bidsignore``). Roadmap 2.4a writes the MEEGqc table
  there as it is; 2.4b gives it the motion datatype's form (no header row,
  its ``_motion.json`` and ``_channels.tsv``);
* the dataset's summaries at its top, as in the MEEGqc layout;
* one column description per kind of table at its top,
  ``desc-<the table's desc>_<mod>.json`` as in the MEEGqc layout (the head
  motion table's ``tracksys-chpi_motion.json``), which BIDS applies to every
  table of that name below;
* its ``dataset_description.json``, ``README`` and ``.bidsignore``.

Beside it the profile hierarchy is the MEEGqc layout's, the reports in
subject-first order as there:
``reports/sub-X/<mod>/sub-X_desc-subjectQaReport_<mod>.html``, the metric
logs beside it with the modality's suffix (the MEEGqc layout's are always
``_meg``), and the dataset reports at the top of ``reports/``
(``desc-datasetQaReport_<mod>.html``,
``desc-datasetQcReport[Attempt<N>]_<mod>.html``; the MEEGqc layout keeps
them in ``reports/<mod>/``). The MEEGqc folder (above a profile, or the
analysis folder itself without profiles) holds MEEGqc's own description, a
README and a ``.bidsignore``. An external output folder gets no description
(decision D5).
"""
from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Tuple

from . import kinds as K
from . import layout_meegqc
from .kinds import NotInLayout, compiled, fill, kind_for_desc, table_for_desc, values_of
from .names import Matched, Recording, UnknownEntity, ordered, parse_name

LAYOUT = "bids"
#: Its only form: not released.
VARIANT = "unreleased"
#: The folder every recording's results are in (the profile's derivative
#: dataset, section 14).
RESULTS_FOLDER = K.CALCULATION

#: The BIDS datatype of the head motion, and its tracking system: MEG's
#: continuous head position indicator coils.
MOTION = "motion"
TRACKSYS = "chpi"

#: The entities a name of the motion datatype may carry (BIDS 1.11.1, the
#: motion rule of ``rules.files.raw``).
MOTION_ENTITIES = ("sub", "ses", "task", "tracksys", "acq", "run")

#: Kinds whose names follow a rule of BIDS, which a validator checks, each
#: with the entities that rule allows: a file whose name carries no other is
#: never listed in ``.bidsignore``; one that carries another (a recording's
#: ``proc`` or ``recording`` in a motion file's name) always is.
BIDS_DEFINED: Mapping[str, Tuple[str, ...]] = {"head_motion": MOTION_ENTITIES}


class NotDecided(NotInLayout):
    """The BIDS layout does not define this kind (none is left: every kind
    of today's has a place, every retired one is refused as retired)."""


#: Kinds placed exactly where the MEEGqc layout places them: the GQI, the
#: settings snapshots, the logs, the run's records, the reports across
#: datasets and the temporary files (outside the derivative dataset, 14d),
#: and the dataset's summaries at the top of ``calculation/`` (section 13).
SAME_AS_MEEGQC = frozenset({
    "gqi_recording", "gqi_table", "gqi_settings", "used_settings", "used_settings_recordings",
    "run_log", "recording_log", "timings", "progress", "profile_manifest", "excluded_subjects",
    "subject_errors", "multi_qa_report", "multi_qc_report",
    "temp_recording", "temp_plugin_recording", "temp_plugin_cache",
}) | frozenset(K.DATASET_SUMMARIES)

#: Kinds this layout does not write.
NOT_WRITTEN = {
    "external_root_description": "the BIDS layout writes no description into an external output folder "
                                 "(decision D5: it existed so that ancpbids could load that folder)",
}


def _join(*parts: str) -> str:
    return "/".join(parts)


_SUBJECT = _join(K.REPORTS, "sub-{subject}", "{modality}", "sub-{subject}_desc-{DESC}_{modality}")

#: Today's name of every kind this layout places itself, outside a
#: recording's folder, relative to the folder it lives in (the analysis
#: folder; the MEEGqc folder for its own three files, see
#: meg_qc.outputs.files.path_for). ``{DESC}`` is the kind's desc.
PATHS: Dict[str, str] = {
    "description": _join(K.CALCULATION, K.DESCRIPTION_FILE),
    "readme": _join(K.CALCULATION, K.README_FILE),
    "bidsignore": _join(K.CALCULATION, K.BIDSIGNORE_FILE),
    "column_descriptions": _join(K.CALCULATION, "desc-{table}_{modality}.json"),
    "holder_description": K.DESCRIPTION_FILE,
    "holder_readme": K.README_FILE,
    "holder_bidsignore": K.BIDSIGNORE_FILE,
    # A subject's report without a modality keeps the MEEGqc layout's name.
    "subject_report": _SUBJECT + ".html",
    "metric_log": _SUBJECT + ".json",
    "metric_log_text": _SUBJECT + ".txt",
    "dataset_qa_report": _join(K.REPORTS, "desc-{DESC}_{modality}.html"),
    "dataset_qc_report": _join(K.REPORTS, "desc-{DESC}_{modality}.html"),
}
#: The kinds of a subject's report folder.
_SUBJECT_KINDS = frozenset({"subject_report", "metric_log", "metric_log_text"})
#: The column description of the head motion table (its desc).
_MOTION_TABLE = K.kind("head_motion").desc


def refusal(kind_name: str) -> str:
    """Why the BIDS layout writes no ``kind_name``."""
    return NOT_WRITTEN.get(kind_name) or f"the BIDS layout does not define {kind_name}"


def _need_recording(recording: Optional[Recording], kind: K.Kind) -> Recording:
    if recording is None:
        raise ValueError(f"{kind.name} is named after a recording: give recording=")
    return recording


def _subject_folders(recording: Recording) -> List[str]:
    folder = [K.CALCULATION, f"sub-{recording.subject}"]
    if recording.session:
        folder.append(f"ses-{recording.session}")
    return folder


def _motion_name(recording: Recording) -> str:
    """The motion datatype's name of a recording's head motion: its entities
    with ``tracksys-chpi`` in BIDS order (``sub-X_task-Z_tracksys-chpi_run-1``)."""
    if recording.modality != "meg" or recording.entity("tracksys") is not None:
        raise ValueError(f"head motion is a MEG recording's (cHPI), not {recording.stem}_{recording.modality}'s")
    named = ordered(recording.entities + (("tracksys", TRACKSYS),), recording.modality)
    return f"{named.stem}_{MOTION}.tsv"


def relpath(kind, recording: Optional[Recording] = None, params: Optional[Mapping] = None) -> str:
    """Where ``kind`` goes, POSIX, relative to the folder it lives in."""
    k = K.kind(kind)
    values = {key: value for key, value in dict(params or {}).items() if value is not None}
    if k.until is not None:
        raise NotInLayout(f"{k.name} is not written since MEEGqc {k.until}")
    if k.name in NOT_WRITTEN:
        raise NotInLayout(NOT_WRITTEN[k.name])
    if k.name == "head_motion":
        rec = _need_recording(recording, k)
        return _join(*_subject_folders(rec), MOTION, _motion_name(rec))
    if k.name in K.IN_RECORDING_FOLDER:
        rec = _need_recording(recording, k)
        name = f"{rec.stem}_desc-{fill(k.desc, values)}_{rec.modality}{k.extension}"
        return _join(*_subject_folders(rec), rec.modality, name)
    if k.name == "column_descriptions" and values.get("table") == _MOTION_TABLE:
        return _join(K.CALCULATION, f"tracksys-{TRACKSYS}_{MOTION}.json")
    if k.name in _SUBJECT_KINDS and not values.get("modality"):
        return layout_meegqc.relpath(k, recording, values)
    if k.name in PATHS:
        return fill(PATHS[k.name].replace("{DESC}", k.desc or ""), values)
    if k.name in SAME_AS_MEEGQC:
        return layout_meegqc.relpath(k, recording, values)
    raise NotDecided(refusal(k.name))


# --------------------------------------------------------------------------- #
# Reading names back
# --------------------------------------------------------------------------- #
def _rules() -> List[Tuple[object, K.Kind]]:
    """The templates of :data:`PATHS` outside ``calculation/``, compiled."""
    rules = []
    for name, path in PATHS.items():
        if path.startswith(K.CALCULATION + "/"):
            continue
        k = K.kind(name)
        rules.append((compiled(path.replace("{DESC}", k.desc or "")), k))
    return rules


_RULES = _rules()


def _matched(k: K.Kind, rec: Optional[Recording], values: Mapping[str, str]) -> Matched:
    return Matched(k.name, rec, tuple((p, values.get(p, "")) for p in k.params), LAYOUT, VARIANT)


def _round_trip(k: K.Kind, rec: Optional[Recording], values: Mapping[str, str], rel: str) -> Optional[Matched]:
    """The match when this layout names ``k`` exactly ``rel``; else None (a
    name that is not this layout's, however close)."""
    try:
        if relpath(k, rec, values) != rel:
            return None
    except (NotInLayout, KeyError, ValueError):
        return None
    return _matched(k, rec, values)


def _match_top(rel: str, name: str) -> Optional[Matched]:
    """A file at the top of ``calculation/``: its description, README,
    ``.bidsignore`` and the column descriptions (the dataset's summaries are
    the MEEGqc layout's to read)."""
    for kind_name in ("description", "readme", "bidsignore"):
        if rel == PATHS[kind_name]:
            return _matched(K.kind(kind_name), None, {})
    k = K.kind("column_descriptions")
    if rel == relpath(k, None, {"table": _MOTION_TABLE, "modality": "meg"}):
        return _matched(k, None, {"table": _MOTION_TABLE, "modality": "meg"})
    found = parse_name(name)
    if (found is None or found.entities or found.desc is None or found.suffix not in K.MODALITIES
            or found.extension != k.extension or table_for_desc(found.desc) is None):
        return None
    return _round_trip(k, None, {"table": found.desc, "modality": found.suffix}, rel)


def _match_motion(rel: str, name: str) -> Optional[Matched]:
    found = parse_name(name)
    if found is None or found.desc is not None or found.suffix != MOTION or found.extension != ".tsv":
        return None
    entities = [pair for pair in found.entities if pair != ("tracksys", TRACKSYS)]
    if len(entities) != len(found.entities) - 1:
        return None
    try:
        rec = ordered(entities, "meg")
    except UnknownEntity:
        return None
    return _round_trip(K.kind("head_motion"), rec, {}, rel)


def _match_recording(rel: str, parts: List[str]) -> Optional[Matched]:
    found = parse_name(parts[-1])
    if found is None or found.desc is None or found.suffix not in K.MODALITIES:
        return None
    current = kind_for_desc(found.desc)
    if current is None:
        return None
    k, values = current
    if found.extension != k.extension:
        return None
    try:
        rec = ordered(found.entities, found.suffix)
    except UnknownEntity:
        return None
    if list(rec.entities) != list(found.entities):
        return None
    return _round_trip(k, rec, values, rel)


def match(relpath: str) -> Optional[Matched]:
    """Which kind ``relpath`` is in this layout (the parts it shares with the
    MEEGqc layout are read there first; files.LAYOUTS orders the layouts)."""
    parts = relpath.split("/")
    if parts[0] == K.CALCULATION:
        if len(parts) == 2:
            return _match_top(relpath, parts[1])
        if len(parts) >= 4 and parts[-2] == MOTION:
            return _match_motion(relpath, parts[-1])
        if len(parts) >= 4:
            return _match_recording(relpath, parts)
        return None
    for regex, k in _RULES:
        found = regex.fullmatch(relpath)
        if found:
            return _round_trip(k, None, values_of(found), relpath)
    return None
