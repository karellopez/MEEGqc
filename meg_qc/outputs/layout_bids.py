"""The BIDS layout: every kind at the place MEEGQC_NEXT_ROUND_PLAN decided
(sections 14, 14b, 14c and the 2.4 decisions of 14d).

The same two functions and four names as :mod:`meg_qc.outputs.layout_meegqc`.
``calculation/`` is the analysis's BIDS derivative dataset (a profile's, or
the MEEGqc folder's without profiles):

* a recording's results and their summaries:
  ``calculation/sub-X/[ses-Y/]<mod>/<stem>_desc-<desc>_<mod><ext>``, today's
  names and contents, where the MEEGqc layout puts them (the head motion
  table too);
* beside them, the files a BIDS rule defines (14b), written from those
  tables (:mod:`meg_qc.bids_files`) so that other tools read MEEGqc's
  results: ``<stem>_desc-meegqc_channels.tsv`` and ``_events.tsv``, a
  plugin's synthetic ECG and EOG ``<stem with recording-<plugin>>_physio.tsv.gz``
  (``desc`` is not allowed on physio, ``recording`` is), each with its JSON;
* the recording's coordinate system and a MEG recording's head shape, from its
  Digitization table: ``<stem>_desc-meegqc_coordsystem.json`` and
  ``_headshape.pos`` (step M3.4);
* a MEG recording's head motion in the motion datatype (14c):
  ``calculation/sub-X/[ses-Y/]motion/<stem with tracksys-chpi>_motion.tsv``
  (no header row), ``_motion.json``, ``_channels.tsv`` and ``_channels.json``,
  entities in BIDS order;
* a recording's entities that a file's BIDS rule lacks (a recording's
  ``proc`` or ``recording`` kept in its motion file's name, since they mark
  other data, 14e) put that file outside the rule: ``.bidsignore`` lists it;
* the dataset's summaries at its top, as in the MEEGqc layout;
* one column description per kind of table at its top,
  ``desc-<the table's desc>_<mod>.json`` as in the MEEGqc layout, which BIDS
  applies to every table of that name below;
* its ``dataset_description.json``, ``README`` and ``.bidsignore``.

Beside it the profile hierarchy is the MEEGqc layout's, the reports where
it puts them: ``reports/sub-X/<mod>/sub-X_desc-subjectQaReport_<mod>.html``
with the metric logs beside it with the modality's suffix (the MEEGqc
layout's are always ``_meg``), the dataset's reports at the top of
``reports/`` (``desc-datasetQaReport_<mod>.html``,
``desc-datasetQcReport[Attempt<N>]_<mod>.html``) and those across datasets
in ``reports/multi-dataset/``. The MEEGqc folder (above a profile, or the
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
from .formats import single_form, split_match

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

#: The entities each BIDS-defined file's rule allows (BIDS 1.11.1,
#: ``rules.files``: ``raw.motion.motion`` and ``raw.channels.channels__motion``,
#: the derivative rules ``channels_channels__meg_common``,
#: ``channels_channels_common`` and ``events_common`` (which allow ``desc``),
#: and ``raw.task.timeseries__meg`` and ``timeseries`` for physio, which
#: allow ``recording`` and no ``desc``).
MOTION_ENTITIES = ("sub", "ses", "task", "tracksys", "acq", "run")
_CHANNELS_MEG = ("sub", "ses", "task", "acq", "run", "proc", "desc")
_CHANNELS_EEG = ("sub", "ses", "task", "acq", "run", "desc")
_EVENTS = ("sub", "ses", "task", "acq", "run", "desc")
_PHYSIO_MEG = ("sub", "ses", "task", "acq", "run", "proc", "recording")
_PHYSIO_EEG = ("sub", "ses", "task", "acq", "run", "recording")
#: The derivative rules ``channels_coordsystem_common`` (MEG; EEG's
#: ``channels_coordsystem__eeg_common`` also allows ``space``) and
#: ``meg_headshape_common`` (no ``task``: a recording's head shape file is
#: outside it, and ``.bidsignore`` lists it).
_COORDSYSTEM_MEG = ("sub", "ses", "task", "acq", "desc")
_COORDSYSTEM_EEG = ("sub", "ses", "task", "acq", "space", "desc")
_HEADSHAPE = ("sub", "ses", "acq", "space", "desc")

#: Kinds whose names follow a rule of BIDS, which a validator checks: for
#: each modality whose recordings have them, the entities that rule allows.
#: A file whose name carries no other is never listed in ``.bidsignore``;
#: one that carries another (a recording's ``proc`` or ``recording`` in a
#: motion file's name) always is.
BIDS_DEFINED: Mapping[str, Mapping[str, Tuple[str, ...]]] = {
    "bids_channels": {"meg": _CHANNELS_MEG, "eeg": _CHANNELS_EEG},
    "bids_channels_sidecar": {"meg": _CHANNELS_MEG, "eeg": _CHANNELS_EEG},
    "bids_events": {"meg": _EVENTS, "eeg": _EVENTS},
    "bids_events_sidecar": {"meg": _EVENTS, "eeg": _EVENTS},
    "bids_physio": {"meg": _PHYSIO_MEG, "eeg": _PHYSIO_EEG},
    "bids_physio_sidecar": {"meg": _PHYSIO_MEG, "eeg": _PHYSIO_EEG},
    "bids_motion": {"meg": MOTION_ENTITIES},
    "bids_motion_sidecar": {"meg": MOTION_ENTITIES},
    "bids_motion_channels": {"meg": MOTION_ENTITIES},
    "bids_motion_channels_sidecar": {"meg": MOTION_ENTITIES},
    "bids_coordsystem": {"meg": _COORDSYSTEM_MEG, "eeg": _COORDSYSTEM_EEG},
    "bids_headshape": {"meg": _HEADSHAPE},
}

#: The suffix of each BIDS-defined file; those of :data:`_IN_MOTION` are in
#: the motion folder, the others in the recording's own.
_SUFFIX = {"bids_channels": "channels", "bids_channels_sidecar": "channels", "bids_events": "events",
           "bids_events_sidecar": "events", "bids_physio": "physio", "bids_physio_sidecar": "physio",
           "bids_motion": MOTION, "bids_motion_sidecar": MOTION, "bids_motion_channels": "channels",
           "bids_motion_channels_sidecar": "channels", "bids_coordsystem": "coordsystem",
           "bids_headshape": "headshape"}
_IN_MOTION = frozenset({"bids_motion", "bids_motion_sidecar", "bids_motion_channels",
                        "bids_motion_channels_sidecar"})
#: The BIDS-defined kinds by (folder, suffix, extension), the folder "" for
#: the recording's own: what a name is read back as.
_BY_SUFFIX = {(MOTION if name in _IN_MOTION else "", suffix, K.kind(name).extension): name
              for name, suffix in _SUFFIX.items()}
#: The entity a physio file carries its plugin's name in.
_PHYSIO_ENTITY = "recording"


class NotDecided(NotInLayout):
    """The BIDS layout does not define this kind (none is left: every kind
    of today's has a place, every retired one is refused as retired)."""


#: Kinds placed exactly where the MEEGqc layout places them: the GQI, the
#: settings snapshots, the logs and timings, the run's records, a dataset's
#: reports and those across datasets, and the temporary files (outside the
#: derivative dataset, 14d, 14g), and the dataset's summaries at the top of
#: ``calculation/`` (section 13).
SAME_AS_MEEGQC = frozenset({
    "gqi_recording", "gqi_table", "gqi_settings", "gqi2_recording", "gqi2_table", "used_settings",
    "used_settings_recordings",
    "run_log", "recording_log", "timings", "stage_timings", "progress", "profile_manifest",
    "excluded_subjects", "subject_errors", "dataset_qa_report", "dataset_qc_report", "multi_qa_report",
    "multi_qc_report", "temp_recording", "temp_plugin_recording", "temp_plugin_cache",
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
}
#: The kinds of a subject's report folder.
_SUBJECT_KINDS = frozenset({"subject_report", "metric_log", "metric_log_text"})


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


def _motion_stem(recording: Recording) -> str:
    """The motion datatype's entities of a recording's head motion: its own
    with ``tracksys-chpi``, in BIDS order (``sub-X_task-Z_tracksys-chpi_run-1``)."""
    if recording.modality != "meg" or recording.entity("tracksys") is not None:
        raise ValueError(f"head motion is a MEG recording's (cHPI), not {recording.stem}_{recording.modality}'s")
    return ordered(recording.entities + (("tracksys", TRACKSYS),), recording.modality).stem


def _physio_stem(recording: Recording, source: str) -> str:
    """A plugin's physio file's entities: the recording's with
    ``recording-<plugin>`` (BIDS allows no ``desc`` on physio)."""
    if not source:
        raise KeyError("a physio file is named after its plugin: give source=")
    if recording.entity(_PHYSIO_ENTITY) is not None:
        raise ValueError(f"{recording.stem} has a recording entity already, so a plugin's physio file has no "
                         "name of its own (BIDS allows one recording entity)")
    return ordered(recording.entities + ((_PHYSIO_ENTITY, source),), recording.modality).stem


def _bids_file(k: K.Kind, recording: Recording, values: Mapping[str, str]) -> str:
    """Where a BIDS-defined file of ``recording`` goes. Every one of their
    rules requires ``task`` (a MEG or EEG recording in BIDS always has one),
    so a recording without it has none (a ``ValueError``)."""
    if recording.entity("task") is None:
        raise ValueError(f"{recording.stem} has no task, which every rule of BIDS for {k.name} requires")
    if k.name not in _IN_MOTION and recording.modality not in BIDS_DEFINED[k.name]:
        raise ValueError(f"BIDS defines no {k.name} for a {recording.modality} recording")
    suffix = _SUFFIX[k.name]
    if k.name in _IN_MOTION:
        return _join(*_subject_folders(recording), MOTION, f"{_motion_stem(recording)}_{suffix}{k.extension}")
    if k.name.startswith("bids_physio"):
        stem = _physio_stem(recording, values.get("source", ""))
    else:
        stem = f"{recording.stem}_desc-{k.desc}"
    return _join(*_subject_folders(recording), recording.modality, f"{stem}_{suffix}{k.extension}")


def relpath(kind, recording: Optional[Recording] = None, params: Optional[Mapping] = None) -> str:
    """Where ``kind`` goes, POSIX, relative to the folder it lives in."""
    k = K.kind(kind)
    values = {key: value for key, value in dict(params or {}).items() if value is not None}
    if k.until is not None:
        raise NotInLayout(f"{k.name} is not written since MEEGqc {k.until}")
    if k.name in NOT_WRITTEN:
        raise NotInLayout(NOT_WRITTEN[k.name])
    if k.name in BIDS_DEFINED:
        return _bids_file(k, _need_recording(recording, k), values)
    if k.name in K.IN_RECORDING_FOLDER:
        rec = _need_recording(recording, k)
        name = f"{rec.stem}_desc-{fill(k.desc, values)}_{rec.modality}{k.extension}"
        return _join(*_subject_folders(rec), rec.modality, name)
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
    found = parse_name(name)
    if (found is None or found.entities or found.desc is None or found.suffix not in K.MODALITIES
            or found.extension != k.extension or table_for_desc(found.desc) is None):
        return None
    return _round_trip(k, None, {"table": found.desc, "modality": found.suffix}, rel)


def _match_bids_file(rel: str, parts: List[str]) -> Optional[Matched]:
    """A BIDS-defined file: in the motion folder, or in a recording's own
    (its folder names the modality, its suffix says which file)."""
    found = parse_name(parts[-1])
    if found is None:
        return None
    folder = parts[-2]
    name = _BY_SUFFIX.get((MOTION if folder == MOTION else "", found.suffix, found.extension))
    if name is None or (folder != MOTION and folder not in K.MODALITIES):
        return None
    entities, values = list(found.entities), {}
    if name in _IN_MOTION:
        if ("tracksys", TRACKSYS) not in entities:
            return None
        entities.remove(("tracksys", TRACKSYS))
    elif name.startswith("bids_physio"):
        source = dict(entities).get(_PHYSIO_ENTITY)
        if source is None or not K.compiled("{source}").fullmatch(source):
            return None
        entities.remove((_PHYSIO_ENTITY, source))
        values["source"] = source
    try:
        rec = ordered(entities, "meg" if folder == MOTION else folder)
    except UnknownEntity:
        return None
    return _round_trip(K.kind(name), rec, values, rel)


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
    MEEGqc layout are read there first; files.LAYOUTS orders the layouts). A
    split report's ``index.html`` is its report (:mod:`meg_qc.outputs.split_reports`)."""
    if single_form(relpath) != relpath:
        return split_match(match(single_form(relpath)), VARIANT)
    parts = relpath.split("/")
    if parts[0] == K.CALCULATION:
        if len(parts) == 2:
            return _match_top(relpath, parts[1])
        if len(parts) >= 4:
            return _match_recording(relpath, parts) or _match_bids_file(relpath, parts)
        return None
    for regex, k in _RULES:
        found = regex.fullmatch(relpath)
        if found:
            return _round_trip(k, None, values_of(found), relpath)
    return None
