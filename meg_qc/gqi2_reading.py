"""GQI 2 as its reports read it (MEEGqc plan section 9, step M4b.0): ONE
reading that the subject report, the dataset report and the multi-dataset
report share, so that the three show the same values from the same files.

What is read, through :mod:`meg_qc.outputs` only:

* a recording's family measures, the calculation's (``desc-FamilyMeasures``):
  :func:`family_measures`; or, at the dataset levels, from the block a
  recording's Summary holds of them: :func:`measures_of_summary`. Both give a
  :class:`FamilyMeasures`.
* a recording's GQI 2 in a GQI attempt (``desc-GlobalQualityIndex2Attempt<N>``):
  its standard score and, when the attempt's settings made one, its custom
  score beside it, each with its range, its two groups and its families
  (status, score, measures, weight, anchors), the anchors' origin and the
  usable data: :func:`recording_gqi2`, a :class:`RecordingGqi2`.
* a dataset's GQI 2 table of an attempt, one per modality
  (``desc-GlobalQualityIndex2Attempt<N>_<modality>.tsv``), with the versions,
  the anchors' origin and the scoring settings the multi-dataset report
  compares: :func:`attempt_gqi2`, an :class:`AttemptGqi2`; and what a
  comparison of several datasets' attempts may compare: :func:`comparison`.
* which GQI an attempt shows as the GQI: ``[GlobalQualityIndex] version`` of
  the attempt's settings (``desc-GlobalQualityIndexAttempt<N>_settings.ini``),
  1 when they have none (every attempt of MEEGqc 1.2.0 and earlier):
  :func:`shown_gqi`.

An attempt's files are found where the reports find GQI 1's
(:func:`meg_qc.outputs.gqi_of`): one folder, so two folders' attempts are
never shown together.

Every absence is said, never invented: a result with nothing to show carries
an :class:`Absence` (released outputs and calculations made before GQI 2
have no family measures and attempts without GQI 2 files; the reports work
on them unchanged), and :func:`meg_qc.gqi2_words.absence_sentence` says it.
Nothing is computed here: scores are the attempt's as written (scoring is
:mod:`meg_qc.calculation.gqi2.scoring`'s).

Pure-data results (frozen dataclasses); nothing drawn; Qt-free. The words
GQI 2's reports show are in :mod:`meg_qc.gqi2_words`.
"""
from __future__ import annotations

import configparser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

from meg_qc.calculation.gqi2.definitions import EXTRA_COLUMNS, FAMILIES, GROUPS, MEASURES
from meg_qc.outputs import Analysis, Found, Inventory, Recording, gqi_of, read, select
from meg_qc.summaries import numbers
from meg_qc.summary_gqi2 import KEY as SUMMARY_KEY

# --------------------------------------------------------------------------- #
# Absences
# --------------------------------------------------------------------------- #
#: The recording has no family measures: computed before GQI 2.
NO_MEASURES = "no_family_measures"
#: A file is there but cannot be read (``detail``: why).
UNREADABLE = "unreadable"
#: The analysis holds no GQI attempt.
NO_ATTEMPT = "no_attempt"
#: The attempt asked for is not there (``attempts``: those that are).
ATTEMPT_NOT_FOUND = "attempt_not_found"
#: The attempt holds no GQI 2 file: made before GQI 2.
ATTEMPT_BEFORE_GQI2 = "attempt_before_gqi2"
#: The attempt has GQI 2 for other recordings, not this one: it had no
#: family measures when the attempt was made.
NOT_SCORED = "not_scored"
#: The attempt has no GQI 2 table of the modality: none of its recordings
#: had family measures when the attempt was made.
NO_TABLE = "no_table"
ABSENCES = (NO_MEASURES, UNREADABLE, NO_ATTEMPT, ATTEMPT_NOT_FOUND, ATTEMPT_BEFORE_GQI2, NOT_SCORED, NO_TABLE)


@dataclass(frozen=True)
class Absence:
    """Why there is nothing to show: one of :data:`ABSENCES`, with what it
    names (the attempt, an error) and, for an attempt not found, the
    attempts that are."""

    code: str
    detail: str = ""
    attempts: Tuple[int, ...] = ()


# --------------------------------------------------------------------------- #
# Family measures (the calculation's)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Family:
    """One family of a recording's measures: its status (measured, missing,
    not_applicable), its value in its unit, why it is missing, the measures
    its score reads, each channel type's own values, and every other value
    its record holds (``details``: the reference's source, the blink time,
    the lost segments, the intervals, the line frequency...)."""

    family: str
    status: str
    value: Optional[float]
    unit: str
    why: str = ""
    measures: Dict[str, Optional[float]] = field(default_factory=dict)
    types: Dict[str, dict] = field(default_factory=dict)
    details: Dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class Usable:
    """The usable data: percent of time and of channels free of every
    problem found that costs data (None: not known)."""

    percent_time: Optional[float] = None
    percent_channels: Optional[float] = None
    n_channels: Optional[int] = None
    duration_s: Optional[float] = None


@dataclass(frozen=True)
class FamilyMeasures:
    """A recording's family measures, or why it has none (``absence``)."""

    absence: Optional[Absence] = None
    modality: str = ""
    measures_version: Optional[int] = None
    meegqc_version: Optional[str] = None
    channel_types: Tuple[str, ...] = ()
    definition: Tuple[str, ...] = ()
    duration_s: Optional[float] = None
    families: Dict[str, Family] = field(default_factory=dict)
    usable: Usable = Usable()
    settings: Dict[str, object] = field(default_factory=dict)
    #: The error that left every family missing (the measures failed).
    error: str = ""
    #: The record's file name ("" when read from a Summary).
    file: str = ""


_FAMILY_KEYS = ("status", "value", "unit", "why", "measures", "types")


def _dict(value) -> dict:
    """A copy of ``value`` when it is a dictionary, else an empty one (a key a file lacks, or holds null)."""
    return dict(value) if isinstance(value, dict) else {}


def _tuple(value) -> tuple:
    """``value`` as a tuple when it is a list, else an empty one."""
    return tuple(value) if isinstance(value, (list, tuple)) else ()


def _family(name: str, record: dict) -> Family:
    return Family(name, record.get("status", ""), record.get("value"), record.get("unit", ""),
                  record.get("why") or "", _dict(record.get("measures")), _dict(record.get("types")),
                  {key: value for key, value in record.items() if key not in _FAMILY_KEYS})


def _usable(record: Optional[dict]) -> Usable:
    record = _dict(record)
    return Usable(record.get("percent_time"), record.get("percent_channels"), record.get("n_channels"),
                  record.get("duration_s"))


def _measures(record: dict, file: str = "") -> FamilyMeasures:
    """A :class:`FamilyMeasures` of a record (or a Summary's block of one)."""
    families = _dict(record.get("families"))
    return FamilyMeasures(
        None, record.get("modality", ""), record.get("measures_version"), record.get("meegqc_version"),
        _tuple(record.get("channel_types")), _tuple(record.get("definition")), record.get("duration_s"),
        {name: _family(name, families[name]) for name in FAMILIES if name in families},
        _usable(record.get("usable")), _dict(record.get("settings")), record.get("error") or "", file)


def _read_record(found: Found) -> Tuple[Optional[dict], Optional[Absence]]:
    """A JSON record of ``found``, or why it cannot be read."""
    try:
        record = read(found)
    except Exception as exc:  # a torn or foreign file: said, never shown as values
        return None, Absence(UNREADABLE, f"{found.path.name}: {type(exc).__name__}: {exc}")
    if not isinstance(record, dict):
        return None, Absence(UNREADABLE, f"{found.path.name}: a JSON {type(record).__name__}, not a record")
    return record, None


def family_measures(inventory: Inventory, recording: Recording) -> FamilyMeasures:
    """``recording``'s family measures (its ``desc-FamilyMeasures`` record,
    lists and all: the subject report draws them), or why it has none."""
    found = select(inventory, "family_measures", recording=recording)
    if not found:
        return FamilyMeasures(Absence(NO_MEASURES))
    record, absence = _read_record(found[0])
    return FamilyMeasures(absence) if absence else _measures(record, found[0].path.name)


def measures_of_summary(summary: dict) -> FamilyMeasures:
    """A recording's family measures as its Summary holds them (the
    ``gqi2_measures`` block: :mod:`meg_qc.summary_gqi2`, the record without
    its lists), or why it has none."""
    block = summary.get(SUMMARY_KEY)
    if not block:
        return FamilyMeasures(Absence(NO_MEASURES))
    if block.get("unreadable"):
        return FamilyMeasures(Absence(UNREADABLE, block["unreadable"]))
    return _measures(block)


# --------------------------------------------------------------------------- #
# Attempts: which GQI they show
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ShownGqi:
    """Which GQI an attempt shows as the GQI (1 or 2), and what its settings
    say: ``setting`` the version's text in the attempt's settings (None when
    they name none, or there are no settings), ``known`` False when the text
    names a version MEEGqc does not know (GQI 1 is shown then)."""

    attempt: int
    version: int = 1
    setting: Optional[str] = None
    settings_file: str = ""
    known: bool = True


#: The versions an attempt's settings may name (``[GlobalQualityIndex] version``).
_VERSIONS = {"1": 1, "2": 2}


def _attempt_of(found: Found) -> Optional[int]:
    try:
        return int(found.param("attempt") or "")
    except ValueError:
        return None


def _in_folder(found: Found, folder: Path) -> bool:
    """True when ``found`` is a file of ``folder`` (the GQI folder the reports read)."""
    return found.path == Path(folder).joinpath(*found.relpath.split("/"))


def _attempt_files(analysis: Analysis, inventory: Inventory, kind: str) -> Dict[int, List[Found]]:
    """The files of ``kind`` of each attempt in the GQI folder the reports read."""
    folder = gqi_of(analysis, inventory)[0]
    out: Dict[int, List[Found]] = {}
    for found in select(inventory, kind):
        number = _attempt_of(found)
        if number is not None and _in_folder(found, folder):
            out.setdefault(number, []).append(found)
    return out


def attempts(analysis: Analysis, inventory: Inventory) -> Tuple[int, ...]:
    """The GQI attempts the reports read, oldest first: those with GQI 1's
    or GQI 2's files or their settings."""
    numbers = set()
    for kind in ("gqi_table", "gqi_settings", "gqi_recording", "gqi2_table", "gqi2_recording"):
        numbers |= set(_attempt_files(analysis, inventory, kind))
    return tuple(sorted(numbers))


def shown_gqi(analysis: Analysis, inventory: Inventory, attempt: int) -> ShownGqi:
    """Which GQI attempt ``attempt`` shows as the GQI: ``[GlobalQualityIndex]
    version`` of its settings; 1 when it has no settings or they name no
    version (MEEGqc 1.2.0 and earlier), or name one MEEGqc does not know
    (``known`` False)."""
    found = _attempt_files(analysis, inventory, "gqi_settings").get(attempt)
    if not found:
        return ShownGqi(attempt)
    parser = configparser.ConfigParser(interpolation=None, strict=False)
    try:
        parser.read_string(read(found[0]))
        text = parser.get("GlobalQualityIndex", "version", fallback="").strip()
    except (configparser.Error, OSError, UnicodeDecodeError):
        text = ""
    if not text:
        return ShownGqi(attempt, settings_file=found[0].path.name)
    version = _VERSIONS.get(text.split(".")[0] if text.replace(".", "", 1).isdigit() else text)
    return ShownGqi(attempt, version or 1, text, found[0].path.name, version is not None)


# --------------------------------------------------------------------------- #
# A recording's GQI 2 in an attempt
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Anchor:
    """A measure's two anchors in its unit (100 at ``good`` or better, 1 at
    ``bad`` or worse), what each means as the anchors file says, and the
    ends the attempt's settings set instead (a custom score's: ``good``,
    ``bad``)."""

    measure: str
    good: Optional[float]
    bad: Optional[float]
    good_from: str = ""
    bad_means: str = ""
    set_by_settings: Tuple[str, ...] = ()


@dataclass(frozen=True)
class FamilyScore:
    """One family's part of a GQI 2: its status as the score counts it
    (measured, missing, left_out, not_applicable), its score (None unless
    measured), its weight, the measures scored and their anchors."""

    family: str
    status: str
    score: Optional[float]
    weight: Optional[float]
    measures: Dict[str, Optional[float]]
    anchors: Dict[str, Anchor]


@dataclass(frozen=True)
class Group:
    """A group's score (Signal integrity, Physiological artifacts), its
    range and its missing families."""

    group: str
    score: Optional[float]
    low: Optional[float]
    high: Optional[float]
    missing: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Score:
    """One GQI 2 of a recording (the standard one, or a custom one): the
    whole score, its range (equal to it when no family is missing), the
    missing families, the groups, each family, and what made it custom."""

    gqi: Optional[float]
    low: Optional[float]
    high: Optional[float]
    missing: Tuple[str, ...]
    groups: Dict[str, Group]
    families: Dict[str, FamilyScore]
    standard: bool = True
    custom_because: Tuple[str, ...] = ()


@dataclass(frozen=True)
class AnchorsOrigin:
    """Where the anchors an attempt scored with came from (the anchors
    file's ``origin``): provisional or final, how they were calibrated, on
    which datasets and recordings, by which MEEGqc and when."""

    provisional: bool
    how: str = ""
    datasets: Tuple[str, ...] = ()
    recordings: Tuple[Tuple[str, int], ...] = ()
    meegqc_version: str = ""
    date: str = ""


@dataclass(frozen=True)
class RecordingGqi2:
    """A recording's GQI 2 in one attempt, or why it has none (``absence``)."""

    attempt: int
    absence: Optional[Absence] = None
    shown: Optional[ShownGqi] = None
    standard: Optional[Score] = None
    custom: Optional[Score] = None
    anchors: Optional[AnchorsOrigin] = None
    gqi_version: Optional[int] = None
    measures_version: Optional[int] = None
    measures_meegqc_version: Optional[str] = None
    measures_file: str = ""
    usable: Usable = Usable()


def _set_by(custom_because: Sequence[str], measure: str) -> Tuple[str, ...]:
    return tuple(end for end in ("good", "bad") if f"{end}_{measure}" in custom_because)


def _family_score(name: str, record: dict, custom_because: Sequence[str]) -> FamilyScore:
    anchors = {m: Anchor(m, a.get("good"), a.get("bad"), a.get("good_from", ""), a.get("bad_means", ""),
                         _set_by(custom_because, m))
               for m, a in _dict(record.get("anchors")).items()}
    return FamilyScore(name, record.get("status", ""), record.get("score"), record.get("weight"),
                       _dict(record.get("measures")), anchors)


def _group(name: str, record: dict) -> Group:
    return Group(name, record.get("score"), record.get("low"), record.get("high"), _tuple(record.get("missing")))


def _score(record: Optional[dict]) -> Optional[Score]:
    if not record:
        return None
    because = _tuple(record.get("custom_because"))
    low, high = (_tuple(record.get("range")) + (None, None))[:2]
    families, groups = _dict(record.get("families")), _dict(record.get("groups"))
    return Score(record.get("GQI"), low, high, _tuple(record.get("missing")),
                 {g: _group(g, groups[g]) for g in GROUPS if g in groups},
                 {f: _family_score(f, families[f], because) for f in FAMILIES if f in families},
                 bool(record.get("standard", True)), because)


def anchors_origin(record: Optional[dict]) -> Optional[AnchorsOrigin]:
    """The anchors' origin a GQI 2 file holds (``anchors``: provisional and
    origin); None without it."""
    if not record:
        return None
    origin = _dict(record.get("origin"))
    return AnchorsOrigin(bool(record.get("provisional")), origin.get("how", ""), _tuple(origin.get("datasets")),
                         tuple(sorted(_dict(origin.get("recordings")).items())), origin.get("meegqc_version", ""),
                         origin.get("date", ""))


def _no_gqi2(analysis: Analysis, inventory: Inventory, attempt: int) -> Absence:
    """Why a recording has no GQI 2 file in ``attempt``."""
    numbers = attempts(analysis, inventory)
    if not numbers:
        return Absence(NO_ATTEMPT)
    if attempt not in numbers:
        return Absence(ATTEMPT_NOT_FOUND, str(attempt), numbers)
    if _attempt_files(analysis, inventory, "gqi2_recording").get(attempt):
        return Absence(NOT_SCORED, str(attempt))
    return Absence(ATTEMPT_BEFORE_GQI2, str(attempt))


def recording_gqi2(analysis: Analysis, inventory: Inventory, recording: Recording, attempt: int) -> RecordingGqi2:
    """``recording``'s GQI 2 in GQI attempt ``attempt`` (as written by the
    attempt), with which GQI the attempt shows; or why it has none."""
    shown = shown_gqi(analysis, inventory, attempt)
    found = [f for f in _attempt_files(analysis, inventory, "gqi2_recording").get(attempt, [])
             if f.recording == recording]
    if not found:
        return RecordingGqi2(attempt, _no_gqi2(analysis, inventory, attempt), shown)
    record, absence = _read_record(found[0])
    if absence:
        return RecordingGqi2(attempt, absence, shown)
    return RecordingGqi2(attempt, None, shown, _score(record.get("standard")), _score(record.get("custom")),
                         anchors_origin(record.get("anchors")), record.get("gqi_version"),
                         record.get("measures_version"), record.get("measures_meegqc_version"),
                         record.get("measures_file", ""), _usable(record.get("usable")))


# --------------------------------------------------------------------------- #
# A dataset's GQI 2 in an attempt, and comparing datasets
# --------------------------------------------------------------------------- #
#: The text columns of a GQI 2 table (every other one holds a number, or is
#: ``anchors_provisional``).
TABLE_TEXTS: Tuple[str, ...] = (("task", "run", "session", "subject", "modality", "missing_families", "custom_because")
                                + tuple(f"{family}_status" for family in FAMILIES)
                                + tuple(c for _f, _k, c in EXTRA_COLUMNS if c.endswith("_source")))
#: The scoring settings of ``[GlobalQualityIndex]`` that make a custom GQI 2,
#: compared between datasets.
SCORING_KEYS: Tuple[str, ...] = (("missing", "exclude_synthetic_references")
                                 + tuple(f"weight_{family}" for family in FAMILIES)
                                 + tuple(f"{end}_{measure}" for measure in MEASURES for end in ("good", "bad")))


@dataclass(frozen=True)
class AttemptGqi2:
    """A dataset's GQI 2 in one attempt for one modality, or why it has
    none (``absence``): its table (one row per recording, numbers exactly as
    written, the recordings' labels as written), which GQI the attempt shows,
    the anchors' origin, the GQI and measures versions of its recordings,
    and its scoring settings (``[GlobalQualityIndex]``'s keys that make a
    custom GQI 2, as written) with what made its custom score custom."""

    attempt: int
    modality: str
    absence: Optional[Absence] = None
    shown: Optional[ShownGqi] = None
    table: Optional[pd.DataFrame] = field(default=None, compare=False)
    file: str = ""
    anchors: Optional[AnchorsOrigin] = None
    gqi_versions: Tuple[int, ...] = ()
    measures_versions: Tuple[int, ...] = ()
    scoring_settings: Tuple[Tuple[str, str], ...] = ()
    custom_because: Tuple[str, ...] = ()

    @property
    def custom(self) -> bool:
        """True when the attempt's settings made a custom GQI 2 beside the standard one."""
        return bool(self.custom_because)


def _table(found: Found) -> pd.DataFrame:
    """A GQI 2 table: texts as written, numbers exactly as written
    (:func:`meg_qc.summaries.numbers`), ``anchors_provisional`` as a bool."""
    table = read(found, verbatim=True)
    table = numbers(table, [c for c in table.columns if c not in TABLE_TEXTS + ("anchors_provisional",)])
    if "anchors_provisional" in table:
        table["anchors_provisional"] = table["anchors_provisional"].map({"True": True, "False": False})
    return table


def _scoring_settings(analysis: Analysis, inventory: Inventory, attempt: int) -> Tuple[Tuple[str, str], ...]:
    found = _attempt_files(analysis, inventory, "gqi_settings").get(attempt)
    if not found:
        return ()
    parser = configparser.ConfigParser(interpolation=None, strict=False)
    try:
        parser.read_string(read(found[0]))
        items = parser.items("GlobalQualityIndex") if parser.has_section("GlobalQualityIndex") else []
    except (configparser.Error, OSError, UnicodeDecodeError):
        return ()
    return tuple(sorted((key, value.strip()) for key, value in items if key in SCORING_KEYS))


def _first_recording(analysis: Analysis, inventory: Inventory, attempt: int, modality: str) -> dict:
    """The first GQI 2 file of a recording of ``modality`` in ``attempt`` ({} without one)."""
    for found in _attempt_files(analysis, inventory, "gqi2_recording").get(attempt, []):
        if found.recording is not None and found.recording.modality == modality:
            record, _absence = _read_record(found)
            if record:
                return record
    return {}


def _ints(values) -> Tuple[int, ...]:
    return tuple(sorted({int(v) for v in values if pd.notna(v)}))


def _custom_because(table: pd.DataFrame) -> Tuple[str, ...]:
    """What made the custom scores of a GQI 2 table custom (its ``custom_because`` cells, every reason once)."""
    cells = table["custom_because"] if "custom_because" in table else []
    return tuple(sorted({part for cell in cells for part in str(cell).split(",") if part not in ("", "n/a")}))


def attempt_gqi2(analysis: Analysis, inventory: Inventory, modality: str, attempt: int) -> AttemptGqi2:
    """The dataset's GQI 2 of ``modality`` in GQI attempt ``attempt``, or
    why it has none."""
    shown = shown_gqi(analysis, inventory, attempt)
    tables = [f for f in _attempt_files(analysis, inventory, "gqi2_table").get(attempt, [])
              if f.param("modality") == modality]
    if not tables:
        absence = _no_gqi2(analysis, inventory, attempt)
        return AttemptGqi2(attempt, modality, Absence(NO_TABLE, str(attempt)) if absence.code == NOT_SCORED
                           else absence, shown)
    try:
        table = _table(tables[0])
    except Exception as exc:  # a torn or foreign table: said, never shown as values
        return AttemptGqi2(attempt, modality, Absence(UNREADABLE, f"{tables[0].path.name}: {type(exc).__name__}: "
                                                                  f"{exc}"), shown)
    first = _first_recording(analysis, inventory, attempt, modality)
    return AttemptGqi2(attempt, modality, None, shown, table, tables[0].path.name,
                       anchors_origin(first.get("anchors")), _ints([first.get("gqi_version")]),
                       _ints(table["measures_version"] if "measures_version" in table else []),
                       _scoring_settings(analysis, inventory, attempt), _custom_because(table))


#: What a comparison of datasets' GQI 2 found different: the GQI version
#: (their scores are not comparable: refused), the measures' version, the
#: anchors' origin and, for custom scores, the scoring settings (warned of).
GQI_VERSION, MEASURES_VERSION, ANCHORS, CUSTOM_SETTINGS, WITHOUT_GQI2 = (
    "gqi_version", "measures_version", "anchors", "custom_settings", "without_gqi2")


@dataclass(frozen=True)
class Difference:
    """One thing that differs between the datasets compared: its code and
    the values found (or, for ``without_gqi2``, how many datasets)."""

    code: str
    values: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Comparison:
    """What a multi-dataset report may compare of several datasets' GQI 2:
    ``score`` "standard" (or "custom" when every dataset has a custom GQI 2
    made with the same scoring settings), ``comparable`` False when their
    GQI versions differ (their scores are of different definitions), and
    every difference found."""

    score: str
    comparable: bool
    differences: Tuple[Difference, ...] = ()


def _differ(code: str, values) -> Optional[Difference]:
    found = sorted({str(v) for v in values})
    return Difference(code, tuple(found)) if len(found) > 1 else None


def _origin_label(origin: Optional[AnchorsOrigin]) -> str:
    if origin is None:
        return "not recorded"
    state = "provisional" if origin.provisional else "final"
    return f"{state}, MEEGqc {origin.meegqc_version or 'unknown'}, {origin.date or 'undated'}"


def _differences(present: Sequence[AttemptGqi2]) -> List[Difference]:
    """The versions and the anchors' origins that differ between ``present``."""
    found = [_differ(GQI_VERSION, [v for a in present for v in a.gqi_versions]),
             _differ(MEASURES_VERSION, [v for a in present for v in a.measures_versions])]
    if len({a.anchors for a in present}) > 1:
        found.append(Difference(ANCHORS, tuple(sorted({_origin_label(a.anchors) for a in present}))))
    return [d for d in found if d is not None]


def _score_compared(present: Sequence[AttemptGqi2]) -> Tuple[str, Optional[Difference]]:
    """"custom" when every one of ``present`` has a custom GQI 2 made with
    the same scoring settings, else "standard"; with the difference when
    every one has a custom GQI 2 but made with other settings."""
    if not present or not all(a.custom for a in present):
        return "standard", None
    settings = {a.scoring_settings for a in present}
    if len(settings) == 1:
        return "custom", None
    return "standard", Difference(CUSTOM_SETTINGS, (str(len(settings)),))


def comparison(attempts_shown: Sequence[AttemptGqi2]) -> Comparison:
    """What the datasets' GQI 2 of ``attempts_shown`` (one attempt each, the
    one each dataset's report shows) may be compared by: the standard score,
    unless every one has a custom score made with the same scoring settings;
    refused when the GQI versions differ; warned of when the measures'
    versions, the anchors' origins or (custom) the scoring settings differ,
    and when some datasets have no GQI 2."""
    present = [a for a in attempts_shown if a.absence is None]
    score, apart = _score_compared(present)
    differences = _differences(present) + ([apart] if apart else [])
    without = len(attempts_shown) - len(present)
    if without:
        differences.append(Difference(WITHOUT_GQI2, (str(without),)))
    return Comparison(score, all(d.code != GQI_VERSION for d in differences), tuple(differences))
