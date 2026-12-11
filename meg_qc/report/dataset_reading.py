"""What the dataset report reads: a modality's recordings, from the calculation's outputs (M3.3).

The dataset report draws what the calculation's summaries hold
(:func:`meg_qc.summary_reading.read_dataset`: the DatasetRecordings table, each
recording's ChannelSummary, EpochSummary, PSDProfile and MuscleProfile, the
DatasetChannels means, the task matrices and the muscle profile per second),
each recording's drift (its SimpleMetrics DRIFT block and its Drift table: the summaries do not gather drift),
what each recording's SimpleMetrics file says the thresholds flag (read here
with the functions the Global Quality Index (GQI) reads them with, so a flag is
never taken from a GQI attempt), the GQI table and settings of every attempt
found (:func:`meg_qc.outputs.gqi_of`), and, for the maps, where one recording of
each task put its sensors (:class:`meg_qc.report.reading.RecordingData`).
Nothing is read from a report page and nothing is computed from the metric
tables: every number is one the calculation stored, or a share of two stored
counts (a drift map's value of a channel: the mean of its stored drift sizes over the recordings, as the
DatasetChannels means are). Amplitudes are in the display units every report uses
(:func:`meg_qc.systems.amplitude_scale_unit`).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from meg_qc.outputs import Analysis, Found, Inventory, gqi_of, read, select
from meg_qc.report.reading import TYPES, RecordingData, ini_file_values, measured, note_lines, recording_order
from meg_qc.summaries import CORRELATION_THRESHOLD, high_correlations, noise_power_percent
from meg_qc.summary_reading import DatasetView, read_dataset
from meg_qc.systems import amplitude_scale_unit, eeg_unit

#: Every task's label when a recording names none (the summaries' "condition_label").
NO_TASK = "all recordings"
#: The switch value that shows every task together.
ALL_TASKS = "all"
#: A recording's values the dataset report reads from its SimpleMetrics DRIFT block (beside its DatasetRecordings
#: columns): the report's column name and the block's key, in the display unit.
DRIFT_VALUES = {"drift_median": "median_drift", "drift_threshold": "threshold"}


@dataclass
class Recording:
    """One recording of the dataset: its names, its Summary, its rows of DatasetRecordings (one per channel type)
    and its summaries (:class:`meg_qc.summary_reading.RecordingView`)."""

    key: str
    subject: str
    task: str
    entities: Dict[str, str]
    summary: dict
    rows: Dict[str, dict]
    channels: Optional[pd.DataFrame] = None
    epochs: Optional[pd.DataFrame] = None
    psd: Optional[pd.DataFrame] = None
    muscle: Optional[Tuple[str, int, np.ndarray]] = None
    simple_found: Optional[Found] = None
    extra: Dict[str, float] = field(default_factory=dict)
    drift_found: Optional[Found] = None
    texts_found: Optional[Found] = None

    @property
    def types(self) -> List[str]:
        """Its channel types with a row of DatasetRecordings that the calculation measured
        (:func:`meg_qc.report.reading.measured`, from its Summary)."""
        blocks = self.summary.get("channel_types") or {}
        return [t for t in TYPES if t in self.rows and (t not in blocks or measured(blocks[t]))]

    @property
    def label(self) -> str:
        """The recording in words: its subject, session, task and run ("sub-01, task rest, run 2")."""
        parts = [f"sub-{self.subject}"]
        for key, word in (("ses", "session"), ("task", "task"), ("acq", "acquisition"), ("run", "run")):
            value = self.entities.get(key)
            if value:
                parts.append(f"{word} {value}")
        return ", ".join(parts)

    def value(self, ch_type: str, column: str) -> float:
        """A number of its DatasetRecordings row of ``ch_type`` (NaN when not written); a drift value
        (:data:`DRIFT_VALUES`) from its SimpleMetrics, in the display unit."""
        if column in DRIFT_VALUES:
            return self.drift_value(ch_type, DRIFT_VALUES[column])
        try:
            return float((self.rows.get(ch_type) or {}).get(column))
        except (TypeError, ValueError):
            return float("nan")

    def own(self, column: str) -> float:
        """A number the recording has once (head motion, durations), from its first row (``extra``: one the report
        derives, the distance from the subject's usual head position)."""
        if column in self.extra:
            return self.extra[column]
        for row in self.rows.values():
            try:
                return float(row.get(column))
            except (TypeError, ValueError):
                return float("nan")
        return float("nan")

    def text(self, column: str) -> str:
        for row in self.rows.values():
            value = row.get(column)
            if value is not None and not (isinstance(value, float) and np.isnan(value)) and str(value) != "n/a":
                return str(value)
        return ""

    @cached_property
    def simple(self) -> dict:
        """The recording's SimpleMetrics content ({} without it)."""
        return _json_of(self.simple_found)

    @cached_property
    def strings(self) -> dict:
        """The calculation's notes of the recording (its ReportStrings; {} without them)."""
        return _json_of(self.texts_found)

    def notes(self, section: str) -> List[str]:
        """The calculation's notes of a measure (``INITIAL_INFO``, ``ECG`` ...), as plain lines."""
        return note_lines(self.strings.get(section, "") or "")

    def unit_factor(self, ch_type: str) -> float:
        """The factor from the stored SI values to the display unit (fT, fT/cm, µV)."""
        return amplitude_scale_unit(ch_type, self.text("system"))[0]

    def drift_value(self, ch_type: str, key: str) -> float:
        """A value of the recording's drift of ``ch_type`` (its SimpleMetrics DRIFT block), in the display unit (NaN
        without drift)."""
        part = _section(self.simple, "DRIFT", "DRIFT_all_time_series", ch_type)
        return _num(part.get(key)) * self.unit_factor(ch_type) if part else float("nan")

    @cached_property
    def drift_sizes(self) -> Optional[pd.DataFrame]:
        """Each channel's drift size (name, type, drift in the display unit) from the recording's Drift table (None
        without one)."""
        if self.drift_found is None:
            return None
        try:
            df = read(self.drift_found, columns=["Name", "Type", "Drift"])
        except Exception:  # a broken file is said absent, never a reason to fail the report
            return None
        out = pd.DataFrame({"name": df["Name"].astype(str), "type": df["Type"].astype(str),
                            "drift": pd.to_numeric(df["Drift"], errors="coerce").astype(float)})
        out["drift"] *= out["type"].map(self.unit_factor)
        return out

    @property
    def eeg_unit(self) -> str:
        """The display unit of its EEG values when its reference changed it (µV/m² after a Laplacian; "" otherwise)."""
        return eeg_unit(self.simple)

    @property
    def threshold(self) -> float:
        """The |r| above which a channel follows the heartbeats or blinks closely, as its summary was made with."""
        value = (self.summary.get("gqi_measures") or {}).get("correlation_threshold")
        return float(value) if value is not None else CORRELATION_THRESHOLD

    @cached_property
    def flags(self) -> Dict[str, Dict[str, float]]:
        """What the thresholds flag, per channel type (:func:`flags_of`)."""
        return {t: flags_of(self.simple, t, self.threshold, self.summary) for t in self.types}


#: The flags a recording has per channel type: (key, family, words, unit).
FLAGS = (("std_noisy_ch", "std", "Noisy channels by STD", "%"), ("std_flat_ch", "std", "Flat channels by STD", "%"),
         ("std_noisy_ep", "std", "Noisy epochs by STD", "%"), ("std_flat_ep", "std", "Flat epochs by STD", "%"),
         ("ptp_noisy_ch", "ptp", "Noisy channels by PtP", "%"), ("ptp_flat_ch", "ptp", "Flat channels by PtP", "%"),
         ("ptp_noisy_ep", "ptp", "Noisy epochs by PtP", "%"), ("ptp_flat_ep", "ptp", "Flat epochs by PtP", "%"),
         ("drift_ch", "drift", "Drifting channels", "%"),
         ("psd_noise", "psd", "Spectrum in noise peaks", "%"),
         ("ecg_high", "ecg", "Channels following the heartbeats", "%"),
         ("eog_high", "eog", "Channels following the blinks", "%"),
         ("muscle_events", "muscle", "Muscle events", "events"),
         ("muscle_rate", "muscle", "Muscle events per minute", "per minute"),
         ("head_fd", "head", "Seconds above the framewise displacement threshold", "%"))
FLAG_WORDS = {key: words for key, _f, words, _u in FLAGS}
FLAG_UNITS = {key: unit for key, _f, _w, unit in FLAGS}


def flag_unit(key: str) -> str:
    """The unit a flag's title adds to its words: none for a count of events or words that end with it ("Muscle
    events per minute" says its unit)."""
    words, unit = FLAG_WORDS[key], FLAG_UNITS[key]
    return "" if unit == "events" or words.endswith(unit) else unit


def flag_axis(key: str) -> str:
    """A flag's axis title: its words with its unit (:func:`flag_unit`): "Noisy channels by STD (%)", "Muscle events
    per minute", never "... per minute (per minute)"."""
    unit = flag_unit(key)
    return f"{FLAG_WORDS[key]} ({unit})" if unit else FLAG_WORDS[key]


def _json_of(found: Optional[Found]) -> dict:
    """A JSON file of a recording as a dictionary ({} without it, or broken: said absent, never a reason to fail the
    report)."""
    if found is None:
        return {}
    try:
        data = read(found)
    except Exception:  # a broken file is said absent, never a reason to fail the report
        return {}
    return data if isinstance(data, dict) else {}


def _section(data: dict, *keys) -> dict:
    for key in keys:
        data = data.get(key) if isinstance(data, dict) else None
    return data if isinstance(data, dict) else {}


def _share(count, total) -> float:
    try:
        return 100.0 * float(count) / float(total) if float(total) > 0 else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _epoch_flags(section: dict) -> Tuple[float, float]:
    """The shares (%) of noisy and of flat epochs of an epoch section: its counts over its epochs (its details), as
    the GQI resolves them; the stored percents when it lists no epoch."""
    details = section.get("details")
    n = len(details) if isinstance(details, list) else 0
    noisy, flat = section.get("total_num_noisy_ep"), section.get("total_num_flat_ep")
    if isinstance(details, list) and details:
        noisy = sum(1 for d in details if d.get("epoch_too_noisy") is True) if noisy is None else noisy
        flat = sum(1 for d in details if d.get("epoch_too_flat") is True) if flat is None else flat
        return _share(noisy, n), _share(flat, n)
    return _num(section.get("total_perc_noisy_ep")), _num(section.get("total_perc_flat_ep"))


def _num(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def flags_of(simple: dict, ch_type: str, threshold: float, summary: dict) -> Dict[str, float]:
    """What the calculation's thresholds flag in a recording's channel type, as shares in percent (muscle as its
    events and their rate per minute; head motion the share of seconds above its threshold): from the SimpleMetrics
    content, read as the GQI reads it (:func:`meg_qc.summaries.high_correlations`,
    :func:`~meg_qc.summaries.noise_power_percent`), NaN where the recording has no value."""
    out: Dict[str, float] = {}
    for prefix, block, whole, epoch in (("std", "STD", "STD_all_time_series", "STD_epoch"),
                                        ("ptp", "PTP_MANUAL", "ptp_manual_all", "ptp_manual_epoch")):
        out.update(_amplitude_flags(simple, ch_type, prefix, block, whole, epoch))
    drift = _section(simple, "DRIFT", "DRIFT_all_time_series", ch_type)
    out["drift_ch"] = _num(drift.get("percent_of_drifting_ch")) if drift else float("nan")
    noise = noise_power_percent(_section(simple, "PSD", "PSD_global"), ch_type)
    out["psd_noise"] = float(noise) if noise is not None else float("nan")
    for kind, key in (("ecg", "ECG"), ("eog", "EOG")):
        out[f"{kind}_high"] = _high_share(simple, ch_type, key, threshold)
    out.update(_muscle_flags(summary, ch_type))
    rv = summary.get("recording_values") or {}
    out["head_fd"] = _num(rv.get("head_fd_percent"))
    return out


def _amplitude_flags(simple: dict, ch_type: str, prefix: str, block: str, whole: str, epoch: str) -> Dict[str, float]:
    """The shares of noisy and flat channels (the stored percents) and of noisy and flat epochs of STD or PtP."""
    part = _section(simple, block, whole, ch_type)
    noisy, flat = _epoch_flags(_section(simple, block, epoch, ch_type))
    return {f"{prefix}_noisy_ch": _num(part.get("percent_of_noisy_ch")) if part else float("nan"),
            f"{prefix}_flat_ch": _num(part.get("percent_of_flat_ch")) if part else float("nan"),
            f"{prefix}_noisy_ep": noisy, f"{prefix}_flat_ep": flat}


def _high_share(simple: dict, ch_type: str, key: str, threshold: float) -> float:
    """The share of a channel type's channels above the correlation threshold with the ECG or EOG reference."""
    found = [x for x in high_correlations(simple, key, f"all_channels_ranked_by_{key}_contamination_level",
                                          threshold) if x[0] == ch_type and x[2] > 0]
    return float(found[0][3]) if found else float("nan")


def _muscle_flags(summary: dict, ch_type: str) -> Dict[str, float]:
    """The muscle events and their rate per minute, on the channel type the muscle was scored on (NaN otherwise)."""
    mus = summary.get("muscle") or {}
    if mus.get("channel_type") != ch_type or mus.get("n_events") is None:
        return {"muscle_events": float("nan"), "muscle_rate": float("nan")}
    n, seconds = _num(mus.get("n_events")), _num(mus.get("seconds"))
    return {"muscle_events": n, "muscle_rate": 60.0 * n / seconds if seconds > 0 else float("nan")}


@dataclass
class Attempt:
    """One GQI attempt: its key ("1", or the file name of a table given with --input_tsv), its table (one row per
    recording, matched to the recordings' keys), its settings and the files."""

    key: str
    label: str
    table: pd.DataFrame
    rows: Dict[str, dict]
    settings: Optional[Path]
    files: List[Found]


@dataclass
class DatasetData:
    """A modality's recordings and what the analysis holds besides (see the module's text)."""

    name: str
    modality: str
    analysis: Analysis
    inventory: Inventory
    view: DatasetView
    recordings: List[Recording]
    attempts: List[Attempt]
    first_attempt: Optional[str]
    gqi_folder: Optional[Path] = None
    places: Dict[str, Optional[RecordingData]] = field(default_factory=dict)

    @cached_property
    def types(self) -> List[str]:
        present = {t for r in self.recordings for t in r.types}
        return [t for t in TYPES if t in present]

    @cached_property
    def tasks(self) -> List[str]:
        """The tasks in the order their recordings come (the summaries' order)."""
        return list(dict.fromkeys(r.task for r in self.recordings))

    @cached_property
    def subjects(self) -> List[str]:
        return list(dict.fromkeys(r.subject for r in self.recordings))

    def of_task(self, task: str) -> List[Recording]:
        return [r for r in self.recordings if task in (ALL_TASKS, r.task)]

    @cached_property
    def used_settings(self) -> Optional[Found]:
        found = select(self.inventory, "used_settings")
        return sorted(found, key=lambda f: f.param("stamp") or "")[-1] if found else None

    def settings_values(self) -> Dict[str, Dict[str, str]]:
        found = self.used_settings
        if found is None:
            return {}
        return ini_file_values(found.path)

    def place_of(self, task: str) -> Optional[RecordingData]:
        """The recording whose sensor positions the dataset's maps of ``task`` are drawn at: the task's first with a
        Digitization table (else with a channel table), its files read as the subject report reads them."""
        if task in self.places:
            return self.places[task]
        chosen = None
        for rec in self.of_task(task):
            data = _recording_data(self.inventory, rec.key, self.modality)
            if data is None:
                continue
            if data.one("digitization") is not None:
                chosen = data
                break
            chosen = chosen or data
        self.places[task] = chosen
        return chosen


def _recording_data(inventory: Inventory, stem: str, modality: str) -> Optional[RecordingData]:
    found = [f for f in inventory.found if f.recording is not None and f.recording.stem == stem
             and f.recording.modality == modality]
    if not found:
        return None
    data = RecordingData(found[0].recording)
    for f in found:
        if f.kind != "gqi_recording":
            data.files.setdefault(f.kind, []).append(f)
    return data


def _recordings(view: DatasetView, inventory: Inventory, modality: str) -> List[Recording]:
    """The recordings of the summaries, in their order, with their rows, summaries and SimpleMetrics."""
    simple, drift, texts = (_by_recording(inventory, kind, modality)
                            for kind in ("simple_metrics", "drift_per_channel", "report_texts"))
    rows: Dict[str, Dict[str, dict]] = {}
    for row in view.recordings.to_dict("records"):
        rows.setdefault(str(row["run_key"]), {})[str(row["channel_type"])] = row
    out = []
    for key, by_type in rows.items():
        rv = view.by_recording.get(key)
        if rv is None:
            continue
        entities = _entities(rv.summary)
        first = next(iter(by_type.values()))
        task = str(first.get("condition_label") or NO_TASK)
        out.append(Recording(key, entities.get("sub") or str(first.get("subject")), task, entities, rv.summary,
                             by_type, rv.channels, rv.epochs, rv.psd, rv.muscle, simple.get(key),
                             drift_found=drift.get(key), texts_found=texts.get(key)))
    return out


def _by_recording(inventory: Inventory, kind: str, modality: str) -> Dict[str, Found]:
    """The files of a kind by their recording's name (the modality's recordings)."""
    return {f.recording.stem: f for f in select(inventory, kind)
            if f.recording is not None and f.recording.modality == modality}


def _entities(summary: dict) -> Dict[str, str]:
    """A recording's BIDS entities as its summary holds them, those with a value."""
    return {k: str(v) for k, v in (summary.get("entities") or {}).items() if v not in (None, "")}


def _gqi_key(row: dict) -> Tuple[str, str, str, str]:
    """A GQI table row's recording, as (subject, session, task, run): the task holds the run as
    "task (run-01)" when the recording has one."""
    task = str(row.get("task") or "")
    match = re.search(r"\s*\(run-([^)]+)\)\s*$", task)
    run = match.group(1) if match else ""
    task = task[:match.start()] if match else task
    session = row.get("session")
    session = "" if session is None or (isinstance(session, float) and np.isnan(session)) else str(session)
    return (str(row.get("subject") or "").replace("sub-", ""), session.replace("ses-", ""), task, run)


def _match_rows(table: pd.DataFrame, recordings: Sequence[Recording]) -> Dict[str, dict]:
    """Each recording's row of a GQI table (by subject, session, task and run)."""
    by_key = {}
    for rec in recordings:
        e = rec.entities
        by_key[(rec.subject, e.get("ses", ""), e.get("task", ""), e.get("run", ""))] = rec.key
    out = {}
    for row in table.to_dict("records"):
        key = by_key.get(_gqi_key(row))
        if key is not None:
            out[key] = row
    return out


def _attempt_number(found: Found) -> Optional[int]:
    try:
        return int(found.param("attempt"))
    except (TypeError, ValueError):
        return None


def attempts_of(analysis: Analysis, inventory: Inventory, modality: str, recordings: Sequence[Recording],
                input_tsv: Optional[str] = None) -> Tuple[List[Attempt], Optional[Path]]:
    """Every GQI attempt found for the modality (the GQI folder the reports read, :func:`meg_qc.outputs.gqi_of`),
    oldest first; with ``input_tsv`` the table it names too, when it is not one of them."""
    folder, tables, settings = gqi_of(analysis, inventory)
    by_attempt: Dict[int, Found] = {}
    for f in tables:
        n = _attempt_number(f)
        if n is not None and (f.param("modality") or modality) == modality:
            by_attempt[n] = f
    ini = {_attempt_number(f): Path(f.path) for f in settings}
    out = []
    for n in sorted(by_attempt):
        table = _gqi_table(by_attempt[n].path)
        out.append(Attempt(str(n), f"Attempt {n}", table, _match_rows(table, recordings), ini.get(n),
                           [by_attempt[n]]))
    if input_tsv and not any(Path(a.files[0].path).resolve() == Path(input_tsv).resolve() for a in out):
        table = _gqi_table(input_tsv)
        name = Path(input_tsv).name
        out.append(Attempt(name, f"The table {name}", table, _match_rows(table, recordings), None, []))
    return out, folder


def _gqi_table(path) -> pd.DataFrame:
    """A GQI table, the recording's names as written ("01" stays "01"), every other column as its values."""
    return pd.read_csv(path, sep="\t", dtype={"task": str, "session": str, "subject": str})


def first_attempt(attempts: Sequence[Attempt], attempt: Optional[int], input_tsv: Optional[str]) -> Optional[str]:
    """The attempt the report opens on: the table ``input_tsv`` names, else attempt ``attempt``, else the latest
    (a request that is not found is an error naming those that are)."""
    if not attempts:
        return None
    named = _named_attempt(attempts, input_tsv) if input_tsv else None
    if named is not None:
        return named
    if attempt:
        return _asked_attempt(attempts, attempt)
    numbered = [a for a in attempts if a.key.isdigit()]
    return (numbered or attempts)[-1].key


def _asked_attempt(attempts: Sequence[Attempt], attempt: int) -> str:
    """Attempt ``attempt`` when it was found; an error naming the attempts found when it was not."""
    keys = [a.key for a in attempts]
    if str(attempt) not in keys:
        raise FileNotFoundError(f"GQI attempt {attempt} not found; the attempts found: " + ", ".join(keys))
    return str(attempt)


def _named_attempt(attempts: Sequence[Attempt], input_tsv: str) -> Optional[str]:
    """The attempt whose table ``input_tsv`` names (by its path, or the name a table of the user's has)."""
    path = Path(input_tsv).resolve()
    for a in attempts:
        if a.files and Path(a.files[0].path).resolve() == path or a.key == Path(input_tsv).name:
            return a.key
    return None


def dataset_data(analysis: Analysis, inventory: Inventory, modality: str, name: str, *,
                 attempt: Optional[int] = None, input_tsv: Optional[str] = None) -> Optional[DatasetData]:
    """The modality's recordings and every GQI attempt (None when the analysis has no dataset summaries of it).
    ``inventory``: the calculation's, its summaries made ready (:func:`meg_qc.summary_reading.prepare`)."""
    view = read_dataset(inventory, modality)
    if view is None or view.recordings is None or view.recordings.empty:
        return None
    recs = _recordings(view, inventory, modality)
    recs.sort(key=lambda r: (r.task, ) + recording_order(_FakeRecording(r)))
    for key, value in head_from_usual(recs).items():
        next(r for r in recs if r.key == key).extra["head_from_usual"] = value
    attempts, folder = attempts_of(analysis, inventory, modality, recs, input_tsv)
    return DatasetData(name, modality, analysis, inventory, view, recs, attempts,
                       first_attempt(attempts, attempt, input_tsv), folder)


@dataclass
class _FakeRecording:
    """A recording's entities as :func:`meg_qc.report.reading.recording_order` reads them."""

    rec: Recording

    def entity(self, key: str) -> Optional[str]:
        return self.rec.entities.get(key)


def head_from_usual(recs: Sequence[Recording]) -> Dict[str, float]:
    """How far each recording's mean head position lies from the median position of its subject's recordings
    (mm; NaN for a subject's only recording, or without head positions): runs far apart need a head-position
    transformation before they are combined."""
    origin = {r.key: np.array([r.own(f"head_origin_{a}") for a in "xyz"]) for r in recs}
    by_subject: Dict[str, List[str]] = {}
    for r in recs:
        if np.isfinite(origin[r.key]).all():
            by_subject.setdefault(r.subject, []).append(r.key)
    out = {r.key: float("nan") for r in recs}
    for keys in by_subject.values():
        if len(keys) < 2:
            continue
        usual = np.median(np.array([origin[k] for k in keys]), axis=0)
        for k in keys:
            out[k] = float(np.linalg.norm(origin[k] - usual))
    return out


def plugin_agreements(recs: Sequence[Recording]) -> List[Tuple[str, str, int, float, float, float]]:
    """(plugin, ECG or EOG, recordings compared, median precision, median recall, lowest recall) over the recordings
    where a plugin's events could be matched with the recording's own reference (the summaries'
    ``plugin_agreement``: "megnet:ECG:0.98:0.95;...")."""
    values: Dict[Tuple[str, str], List[Tuple[float, float]]] = {}
    for r in recs:
        for item in filter(None, r.text("plugin_agreement").split(";")):
            try:
                source, kind, prec, rec = item.split(":")
                values.setdefault((source, kind), []).append((float(prec), float(rec)))
            except ValueError:
                continue
    out = []
    for (source, kind), pairs in sorted(values.items()):
        a = np.asarray(pairs, dtype=float)
        out.append((source, kind, len(pairs), float(np.median(a[:, 0])), float(np.median(a[:, 1])),
                    float(np.min(a[:, 1]))))
    return out


__all__ = ["ALL_TASKS", "Attempt", "DRIFT_VALUES", "DatasetData", "FLAGS", "FLAG_UNITS", "FLAG_WORDS", "NO_TASK", "Recording",
           "attempts_of", "dataset_data", "first_attempt", "flag_axis", "flag_unit", "flags_of", "head_from_usual",
           "plugin_agreements"]
