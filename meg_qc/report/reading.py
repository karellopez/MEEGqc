"""What a report reads: a subject's recordings, from the calculation's outputs (M3.3).

Everything a subject report shows is read here, through :mod:`meg_qc.outputs`
(the registry of kinds, one scan, one reader) and the summaries the
calculation stored (:mod:`meg_qc.summaries`): never from a report page.
A :class:`RecordingData` reads each of its files once, when a part of the
report first asks for it, so a part left out reads nothing of its own; what
the calculation measured it reads as :mod:`meg_qc.report.measures` gives it.
Amplitudes are given in the display units every report uses
(:func:`meg_qc.systems.amplitude_scale_unit`: fT, fT/cm, µV).
"""
from __future__ import annotations

import configparser
import re
from dataclasses import dataclass, field
from functools import cached_property
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from meg_qc.outputs import Analysis, Found, Inventory, Recording, read, select
from meg_qc.report.info import read_text
from meg_qc.report.measures import MeasureReading
from meg_qc.systems import amplitude_scale_unit, eeg_unit

#: The channel types a report shows, in its order.
TYPES = ("mag", "grad", "eeg")
#: The entries of a channel type's Summary block (``channel_types[<type>]``) that describe the type, not measure it.
_DESCRIBING = frozenset({"units", "n_channels", "std_n_epochs", "ptp_n_epochs", "metrics"})
#: What each type is called.
TYPE_LABEL = {"mag": "MAG", "grad": "GRAD", "eeg": "EEG"}
TYPE_WORDS = {"mag": "magnetometers", "grad": "gradiometers", "eeg": "EEG channels"}
#: The entities a recording switch can be made of, in BIDS order, with their labels.
SWITCH_ENTITIES = (("ses", "Session"), ("task", "Task"), ("acq", "Acquisition"), ("ce", "Contrast"),
                   ("rec", "Reconstruction"), ("dir", "Direction"), ("run", "Run"), ("proc", "Processing"),
                   ("recording", "Recording"))

@dataclass
class RecordingData(MeasureReading):
    """One recording of a subject and every file of its results."""

    recording: Recording
    files: Dict[str, List[Found]] = field(default_factory=dict)
    gqi: List[Tuple[int, Found]] = field(default_factory=list)

    # -- naming ----------------------------------------------------------------------------------------------
    @property
    def key(self) -> str:
        return self.recording.stem

    @property
    def modality(self) -> str:
        return self.recording.modality

    def entity(self, name: str) -> Optional[str]:
        return self.recording.entity(name)

    @property
    def label(self) -> str:
        """The recording in words: its task, run and the other entities that name it."""
        parts = []
        for key, label in SWITCH_ENTITIES:
            value = self.entity(key)
            if value:
                parts.append(f"{label.lower()} {value}")
        return ", ".join(parts) or self.key

    def one(self, kind: str, **params) -> Optional[Found]:
        for found in self.files.get(kind, []):
            if all(found.param(k) == v for k, v in params.items()):
                return found
        return None

    def all(self, kind: str) -> List[Found]:
        return list(self.files.get(kind, []))

    # -- the JSON files --------------------------------------------------------------------------------------
    def _json(self, kind: str) -> dict:
        found = self.one(kind)
        if found is None:
            return {}
        try:
            data = read(found)
        except Exception:  # a broken file is said absent, never a reason to fail the report
            return {}
        return data if isinstance(data, dict) else {}

    @cached_property
    def summary(self) -> dict:
        return self._json("recording_summary")

    @cached_property
    def simple(self) -> dict:
        return self._json("simple_metrics")

    @cached_property
    def strings(self) -> dict:
        return self._json("report_texts")

    @cached_property
    def events(self) -> dict:
        return self._json("event_summary")

    @cached_property
    def info(self):
        """The recording's MNE Info as the calculation stored it (RawInfo), None without it."""
        found = self.one("recording_info")
        if found is None:
            return None
        try:
            return read(found)
        except Exception:
            return None

    # -- tables ---------------------------------------------------------------------------------------------
    def table(self, kind: str, columns=None, **params) -> Optional[pd.DataFrame]:
        found = self.one(kind, **params)
        if found is None:
            return None
        try:
            df = read(found, columns=columns)
        except Exception:
            return None
        return df.drop(columns=[c for c in df.columns if str(c).startswith("Unnamed:")], errors="ignore")

    @cached_property
    def channels(self) -> pd.DataFrame:
        """name, type, area, area_color, system, x, y, z (the channel table)."""
        df = self.table("channel_table")
        if df is None:
            return pd.DataFrame(columns=["name", "type", "area", "area_color", "system", "x", "y", "z"])
        out = pd.DataFrame({"name": df["Name"].astype(str), "type": df["Type"].astype(str),
                            "area": df["Lobe"].fillna("").astype(str), "area_color": df["Lobe Color"].fillna("").astype(str),
                            "system": df["System"].fillna("").astype(str) if "System" in df else ""})
        for k, axis in enumerate("xyz"):
            col = f"Sensor_location_{k}"
            out[axis] = pd.to_numeric(df[col], errors="coerce") if col in df else np.nan
        return out

    @property
    def system(self) -> str:
        return str(self.summary.get("system") or (self.channels["system"].iloc[0] if len(self.channels) else ""))

    @property
    def types(self) -> List[str]:
        """The channel types the calculation measured (:func:`measured`); those of the channel table for outputs
        whose Summary names none."""
        present = self.summary.get("channel_types") or {}
        if present:
            return [t for t in TYPES if measured(present.get(t))]
        return [t for t in TYPES if t in set(self.channels["type"])] if len(self.channels) else []

    def unit(self, ch_type: str) -> Tuple[float, str]:
        """``ch_type``'s display unit (fT, fT/cm, µV) and its factor from the stored SI values; for EEG after a
        Laplacian reference the data's own unit (V/m², so µV/m²: :func:`eeg_unit`)."""
        factor, unit = amplitude_scale_unit(ch_type, self.system)
        return factor, eeg_unit(self.simple) if ch_type == "eeg" and eeg_unit(self.simple) else unit

    @property
    def eeg_reference(self) -> dict:
        """The EEG reference the calculation applied, as it stored it (SimpleMetrics ``EEG``/``reference``: the
        setting, the method applied, the recorded reference, the channels, pairs and electrodes left out, the unit;
        {} for outputs without it)."""
        return eeg_reference(self.simple)

    def area_of(self) -> Dict[str, str]:
        ch = self.channels
        return dict(zip(ch["name"], ch["area"]))

    @property
    def duration(self) -> Optional[float]:
        value = self.summary.get("duration_s")
        return float(value) if value is not None else None
    # -- muscle, head, events ------------------------------------------------------------------------------------
    @cached_property
    def muscle(self) -> Optional[pd.DataFrame]:
        return self.table("muscle")

    @cached_property
    def head_positions(self) -> Optional[pd.DataFrame]:
        return self.table("head_positions")

    @cached_property
    def head_motion(self) -> Optional[pd.DataFrame]:
        return self.table("head_motion")

    @cached_property
    def stimulus(self) -> Optional[pd.DataFrame]:
        return self.table("stimulus")

    @cached_property
    def digitization(self) -> Optional[pd.DataFrame]:
        return self.table("digitization")

    def notes(self, section: str) -> List[str]:
        """The calculation's notes of a measure (ReportStrings), as plain lines."""
        return note_lines(self.strings.get(section, "") or "")


def measured(block) -> bool:
    """True when a channel type's Summary block holds a measured number. The block of a type whose channels the
    calculation did not analyze (a recording with none of the channel types ``[GENERAL] ch_types`` names: its
    channels are in the tables, without a value) holds none, so the reports show no figure, number or flag of it
    and say what the calculation noted instead."""
    return isinstance(block, dict) and any(isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)
                                           for k, v in block.items() if k not in _DESCRIBING)


def eeg_reference(simple: dict) -> dict:
    """The EEG reference block of a recording's simple metrics ({} without it)."""
    block = simple.get("EEG") if isinstance(simple, dict) else None
    ref = block.get("reference") if isinstance(block, dict) else None
    return ref if isinstance(ref, dict) else {}


def note_lines(text: str) -> List[str]:
    """An HTML note as plain lines: tables dropped, breaks and paragraphs as lines, tags removed."""
    import html as _html

    text = re.sub(r"<table.*?</table>", " ", str(text), flags=re.S | re.I)
    text = re.sub(r"<br\s*/?>|</?p\b[^>]*>|</li>|</div>", "\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", "", text)
    lines = [re.sub(r"\s+", " ", _html.unescape(x)).strip() for x in text.splitlines()]
    return [x for x in lines if x]


@dataclass
class SubjectData:
    """A subject's recordings of one modality and what the analysis holds besides."""

    subject: str
    modality: str
    dataset_name: str
    analysis: Analysis
    inventory: Inventory
    recordings: List[RecordingData]
    gqi_settings: Dict[int, Found] = field(default_factory=dict)

    @cached_property
    def types(self) -> List[str]:
        present = {t for r in self.recordings for t in r.types}
        return [t for t in TYPES if t in present]

    @cached_property
    def attempts(self) -> List[int]:
        return sorted({a for r in self.recordings for a, _f in r.gqi})

    @cached_property
    def used_settings(self) -> Optional[Found]:
        found = select(self.inventory, "used_settings")
        return sorted(found, key=lambda f: f.param("stamp") or "")[-1] if found else None

    def settings_values(self) -> Dict[str, Dict[str, str]]:
        """The settings the calculation used, by section (empty without a snapshot)."""
        found = self.used_settings
        if found is None:
            return {}
        return ini_file_values(found.path)

    def gqi_of(self, recording: RecordingData) -> List[Tuple[int, dict]]:
        out = []
        for attempt, found in sorted(recording.gqi):
            try:
                data = read(found)
            except Exception:
                continue
            if isinstance(data, dict):
                out.append((attempt, data))
        return out


def ini_file_values(path) -> Dict[str, Dict[str, str]]:
    """A settings file's values by section, the file read as UTF-8 (one that is not is read with its other bytes
    replaced, and said where the settings are shown: :func:`meg_qc.report.info.read_text`)."""
    return ini_values(read_text(path)[0])


def ini_values(text: str) -> Dict[str, Dict[str, str]]:
    parser = configparser.ConfigParser(interpolation=None, strict=False)
    parser.optionxform = str
    try:
        parser.read_string(text)
    except configparser.Error:
        return {}
    return {section: dict(parser.items(section)) for section in parser.sections()}


def subject_data(analysis: Analysis, inventory: Inventory, subject: str, modality: str,
                 dataset_name: str) -> SubjectData:
    """The subject's recordings of ``modality`` and every file of each, from the inventory."""
    by_key: Dict[str, RecordingData] = {}
    for found in select(inventory, subject=subject):
        rec = found.recording
        if rec is not None and rec.modality == modality:
            _add_file(by_key.setdefault(rec.stem, RecordingData(rec)), found)
    recordings = [r for r in sorted(by_key.values(), key=lambda r: recording_order(r.recording))
                  if r.one("simple_metrics") is not None or r.one("channel_table") is not None]
    settings = {}
    for found in select(inventory, "gqi_settings"):
        attempt = _attempt_of(found)
        if attempt is not None:
            settings[attempt] = found
    return SubjectData(subject, modality, dataset_name, analysis, inventory, recordings, settings)


def _add_file(data: RecordingData, found: Found) -> None:
    """A file of a recording: a GQI attempt's result by its attempt (left out without a number), else by its kind."""
    if found.kind != "gqi_recording":
        data.files.setdefault(found.kind, []).append(found)
        return
    attempt = _attempt_of(found)
    if attempt is not None:
        data.gqi.append((attempt, found))


def _attempt_of(found: Found) -> Optional[int]:
    """The GQI attempt a file belongs to (0 when it names none), None when its attempt is not a number."""
    try:
        return int(found.param("attempt") or 0)
    except ValueError:
        return None


def recording_order(rec: Recording) -> tuple:
    """Recordings by session, task, then the other entities, numbers as numbers."""
    def key(value: Optional[str]):
        value = value or ""
        return (0, int(value), "") if value.isdigit() else (1, 0, value)
    return tuple(key(rec.entity(k)) for k, _label in SWITCH_ENTITIES)


def subject_modalities(inventory: Inventory) -> Dict[str, List[str]]:
    """Every subject with results and the modalities of its recordings."""
    out: Dict[str, set] = {}
    for found in inventory.found:
        rec = found.recording
        if rec is None or found.kind not in ("simple_metrics", "channel_table"):
            continue
        out.setdefault(rec.subject, set()).add(rec.modality)
    return {s: sorted(m) for s, m in sorted(out.items(), key=lambda kv: str(kv[0]))}


__all__ = ["RecordingData", "SWITCH_ENTITIES", "SubjectData", "TYPES", "TYPE_LABEL", "TYPE_WORDS", "eeg_reference",
           "ini_file_values", "ini_values", "note_lines", "recording_order", "subject_data", "subject_modalities"]
