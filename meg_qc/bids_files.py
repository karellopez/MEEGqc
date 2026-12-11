"""The files a BIDS rule defines, which the BIDS layout writes beside the
MEEGqc tables so that other tools (MNE-BIDS, BIDS apps) read MEEGqc's
results (roadmap 2.4b, MEEGQC_NEXT_ROUND_PLAN 14b, 14c and 14d).

Each is made from the MEEGqc tables a recording's calculation has just
written, never from a second computation of a metric, so its values are the
tables' (the tests read both back and compare them):

* ``<stem>_desc-meegqc_channels.tsv`` (:func:`channels`): one row per channel
  MEEGqc analyzed; BIDS's columns first (``name``, ``type``, ``units``,
  ``status`` and ``status_description``, both ``n/a``: MNE-BIDS marks a
  channel whose status is ``bad`` as bad, and MEEGqc's STD rule flags too
  many channels to be read so, plan 14b), then the channel's results over
  the whole recording: STD and peak-to-peak amplitude in the channel's
  units, MEEGqc's flags of them (``meegqc_std_flag``, ``meegqc_ptp_flag``:
  noisy, flat or normal), how often its epochs were flagged, its share of
  line noise, and its ECG and EOG correlation. The per-epoch matrices, the
  spectrum, the average heartbeat and blink waves and a plugin's second
  analysis stay in their MEEGqc tables: they are not one value per channel.
* ``<stem>_desc-meegqc_events.tsv`` (:func:`events`): the heartbeats and the
  blinks the recording's ECG and EOG references found (``heartbeat``,
  ``blink``, or ``saccade`` for a plugin's eye-movement component), as
  impulses, and the muscle bursts as ``BAD_muscle`` spans, which MNE leaves
  out of epochs and of data read with ``reject_by_annotation``. The noisy and
  flat epochs are not written: their flag is per channel type and is a vote
  of the channels in a stimulus-locked window that may overlap the next, so
  a ``BAD`` span would reject every channel type's data for one type's flag.
* ``<stem with recording-<plugin>>_physio.tsv.gz`` (:func:`physio`): a
  plugin's synthetic ECG (``cardiac``) and EOG (``eog``) signals, as its
  reference tables hold them; no header row, the columns named in the JSON.
* in the motion datatype (:func:`motion`): a MEG recording's head motion,
  once per second, ``_motion.tsv`` without a header row, ``_motion.json``
  and ``_channels.tsv`` (+ JSON) naming each column: the time of each row
  (LATENCY), the head's position relative to the start (POS, mm) and its
  orientation relative to the start as a quaternion (ORNT; the MEEGqc table
  holds a rotation vector, for which BIDS has no component, and x/y/z ORNT
  channels are Euler angles), and the head's position in the device (POS).
  The displacement, rotation and framewise displacement stay in the MEEGqc
  table ``desc-HeadMotion``.
* ``<stem>_desc-meegqc_coordsystem.json`` (:func:`coordsystem`) and a MEG
  recording's ``<stem>_desc-meegqc_headshape.pos`` (:func:`headshape`): the
  coordinate system the recording's Digitization table is in (MNE's head
  frame, the Neuromag head coordinates, in meters), its anatomical landmarks
  and head coils, and its digitized head shape (BIDS's head shape rule allows
  no task and its coordinate system rule no run, so ``.bidsignore`` lists
  those of recordings that have them). Each sensor's position and orientation
  and the device-to-head transform stay in the MEEGqc table.

Times are seconds from the recording's first sample, as BIDS defines an
event's onset: MEEGqc counts from the start of the signal it analyzed, which
is later when the settings crop the recording's start (``data_crop_tmin``),
so :func:`analyzed_start` is added. The muscle spans are where the muscle
z-scores the MEEGqc table holds exceed the threshold the recording was
computed with, gaps shorter than ``min_length_good`` joined, as MNE's
``annotate_muscle_zscore`` marks ``BAD_muscle``; each row is one of MEEGqc's
muscle events (a z-score peak) with its burst's span.

:func:`write_files` writes them where the analysis's layout defines them
(``BIDS_DEFINED``; the MEEGqc layout defines none) through
:mod:`meg_qc.outputs`, which also reads them back (a table without a header
row with the names its sidecar or ``_channels.tsv`` gives).
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from meg_qc.outputs import LAYOUTS, Analysis, Found, header, path_for, read, read_pieces, scan, write
from meg_qc.outputs import kinds as K
from meg_qc.outputs.columns import COLUMNS
from meg_qc.outputs.kinds import NotInLayout
from meg_qc.bids_digitization import coordsystem, headshape, say_without_digitization
from meg_qc.reference_tables import no_blink_events
from meg_qc.systems import is_axial

#: A missing value, as BIDS writes it.
NA = "n/a"

#: Rows of a MEEGqc table read at a time. A recording's tables of one row
#: per sample (its ECG and EOG references, its muscle z-scores) hold about
#: 1.2 million rows for 20 minutes; read whole, pandas reads every cell of
#: one first (about 0.5 GB for a reference table), whatever columns are kept.
PIECE_ROWS = 100_000

#: How BIDS names MEG and EEG channel types (``objects.columns.type__channels``),
#: by MNE's coil types as MNE-BIDS 0.20.0 maps them (``mne_bids.pick.get_coil_types``):
#: the gradiometers of CTF, KIT and the BabyMEG are axial, MEGIN's planar.
_AXIAL_COILS = ("FIFFV_COIL_KIT_GRAD", "FIFFV_COIL_CTF_GRAD", "FIFFV_COIL_AXIAL_GRAD_5CM", "FIFFV_COIL_BABY_GRAD")
_PLANAR_COILS = ("FIFFV_COIL_VV_PLANAR_T1", "FIFFV_COIL_VV_PLANAR_T2", "FIFFV_COIL_VV_PLANAR_T3")
_MAG_COILS = ("FIFFV_COIL_POINT_MAGNETOMETER", "FIFFV_COIL_VV_MAG_W", "FIFFV_COIL_VV_MAG_T1",
              "FIFFV_COIL_VV_MAG_T2", "FIFFV_COIL_VV_MAG_T3", "FIFFV_COIL_NM_122", "FIFFV_COIL_MAGNES_MAG",
              "FIFFV_COIL_BABY_MAG", "FIFFV_COIL_QUSPIN_ZFOPM_MAG", "FIFFV_COIL_QUSPIN_ZFOPM_MAG2",
              "FIFFV_COIL_FIELDLINE_OPM_MAG_GEN1", "FIFFV_COIL_KERNEL_OPM_MAG_GEN1")
#: The unit of each BIDS channel type's signal: an axial gradiometer
#: measures a field difference over its baseline, in T.
UNITS = {"MEGMAG": "T", "MEGGRADAXIAL": "T", "MEGGRADPLANAR": "T/m", "EEG": "V", "MEGOTHER": NA}

#: What MEEGqc's flags of a channel over the whole recording say.
FLAGS = {"noisy": "the metric found the channel noisy over the whole recording",
         "flat": "the metric found the channel flat over the whole recording",
         "normal": "neither noisy nor flat"}

#: The trial types of the events.
TRIAL_TYPES = {
    "heartbeat": "A heartbeat (R peak) the ECG reference found.",
    "blink": "A blink the EOG reference found.",
    "saccade": "An eye movement the EOG reference found (a plugin's eye-movement component, "
               "used when it found no blink component).",
    "BAD_muscle": "A muscle burst: the span where the muscle z-score is above the threshold, as MNE "
                  "marks BAD_muscle (MNE leaves BAD spans out of epochs and of data read with "
                  "reject_by_annotation).",
}

#: The physio columns, by the reference each is taken from.
PHYSIO_COLUMNS = (("ECG", "cardiac"), ("EOG", "eog"))

#: The motion file's channels: (name, component, type, reference frame, the
#: MEEGqc head motion table's column it is taken from, None when computed).
MOTION_CHANNELS = (
    ("latency", NA, "LATENCY", NA, "t"),
    ("head_x", "x", "POS", "start", "x"),
    ("head_y", "y", "POS", "start", "y"),
    ("head_z", "z", "POS", "start", "z"),
    ("head_quat_x", "quat_x", "ORNT", "start", None),
    ("head_quat_y", "quat_y", "ORNT", "start", None),
    ("head_quat_z", "quat_z", "ORNT", "start", None),
    ("head_quat_w", "quat_w", "ORNT", "start", None),
    ("origin_x", "x", "POS", "device", "origin_x"),
    ("origin_y", "y", "POS", "device", "origin_y"),
    ("origin_z", "z", "POS", "device", "origin_z"),
)
_MOTION_UNITS = {"LATENCY": "s", "POS": "mm", "ORNT": NA}
#: The point the motion channels track.
TRACKED_POINT = "head"
#: The reference frames of the motion channels.
REFERENCE_FRAMES = {
    "start": {"Description": "The head's own position and orientation at the recording's first row, the "
                             "axes those of the MEG device's coordinate frame as MNE reads it.",
              "RotationRule": "right-hand", "RotationOrder": NA},
    "device": {"Description": "The MEG device's coordinate frame as MNE reads it.", "RotationRule": NA,
               "RotationOrder": NA},
}


# --------------------------------------------------------------------------- #
# What a recording was computed with
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Computed:
    """The settings a recording's tables were computed with that a BIDS file
    needs: where the analyzed signal starts in the recording
    (``data_crop_tmin``, s) and the muscle metric's threshold and
    ``min_length_good`` (s); None when the muscle metric was not set up."""

    crop_tmin: float = 0.0
    muscle_threshold: Optional[float] = None
    muscle_min_length_good: float = 0.0

    @classmethod
    def from_settings(cls, all_qc_params: Mapping) -> "Computed":
        """From the parsed settings (``settings_reading.get_all_config_params``)."""
        default = all_qc_params.get("default") or {}
        muscle = all_qc_params.get("Muscle") or {}
        thresholds = muscle.get("threshold_muscle") or []
        return cls(crop_tmin=float(default.get("crop_tmin") or 0.0),
                   muscle_threshold=float(thresholds[0]) if thresholds else None,
                   muscle_min_length_good=float(muscle.get("min_length_good") or 0.0))


def analyzed_start(sfreq: float, computed: Computed) -> float:
    """Where the analyzed signal starts in the recording (s from its first
    sample): 0, or the crop's start on the recording's sample grid (MNE's
    ``crop`` keeps the first sample at or after it)."""
    if computed.crop_tmin <= 0:
        return 0.0
    return round(computed.crop_tmin * sfreq) / sfreq


def defined(analysis: Analysis) -> bool:
    """True when the analysis's layout writes the files a BIDS rule defines."""
    return bool(LAYOUTS[analysis.layout].BIDS_DEFINED)


# --------------------------------------------------------------------------- #
# Reading the MEEGqc tables
# --------------------------------------------------------------------------- #
def _text(value) -> str:
    """A cell as the BIDS file holds it: its text, ``n/a`` for an empty one."""
    text = "" if value is None else str(value)
    return text if text != "" else NA


def _number(text) -> float:
    text = "" if text is None else str(text)
    return float(text) if text not in ("", NA) else float("nan")


def _numbers(values) -> np.ndarray:
    """Cells as floats, parsed exactly (Python's ``float``), empty as NaN."""
    return np.fromiter((_number(v) for v in values), dtype=float, count=len(values))


def _columns(found: Found, wanted: Iterable[str]) -> pd.DataFrame:
    """The columns of ``wanted`` the table has, as their text (verbatim),
    read in pieces of :data:`PIECE_ROWS` rows."""
    have = header(found)
    names = [c for c in wanted if c in have]
    if not names:
        return pd.DataFrame()
    with read_pieces(found, names, PIECE_ROWS) as pieces:
        return pd.concat(pieces, ignore_index=True)


def _by_name(found: Optional[Found], key: str, columns: Iterable[str]) -> Dict[str, Dict[str, str]]:
    """``{channel: {column: text}}`` of a per-channel table (its channels in
    ``key``)."""
    if found is None:
        return {}
    df = _columns(found, [key] + list(columns))
    if key not in df:
        return {}
    return {row[key]: {c: row[c] for c in df.columns if c != key} for row in df.to_dict("records")}


def _made_from(found: Iterable[Optional[Found]]) -> str:
    """The MEEGqc tables a file was made from, by their desc
    (``desc-STDs, desc-PtPsManual``). Said in the sidecar's ``Description``,
    not in ``Sources``: schema 1.11.1 describes ``Sources`` as BIDS URIs but
    gives its items the ``dataset_relative`` format, which refuses them, and
    relative paths are deprecated there."""
    descs = []
    for f in found:
        if f is not None:
            desc = "desc-" + K.fill(K.kind(f.kind).desc, dict(f.params))
            if desc not in descs:
                descs.append(desc)
    return ", ".join(descs)


def _described(kind: str, columns: Iterable[str]) -> Dict[str, Dict[str, str]]:
    """``{column: {"Description": ...}}`` from :mod:`meg_qc.outputs.columns`."""
    texts = COLUMNS[kind]
    return {c: {"Description": texts[c]} for c in columns}


# --------------------------------------------------------------------------- #
# The channels
# --------------------------------------------------------------------------- #
_PER_CHANNEL = (
    ("STDs", "Name", {"STD all": "std"}),
    ("PtPsManual", "Name", {"PtP all": "ptp"}),
    ("ChannelSummary", "name", {c: c for c in ("std_noisy_epochs_percent", "std_flat_epochs_percent",
                                               "ptp_noisy_epochs_percent", "ptp_flat_epochs_percent",
                                               "mains_ratio", "mains_harmonics_ratio")}),
    ("ECGs", "Name", {c: c for c in ("ecg_corr_coeff", "ecg_pval", "ecg_amplitude_ratio", "ecg_similarity_score")}),
    ("EOGs", "Name", {c: c for c in ("eog_corr_coeff", "eog_pval", "eog_amplitude_ratio", "eog_similarity_score")}),
)
#: The flags, from the recording's SimpleMetrics: (column, metric, section).
_FLAG_SOURCES = (("meegqc_std_flag", "STD", "STD_all_time_series"),
                 ("meegqc_ptp_flag", "PTP_MANUAL", "ptp_manual_all"))
#: The columns of the channels file, in order.
CHANNEL_COLUMNS = (("name", "type", "units", "status", "status_description", "std", "ptp")
                   + tuple(c for c, _m, _s in _FLAG_SOURCES)
                   + tuple(out for desc, _key, cols in _PER_CHANNEL[2:] for out in cols.values()))


@lru_cache(maxsize=None)
def _coil_types() -> Dict[int, str]:
    from mne.io.constants import FIFF

    out = {}
    for names, bids_type in ((_AXIAL_COILS, "MEGGRADAXIAL"), (_PLANAR_COILS, "MEGGRADPLANAR"),
                             (_MAG_COILS, "MEGMAG")):
        for name in names:
            if hasattr(FIFF, name):
                out[int(getattr(FIFF, name))] = bids_type
    return out


def bids_channel_type(meegqc_type: str, system: str, coil_type: Optional[int]) -> str:
    """BIDS's type of a channel MEEGqc analyzed as ``meegqc_type`` (mag,
    grad, eeg): EEG, else by the coil type the recording's information gives;
    for a channel whose coil type MEEGqc's retyping removed (a CTF axial
    gradiometer MEEGqc reads as grad), by the system."""
    if meegqc_type == "eeg":
        return "EEG"
    found = _coil_types().get(int(coil_type)) if coil_type is not None else None
    if found is not None:
        return found
    if meegqc_type == "grad":
        return "MEGGRADAXIAL" if is_axial(system) else "MEGGRADPLANAR"
    return "MEGMAG" if meegqc_type == "mag" else "MEGOTHER"


def _flags(metrics, metric: str, section: str, names: List[str], types: List[str]) -> List[str]:
    block = metrics.get(metric) if isinstance(metrics, dict) else None
    block = block.get(section) if isinstance(block, dict) else None
    out = []
    for name, ch_type in zip(names, types):
        content = block.get(ch_type) if isinstance(block, dict) else None
        if not isinstance(content, dict):
            out.append(NA)
            continue
        details = content.get("details") or {}
        if name in (details.get("noisy_ch") or {}):
            out.append("noisy")
        elif name in (details.get("flat_ch") or {}):
            out.append("flat")
        else:
            out.append("normal")
    return out


def channels(files: Mapping[str, Found]) -> Optional[Tuple[pd.DataFrame, dict]]:
    """The channels file of a recording (its MEEGqc files by desc) and its
    sidecar; None without a channel table."""
    sensors = files.get("Sensors")
    if sensors is None:
        return None
    table = _columns(sensors, ("Name", "Type", "System"))
    names, types = list(table["Name"]), list(table.get("Type", [""] * len(table)))
    systems = list(table.get("System", [""] * len(table)))
    coils = {}
    if files.get("RawInfo") is not None:
        info = read(files["RawInfo"])
        coils = {ch["ch_name"]: int(ch["coil_type"]) for ch in info["chs"]}
    bids_types = [bids_channel_type(t, s, coils.get(n)) for n, t, s in zip(names, types, systems)]
    out = {"name": names, "type": bids_types, "units": [UNITS[t] for t in bids_types],
           "status": [NA] * len(names), "status_description": [NA] * len(names)}
    used = [sensors]
    metrics = read(files["SimpleMetrics"]) if files.get("SimpleMetrics") is not None else {}
    for desc, key, columns in _PER_CHANNEL[:2]:
        values = _by_name(files.get(desc), key, columns)
        used.append(files.get(desc) if values else None)
        for column, name in columns.items():
            out[name] = [_text(values.get(n, {}).get(column)) for n in names]
    for column, metric, section in _FLAG_SOURCES:
        out[column] = _flags(metrics, metric, section, names, types)
    for desc, key, columns in _PER_CHANNEL[2:]:
        values = _by_name(files.get(desc), key, columns)
        used.append(files.get(desc) if values else None)
        for column, name in columns.items():
            out[name] = [_text(values.get(n, {}).get(column)) for n in names]
    used.append(files.get("SimpleMetrics"))
    df = pd.DataFrame(out, columns=list(CHANNEL_COLUMNS))
    sidecar = {"Description": "The channels MEEGqc analyzed, with their quality measures over the whole "
                              f"recording, one value per channel, from its tables {_made_from(used)}.",
               **_described("bids_channels", CHANNEL_COLUMNS)}
    for column, _metric, _section in _FLAG_SOURCES:
        sidecar[column]["Levels"] = dict(FLAGS)
    return df, sidecar


# --------------------------------------------------------------------------- #
# The events
# --------------------------------------------------------------------------- #
EVENT_COLUMNS = ("onset", "duration", "trial_type", "signal_source", "reference_channel", "peak_time", "zscore")


def _first(df: pd.DataFrame, column: str) -> str:
    if column not in df or not len(df):
        return ""
    return str(df[column].iloc[0])


def _eye_kind(files: Mapping[str, Found], source: str) -> str:
    """``blink``, or ``saccade`` when a plugin's EOG reference is its
    eye-movement component (its components table says what each was used
    for)."""
    for metric in ("ECG", "EOG"):
        found = files.get(f"{metric}components{source}")
        if found is None:
            continue
        rows = _columns(found, ("class", "used_for"))
        for row in rows.to_dict("records"):
            if "EOG" in str(row.get("used_for", "")) and row.get("class") == "saccade":
                return "saccade"
    return "blink"


def _reference_events(files: Mapping[str, Found], metric: str, start: float) -> Tuple[List[dict], Optional[Found]]:
    """The events of the recording's own ``metric`` reference (its main
    table: the one its metric used)."""
    found = files.get(f"{metric}channel")
    if found is None:
        return [], None
    df = _columns(found, ("event_indexes", "fs", "signal_source", "carries_blinks"))
    if no_blink_events(metric, df):
        return [], None  # no EOG channel carries blinks: its peaks are shown for inspection only
    fs = _number(_first(df, "fs"))
    if not np.isfinite(fs) or fs <= 0 or "event_indexes" not in df:
        return [], None
    return _event_rows(files, metric, df, header(found)[0], start, fs), found


def _event_rows(files: Mapping[str, Found], metric: str, df: pd.DataFrame, signal: str, start: float,
                fs: float) -> List[dict]:
    """The rows of a reference table's events (``df``: its columns as text, ``signal``: its first column's name)."""
    source = _first(df, "signal_source")
    kind = "heartbeat" if metric == "ECG" else ("blink" if source in ("recorded", "") else _eye_kind(files, source))
    rows = []
    for index in _numbers(df["event_indexes"]):
        if np.isfinite(index):
            rows.append({"onset": start + int(index) / fs, "duration": 0.0, "trial_type": kind,
                         "signal_source": source or NA, "reference_channel": signal})
    return rows


def muscle_spans(times: np.ndarray, scores: np.ndarray, threshold: float,
                 min_length_good: float) -> Tuple[np.ndarray, np.ndarray]:
    """``(first, stop)`` sample indexes of the spans where ``scores`` exceed
    ``threshold``, artifact-free gaps shorter than ``min_length_good`` (s)
    joined (MNE's ``annotate_muscle_zscore``)."""
    from scipy.ndimage import label

    mask = np.asarray(scores > threshold, dtype=bool)
    if len(times) > 1:
        sfreq = 1.0 / float(np.median(np.diff(times)))
        components, count = label(~mask)
        sizes = np.bincount(components.ravel())
        short = np.flatnonzero(sizes < min_length_good * sfreq)
        short = short[short > 0]
        mask[np.isin(components, short)] = True
    edges = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)


def _muscle_events(files: Mapping[str, Found], start: float, computed: Computed) -> Tuple[List[dict], Optional[Found]]:
    found = files.get("Muscle")
    if found is None or computed.muscle_threshold is None:
        return [], None
    df = _columns(found, ("data_times", "scores_muscle", "high_scores_muscle_times", "high_scores_muscle"))
    if not {"data_times", "scores_muscle", "high_scores_muscle_times"} <= set(df.columns) or not len(df):
        return [], None
    times, scores = _numbers(df["data_times"]), _numbers(df["scores_muscle"])
    zscores = df["high_scores_muscle"] if "high_scores_muscle" in df else pd.Series([""] * len(df))
    peaks = [(t, z) for t, z in zip(df["high_scores_muscle_times"], zscores) if t not in ("", NA)]
    first, stop = muscle_spans(times, scores, computed.muscle_threshold, computed.muscle_min_length_good)
    rows = []
    for peak, zscore in peaks:
        at = int(np.clip(np.searchsorted(times, float(peak)), 0, len(times) - 1))
        span = np.flatnonzero((first <= at) & (stop > at))
        lo, hi = (first[span[0]], stop[span[0]]) if span.size else (at, at)
        end = times[min(hi, len(times) - 1)]
        # To the nanosecond: the difference of two times carries float noise
        # (0.09599999999999653 s for 96 samples at 1 kHz).
        rows.append({"onset": start + float(times[lo]), "duration": round(float(end - times[lo]), 9),
                     "trial_type": "BAD_muscle", "signal_source": NA, "reference_channel": NA,
                     "peak_time": start + float(peak), "zscore": _text(zscore)})
    return rows, found


def events(files: Mapping[str, Found], start: float,
           computed: Computed) -> Optional[Tuple[pd.DataFrame, dict]]:
    """The events file of a recording and its sidecar; None when its tables
    hold no event."""
    rows, used = [], []
    for part in (_reference_events(files, "ECG", start), _reference_events(files, "EOG", start),
                 _muscle_events(files, start, computed)):
        rows += part[0]
        used.append(part[1])
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=list(EVENT_COLUMNS)).sort_values("onset", kind="stable", ignore_index=True)
    sidecar = {"Description": "Heartbeats, blinks and muscle bursts MEEGqc detected, from its tables "
                              f"{_made_from(used)}; times from the recording's first sample.",
               **_described("bids_events", EVENT_COLUMNS)}
    sidecar["trial_type"]["Levels"] = {t: TRIAL_TYPES[t] for t in TRIAL_TYPES if t in set(df["trial_type"])}
    for column in ("onset", "duration", "peak_time"):
        sidecar[column]["Units"] = "s"
    levels = sidecar["trial_type"]["Levels"]
    if "BAD_muscle" in levels:
        ch_type = _first(_columns(files["Muscle"], ("ch_type",)), "ch_type")
        if ch_type:
            levels["BAD_muscle"] += f" Z-scores of the {ch_type} channels."
    return df, sidecar


# --------------------------------------------------------------------------- #
# A plugin's synthetic ECG and EOG
# --------------------------------------------------------------------------- #
def _signal_pieces(signals: List[Tuple[str, Found, str]]) -> Iterator[pd.DataFrame]:
    """A physio file's rows in pieces of :data:`PIECE_ROWS` (``signals``:
    each column's name, reference table and signal column, the tables of
    one length), each sample as the text its table holds."""
    with ExitStack() as stack:
        readers = [stack.enter_context(read_pieces(found, [signal], PIECE_ROWS)) for _name, found, signal in signals]
        for parts in zip(*readers):
            yield pd.DataFrame({name: [_text(v) for v in part[signal]] for (name, _found, signal), part in
                                zip(signals, parts)})


def physio(files: Mapping[str, Found], start: float) -> Dict[str, Tuple[Iterator[pd.DataFrame], dict]]:
    """Each plugin's physio file and sidecar, by the plugin's name: its
    synthetic ECG and EOG signals (its reference tables, ``desc-ECGchannel<plugin>``
    and ``desc-EOGchannel<plugin>``), sample by sample. The two share the
    recording's sampling, so they are one file; a ``ValueError`` when they
    do not. The file's rows come in pieces read from the tables as it is
    written (:func:`meg_qc.outputs.files.bids_table_bytes`), never held
    whole as text: a 20-minute recording's are 1.2 million."""
    by_source: Dict[str, Dict[str, Found]] = {}
    for desc, found in files.items():
        if found.kind in ("ecg_reference", "eog_reference") and found.param("source"):
            by_source.setdefault(found.param("source"), {})["ECG" if found.kind == "ecg_reference" else "EOG"] = found
    out = {}
    for source, tables in sorted(by_source.items()):
        signals, lengths, rates, used = [], set(), set(), []
        for metric, name in PHYSIO_COLUMNS:
            found = tables.get(metric)
            if found is None:
                continue
            fs = _columns(found, ("fs",))  # its rate (in the first row) and its rows, not the signal's text
            signals.append((name, found, header(found)[0]))
            lengths.add(len(fs))
            rates.add(_number(_first(fs, "fs")))
            used.append(found)
        if len(rates) != 1 or len(lengths) != 1:
            raise ValueError(f"the {source} references of one recording differ in sampling or length, so they "
                             "make no single physio file")
        rate = rates.pop()
        names = [name for name, _found, _signal in signals]
        sidecar = {"Description": f"The synthetic ECG and EOG signals the plugin {source} made, from MEEGqc's "
                                  f"tables {_made_from(used)}, sample by sample from the analyzed signal's start.",
                   "SamplingFrequency": rate, "StartTime": start, "Columns": names, "PhysioType": "generic",
                   **_described("bids_physio", names)}
        out[source] = (_signal_pieces(signals), sidecar)
    return out


# --------------------------------------------------------------------------- #
# The head motion
# --------------------------------------------------------------------------- #
def _quaternions(rotvec_deg: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(rotvec_deg, degrees=True).as_quat()


def rotation_vectors(quaternions: np.ndarray) -> np.ndarray:
    """Quaternions (x, y, z, w) as the MEEGqc table's rotation vectors (degrees)."""
    from scipy.spatial.transform import Rotation

    return Rotation.from_quat(quaternions).as_rotvec(degrees=True)


def motion(files: Mapping[str, Found], recording, start: float):
    """The motion files of a recording: ``(motion table, its sidecar,
    channels table, its sidecar)``; None without head motion."""
    found = files.get("HeadMotion")
    task = recording.entity("task")
    if found is None:
        return None
    df = _columns(found, ("t", "x", "y", "z", "rot_x", "rot_y", "rot_z", "origin_x", "origin_y", "origin_z", "source"))
    if not len(df):
        return None
    times = _numbers(df["t"])
    quats = _quaternions(np.column_stack([_numbers(df[c]) for c in ("rot_x", "rot_y", "rot_z")]))
    data = {}
    for name, _component, _kind, _frame, column in MOTION_CHANNELS:
        if name == "latency":
            data[name] = start + times
        elif column is None:
            data[name] = quats[:, ("head_quat_x", "head_quat_y", "head_quat_z", "head_quat_w").index(name)]
        else:
            data[name] = [_text(v) for v in df[column]]
    table = pd.DataFrame(data, columns=[c[0] for c in MOTION_CHANNELS])
    rate = round(1.0 / float(np.median(np.diff(times))), 6) if len(times) > 1 else 1.0
    effective = (len(times) - 1) / float(times[-1] - times[0]) if len(times) > 1 and times[-1] > times[0] else NA
    counts = {}
    for _name, _component, kind, _frame, _column in MOTION_CHANNELS:
        counts[kind] = counts.get(kind, 0) + 1
    source = _first(df, "source")
    sidecar = {"Description": "The head's position and orientation once per second, from MEEGqc's head motion "
                              f"table {_made_from([found])} beside the recording's other results, which also "
                              "holds the displacement and the framewise displacement.",
               "TaskName": task, "SamplingFrequency": rate, "SamplingFrequencyEffective": effective,
               "TrackingSystemName": f"continuous head localization ({source})" if source else
                                     "continuous head localization",
               "TrackedPointsCount": 1, "MotionChannelCount": len(MOTION_CHANNELS),
               **{f"{kind}ChannelCount": n for kind, n in counts.items()},
               "MissingValues": NA}
    channels_table = pd.DataFrame(
        [{"name": name, "component": component, "type": kind, "tracked_point": TRACKED_POINT if kind != "LATENCY" else NA,
          "units": _MOTION_UNITS[kind], "reference_frame": frame, "description": COLUMNS["bids_motion"][name]}
         for name, component, kind, frame, _column in MOTION_CHANNELS],
        columns=list(COLUMNS["bids_motion_channels"]))
    channels_sidecar = {"Description": "The channels of the motion file beside it, in its column order.",
                        **_described("bids_motion_channels", COLUMNS["bids_motion_channels"])}
    channels_sidecar["reference_frame"]["Levels"] = {frame: dict(text) for frame, text in REFERENCE_FRAMES.items()}
    return table, sidecar, channels_table, channels_sidecar


def head_motion_of(found_motion: Found, start: float = 0.0) -> pd.DataFrame:
    """A motion file read back as the MEEGqc head motion table's columns:
    ``t`` (its latency less ``start``, the analyzed signal's start in the
    recording), ``x``, ``y``, ``z``, ``rot_x``, ``rot_y``, ``rot_z`` (from the
    quaternions) and ``origin_x``, ``origin_y``, ``origin_z``: the round trip
    of :func:`motion`."""
    df = read(found_motion)
    rot = rotation_vectors(df[["head_quat_x", "head_quat_y", "head_quat_z", "head_quat_w"]].to_numpy())
    return pd.DataFrame({"t": df["latency"] - start, "x": df["head_x"], "y": df["head_y"], "z": df["head_z"],
                         "rot_x": rot[:, 0], "rot_y": rot[:, 1], "rot_z": rot[:, 2],
                         "origin_x": df["origin_x"], "origin_y": df["origin_y"], "origin_z": df["origin_z"]})


# --------------------------------------------------------------------------- #
# Writing
# --------------------------------------------------------------------------- #
def _sfreq(files: Mapping[str, Found]) -> Optional[float]:
    if files.get("RawInfo") is None:
        return None
    return float(read(files["RawInfo"])["sfreq"])


def write_files(analysis: Analysis, founds: Iterable[Found], computed: Computed,
                log=print) -> List[Path]:
    """Write the BIDS-defined files of the recording whose MEEGqc files
    ``founds`` are (those its calculation has just written, its summaries
    included) where the analysis's layout defines them; none in a layout
    without them. A file the recording has nothing for is removed when an
    earlier one is there; a part that fails is said and the others are
    written. Returns the files written."""
    from meg_qc.summaries import record_of

    if not defined(analysis):
        return []
    record = record_of(founds)
    files, recording = record.files, record.recording
    if recording.entity("task") is None:
        log(f"___MEGqc___: {recording.stem} has no task, which every BIDS rule of the channels, events, physio "
            "and motion files requires: none is written (its MEEGqc tables are).")
        return []
    sfreq = _sfreq(files)
    start = analyzed_start(sfreq, computed) if sfreq else 0.0
    say_without_digitization(files, recording, log)
    planned: List[Tuple[str, dict, object]] = []
    parts = (
        ("channels", lambda: channels(files), ("bids_channels", "bids_channels_sidecar")),
        ("events", lambda: events(files, start, computed), ("bids_events", "bids_events_sidecar")),
        ("motion", lambda: motion(files, recording, start),
         ("bids_motion", "bids_motion_sidecar", "bids_motion_channels", "bids_motion_channels_sidecar")),
        ("coordinate system", lambda: coordsystem(files, recording), ("bids_coordsystem",)),
        ("head shape", lambda: headshape(files, recording), ("bids_headshape",)),
    )
    gone: List[str] = []
    for what, build, kinds in parts:
        try:
            made = build()
        except Exception as exc:
            log(f"___MEGqc___: The BIDS {what} file of {recording.stem} could not be made "
                f"({type(exc).__name__}: {exc}).")
            continue
        if made is None:
            gone += kinds
            continue
        planned += [(kind, {}, content) for kind, content in zip(kinds, made)]
    try:
        for source, made in physio(files, start).items():
            planned += [(kind, {"source": source}, content)
                        for kind, content in zip(("bids_physio", "bids_physio_sidecar"), made)]
    except Exception as exc:
        log(f"___MEGqc___: The BIDS physio file of {recording.stem} could not be made ({type(exc).__name__}: {exc}).")
    written = []
    for kind, params, content in planned:
        try:
            written.append(write(analysis, kind, content, recording=recording, **params))
        except (NotInLayout, ValueError, KeyError) as exc:
            log(f"___MEGqc___: The BIDS file {kind} of {recording.stem} is not written: {exc}.")
    for kind in gone:
        try:
            Path(path_for(analysis, kind, recording)).unlink(missing_ok=True)
        except (NotInLayout, ValueError):
            pass
    return written


def write_for(analysis: Analysis, stems: Iterable[str], computed: Computed, log=print) -> List[Path]:
    """:func:`write_files` for the recordings named ``stems`` (their names),
    from what the analysis folder holds of them: at a run's end, for the
    recordings whose summaries were written there."""
    stems = set(stems)
    if not defined(analysis) or not stems:
        return []
    by_recording: Dict[object, List[Found]] = {}
    for found in scan(analysis).found:
        if found.kind in K.IN_RECORDING_FOLDER and found.recording is not None and found.recording.stem in stems:
            by_recording.setdefault(found.recording, []).append(found)
    written = []
    for founds in by_recording.values():
        written += write_files(analysis, founds, computed, log=log)
    return written
