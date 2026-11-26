"""The summaries of MEEGqc's results: what the reports derive from each
recording and from each dataset, computed by ONE definition and stored by the
calculation (roadmap 2.3, MEEGQC_NEXT_ROUND_PLAN section 13).

A recording's summaries are written by the recording's worker right after its
metrics, from the metric files it has just written:

* ``desc-ChannelSummary`` (:data:`COLUMNS`): one row per channel, what the
  reports draw per channel (STD and PtP over epochs, line noise, ECG and EOG
  correlation, how often a channel's epochs were flagged);
* ``desc-EpochSummary``: one row per channel type and epoch, the quantiles
  over channels the epoch profiles draw and how many channels each epoch
  flagged;
* ``desc-MuscleProfile``: one row per second, the highest muscle z-score in
  that second, so recordings at different sampling rates line up by time;
* ``desc-PSDProfile``: one row per channel type and frequency, the quantiles
  over channels the PSD profiles draw;
* ``desc-Summary`` (JSON, :data:`SUMMARY_KEYS`): the recording's scalars, with
  the MEEGqc version and the settings that computed it, and for each channel
  type the metrics with values of it.

A dataset's summaries, one set per modality at the top of the results folder,
are built from its recordings' summaries (and their STD and PtP tables for
the matrices) at the end of every calculation run, again whenever they are
stale (:func:`dataset_stale`): ``desc-DatasetRecordings``,
``desc-DatasetChannels``, ``desc-DatasetMuscleProfile``,
``[task-<task>_]desc-Dataset{STDs,PtPsManual}`` and the index
``desc-DatasetSummaryIndex``. :func:`summarize` does both for an analysis
folder; the command ``meegqc-summarize`` runs it on outputs written by
earlier versions, without computing a metric again.

Every number is computed here, by the functions the dataset reports used to
hold: the same operations in the same order, so a summary equals what a
report computed from the metric files. The dataset QA, dataset QC and
multi-dataset reports read the summaries (:func:`read_dataset`, the
recordings' where a figure draws each recording's values) and compute
nothing from the metric tables; :func:`prepare` first makes what is missing
or of another form (:data:`SUMMARY_FORMAT`), for outputs of earlier
versions. Amplitudes are
in the units the dataset reports draw (:func:`amplitude_scale_unit`: fT for
magnetometers, fT/cm for gradiometers, µV for EEG), named in each table's
``units`` column; like the dataset reports, :func:`amplitude_values` scales
every gradiometer as a planar one, axial (CTF) ones too (reported in the
plan, 2.3a: fixing it there fixes both).

Qt-free; reads and writes only through :mod:`meg_qc.outputs`.
"""
from __future__ import annotations

import contextlib
import hashlib
import math
import re
import warnings
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from statistics import mean
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import meg_qc
from meg_qc.outputs import (
    Analysis, Found, Inventory, Recording, listed_as, newest_first, read, scan, select, write, write_beside,
)
from meg_qc.outputs.kinds import IN_RECORDING_FOLDER, MODALITIES, fill
from meg_qc.outputs.kinds import kind as output_kind
from meg_qc.outputs.names import recording_from_raw
from meg_qc.plotting.reference_sources import (
    first_row, format_plugin_references, plugin_references_in, remember_label, source_key,
)

#: The channel types the reports summarize, in the order they list them.
CH_TYPES = ("mag", "grad", "eeg")
#: The channel types of each modality's recordings (a MEG recording's EEG
#: channels are not summarized, nor an EEG recording's MEG channels).
TYPES_OF = {"meg": ("mag", "grad"), "eeg": ("eeg",)}


# --------------------------------------------------------------------------- #
# Units
# --------------------------------------------------------------------------- #
def amplitude_scale_unit(ch_type, system=None):
    """Return ``(scale, unit_label)`` to convert SI amplitudes to display units.

    Used to keep units identical across every figure / report:

    - Magnetometers: Tesla -> femtotesla (fT), x1e15.
    - Gradiometers: planar (Neuromag / Elekta / MEGIN, stored in T/m) -> fT/cm,
      x1e13; axial (CTF / 4D-BTi / KIT, stored in T) -> fT, x1e15.
    - EEG / ECG / EOG: Volts -> microvolts (uV), x1e6.

    ``system`` is the acquisition system string (e.g. from ``get_meg_system``)
    used only to pick planar vs axial gradiometer convention.
    """
    t = str(ch_type or '').lower()
    sys = str(system or '').upper()
    if t == 'mag':
        return 1e15, 'fT'
    if t == 'grad':
        axial = any(s in sys for s in ('CTF', '4D', 'BTI', 'MAGNES', 'KIT', 'YOKOGAWA', 'RICOH'))
        if axial:
            return 1e15, 'fT'
        return 1e13, 'fT/cm'
    if t in ('eeg', 'ecg', 'eog'):
        return 1e6, 'µV'
    return 1.0, 'a.u.'


# --------------------------------------------------------------------------- #
# A recording's files
# --------------------------------------------------------------------------- #
@dataclass
class RunMeta:
    run_key: str
    subject: str = "n/a"
    session: str = "n/a"
    task: str = "n/a"
    run: str = "n/a"
    condition: str = "n/a"
    acquisition: str = "n/a"
    recording: str = "n/a"
    processing: str = "n/a"
    bids_suffix: str = "n/a"  # BIDS modality suffix: "meg" or "eeg", from the recording's name


@dataclass
class RunRecord:
    meta: RunMeta
    #: The recording's tables (:class:`meg_qc.outputs.Found`), by today's desc
    #: ("STDs", "NoisyEpochsOnSTDBaseMag", "ECGchannelmegnet").
    found: Dict[str, Found] = field(default_factory=dict)
    #: Every file of the recording's results folder by today's desc: the
    #: tables and the JSON files (SimpleMetrics, EventSummary, Summary).
    files: Dict[str, Found] = field(default_factory=dict)
    #: The recording, as its outputs are named.
    recording: Optional[Recording] = None


def run_meta(recording: Recording) -> RunMeta:
    """What the report says about a recording, from the entities of its name."""
    def entity(key: str) -> str:
        return recording.entity(key) or "n/a"

    condition = recording.entity("acq") or recording.entity("proc") or recording.entity("recording") or "n/a"
    return RunMeta(
        run_key=recording.stem,
        subject=entity("sub"),
        session=entity("ses"),
        task=entity("task"),
        run=entity("run"),
        condition=condition,
        acquisition=entity("acq"),
        recording=entity("recording"),
        processing=entity("proc"),
        bids_suffix=recording.modality,
    )


def record_key(recording: Recording) -> str:
    """``<run key>_<modality>``: what a recording's record is keyed and
    ordered by (a MEG and an EEG recording with the same entities stay apart)."""
    return f"{recording.stem}_{recording.modality}"


def _add_to_records(records: Dict[str, RunRecord], found: Found) -> None:
    k = output_kind(found.kind)
    if found.kind not in IN_RECORDING_FOLDER or found.recording is None:
        return
    recording = found.recording
    key = record_key(recording)
    if key not in records:
        records[key] = RunRecord(meta=run_meta(recording), recording=recording)
    desc = fill(k.desc, dict(found.params))
    records[key].files[desc] = found
    if k.form == "table":
        records[key].found[desc] = found


def run_records(inventory: Inventory) -> Dict[str, RunRecord]:
    """Every recording the analysis holds tables of, with its tables by desc,
    keyed ``<run key>_<modality>`` (a MEG and an EEG recording with the same
    entities stay apart and go to their own modality's accumulators).

    From the inventory (:func:`meg_qc.outputs.scan`): a table is taken only
    when it is named as a recording's calculation output in its folder (a
    table at the top of ``calculation/`` is none), under today's desc in
    every form released versions wrote, and of two copies of one table the
    newest (the scan's rule; the report used to keep the newest too).
    """
    records: Dict[str, RunRecord] = {}
    for found in inventory.found:
        _add_to_records(records, found)
    return {key: record for key, record in records.items() if record.found}


def record_of(founds: Iterable[Found]) -> RunRecord:
    """The record of ONE recording from its files (those a worker has just
    written, :func:`meg_qc.outputs.found_for`)."""
    records: Dict[str, RunRecord] = {}
    for found in founds:
        _add_to_records(records, found)
    if len(records) != 1:
        raise ValueError(f"the files given are of {len(records)} recordings, not of one")
    return next(iter(records.values()))


def read_table(found: Found) -> Optional[pd.DataFrame]:
    """Read TSV robustly for heterogeneous derivatives.

    We intentionally load everything as strings and convert per-column later.
    This avoids mixed-type parser instability on large datasets and keeps
    parsing behavior deterministic across modules.
    """
    try:
        df = read(found, dtype=str)
        # Drop stale index column from old derivatives saved with index=True
        df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed:")], errors="ignore")
        return df
    except Exception:
        return None


def epoch_column_order(name: str) -> Tuple[int, str]:
    tail = name.rsplit("_", 1)[-1]
    if tail.isdigit():
        return int(tail), name
    return 10**9, name


def finite_values(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    return arr[np.isfinite(arr)]


def finite_or_nan(value: float) -> float:
    return float(value) if np.isfinite(value) else float("nan")


def nan_quantile(values, q, axis: int = 0) -> np.ndarray:
    """``np.nanquantile(values, q, axis=axis)``, the same numbers bit for bit,
    without numpy's loop over every one-dimensional slice.

    numpy computes a quantile that skips NaN slice by slice in Python
    (``apply_along_axis``): 240,000 slices for the heatmaps of one long
    recording, most of a dataset summary's time. This takes numpy's linear
    method as it is, every operation in its order: per slice the ``n``
    numbers sorted, the index ``(n - 1) * q``, its floor and the next index
    (both the last number at or above ``n - 1``), the weight ``index -
    floor``, and numpy's interpolation ``a + (b - a) * w``, ``b - (b - a) *
    (1 - w)`` from a weight of 0.5. A slice without a number gives NaN
    (its values are NaN; numpy warns too). numpy orders +0.0 and -0.0 as it
    happens to, so an array holding a -0.0 is left to numpy."""
    arr = np.moveaxis(np.asarray(values, dtype=float), axis, 0)
    flat = arr.reshape(arr.shape[0], -1)
    if np.any(np.signbit(flat) & (flat == 0)):
        return np.nanquantile(values, q, axis=axis)
    qs = np.asarray(q, dtype=float)
    ordered = np.sort(flat, axis=0)  # NaN last
    n = np.count_nonzero(~np.isnan(flat), axis=0)
    index = (n - 1) * qs.reshape(-1, 1)
    previous = np.floor(index)
    following = previous + 1
    above = index >= (n - 1)
    previous[above] = -1
    following[above] = -1
    below = index < 0
    previous[below] = 0
    following[below] = 0
    weight = index - previous
    last = np.maximum(n - 1, 0)
    columns = np.arange(flat.shape[1])
    a = ordered[np.where(previous < 0, last, previous).astype(np.intp), columns]
    b = ordered[np.where(following < 0, last, following).astype(np.intp), columns]
    with np.errstate(invalid="ignore"):  # inf - inf: NaN, as numpy's
        difference = b - a
        out = a + difference * weight
        upper = weight >= 0.5
        out[upper] = (b - difference * (1 - weight))[upper]
    return out.reshape(qs.shape + arr.shape[1:])


def robust_normalize(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return np.full(arr.shape, np.nan, dtype=float)
    core = arr[finite]
    center = float(np.nanmedian(core))
    q25, q75 = np.nanquantile(core, [0.25, 0.75])
    scale = float(q75 - q25)
    if (not np.isfinite(scale)) or scale <= np.finfo(float).eps:
        std = float(np.nanstd(core))
        scale = std if std > np.finfo(float).eps else 1.0
    out = np.full(arr.shape, np.nan, dtype=float)
    out[finite] = (arr[finite] - center) / scale
    return out


def channels_of_type(df: pd.DataFrame, ch_type: str) -> pd.DataFrame:
    if "Type" not in df.columns:
        return pd.DataFrame()
    ch_series = df["Type"].astype(str).str.lower()
    return df.loc[ch_series == ch_type].copy()


def find_column(df: pd.DataFrame, candidates: Iterable[str]) -> Optional[str]:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def channel_names(df_ch: pd.DataFrame, ch_type: str) -> List[str]:
    """The channel name of each row of one channel type's part of a table
    (``<type>_<row>`` when the table names no channels)."""
    name_col = find_column(df_ch, ["Name", "name", "Channel", "channel"])
    if name_col is not None:
        return df_ch[name_col].fillna("").astype(str).tolist()
    return [f"{ch_type}_{idx}" for idx in range(len(df_ch))]


@dataclass
class SensorLayout:
    x: np.ndarray
    y: np.ndarray
    names: List[str]
    z: Optional[np.ndarray] = None
    #: The lobe of each channel, as the table names it (None when it names none).
    lobes: Optional[List[str]] = None


@dataclass
class TopomapPayload:
    layout: SensorLayout
    values: np.ndarray
    # How many recordings each channel's value is the mean of (None when the
    # payload is not an average over recordings). A channel missing from some
    # recordings shows the mean of those that have it, and the figures say so.
    recordings: Optional[np.ndarray] = None


def sensor_layout(df: Optional[pd.DataFrame]) -> Dict[str, SensorLayout]:
    """Per channel type, where each channel of a table is (and its name and lobe)."""
    if df is None:
        return {}

    x_col = find_column(df, ["Sensor_location_0", "sensor_location_0", "loc_x", "x"])
    y_col = find_column(df, ["Sensor_location_1", "sensor_location_1", "loc_y", "y"])
    z_col = find_column(df, ["Sensor_location_2", "sensor_location_2", "loc_z", "z"])
    if x_col is None or y_col is None:
        return {}
    lobe_col = find_column(df, ["Lobe"])

    out: Dict[str, SensorLayout] = {}
    for ch_type in CH_TYPES:
        df_ch = channels_of_type(df, ch_type)
        if df_ch.empty:
            continue
        x = pd.to_numeric(df_ch[x_col], errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(df_ch[y_col], errors="coerce").to_numpy(dtype=float)
        z = pd.to_numeric(df_ch[z_col], errors="coerce").to_numpy(dtype=float) if z_col is not None else None
        lobes = df_ch[lobe_col].fillna("").astype(str).tolist() if lobe_col is not None else None
        out[ch_type] = SensorLayout(x=x, y=y, names=channel_names(df_ch, ch_type), z=z, lobes=lobes)
    return out


def epoch_matrix(
    df: Optional[pd.DataFrame], epoch_prefix: str, overall_column: str,
) -> Tuple[Dict[str, np.ndarray], Dict[str, List[str]]]:
    """Per channel type, the channels x epochs matrix of an STD or PtP table
    and the channel of each of its rows."""
    if df is None:
        return {}, {}

    epoch_cols = sorted([c for c in df.columns if c.startswith(epoch_prefix)], key=epoch_column_order)
    out: Dict[str, np.ndarray] = {}
    names: Dict[str, List[str]] = {}

    for ch_type in CH_TYPES:
        df_ch = channels_of_type(df, ch_type)
        if df_ch.empty:
            continue

        if epoch_cols:
            matrix = df_ch[epoch_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        elif overall_column in df_ch.columns:
            matrix = (
                df_ch[[overall_column]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
            )
        else:
            continue

        if matrix.size > 0:
            out[ch_type] = matrix
            names[ch_type] = channel_names(df_ch, ch_type)

    return out, names


def psd_matrix(
    df: Optional[pd.DataFrame],
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], Dict[str, List[str]]]:
    """Per channel type, the frequencies and the channels x frequencies PSD
    of a PSDs table, and the channel of each row."""
    if df is None:
        return {}, {}

    freq_cols = []
    for col in df.columns:
        if col.startswith("PSD_Hz_"):
            try:
                freq = float(col.replace("PSD_Hz_", ""))
                freq_cols.append((freq, col))
            except ValueError:
                continue
    if not freq_cols:
        return {}, {}

    freq_cols.sort(key=lambda x: x[0])
    freqs = np.asarray([fc[0] for fc in freq_cols], dtype=float)
    col_names = [fc[1] for fc in freq_cols]

    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    names: Dict[str, List[str]] = {}
    for ch_type in CH_TYPES:
        df_ch = channels_of_type(df, ch_type)
        if df_ch.empty:
            continue
        matrix = df_ch[col_names].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        if matrix.size > 0:
            out[ch_type] = (freqs, matrix)
            names[ch_type] = channel_names(df_ch, ch_type)
    return out, names


def correlation_values(
    df: Optional[pd.DataFrame], metric: str,
) -> Tuple[Dict[str, np.ndarray], Dict[str, List[str]]]:
    """Per channel type, each channel's absolute ECG or EOG correlation (or
    similarity score), and the channel of each value."""
    if df is None:
        return {}, {}

    metric = metric.lower()
    col = find_column(df, [f"{metric}_corr_coeff", f"{metric}_similarity_score"])
    if col is None:
        return {}, {}

    out: Dict[str, np.ndarray] = {}
    names: Dict[str, List[str]] = {}
    for ch_type in CH_TYPES:
        df_ch = channels_of_type(df, ch_type)
        if df_ch.empty:
            continue
        vals = pd.to_numeric(df_ch[col], errors="coerce").to_numpy(dtype=float)
        out[ch_type] = np.abs(vals)
        names[ch_type] = channel_names(df_ch, ch_type)
    return out, names


def muscle_channel_type(value: str) -> Optional[str]:
    value = str(value).lower()
    if "grad" in value:
        return "grad"
    if "eeg" in value or "ecog" in value or "seeg" in value or "ieeg" in value:
        return "eeg"
    if "mag" in value:
        return "mag"
    return None


def _muscle_type(df: pd.DataFrame, recording: Optional[Recording]) -> str:
    ch_type = None
    if "ch_type" in df.columns:
        ch_non_na = df["ch_type"].dropna()
        if not ch_non_na.empty:
            ch_type = muscle_channel_type(str(ch_non_na.iloc[0]))
    if ch_type is None:
        # The recording's modality (its name's suffix, never a folder's):
        # EEG, else magnetometers for MEG data.
        ch_type = "eeg" if recording is not None and recording.modality == "eeg" else "mag"
    return ch_type


def muscle_scores(df: Optional[pd.DataFrame], recording: Optional[Recording]) -> Dict[str, np.ndarray]:
    """The muscle z-scores of a Muscle table (its finite ones, in order),
    under the channel type they were computed on."""
    if df is None or "scores_muscle" not in df.columns:
        return {}

    scores = pd.to_numeric(df["scores_muscle"], errors="coerce").to_numpy(dtype=float)
    scores = finite_values(scores)
    if not scores.size:
        return {}
    return {_muscle_type(df, recording): scores}


@dataclass(frozen=True)
class MuscleSeconds:
    """A recording's muscle z-scores, one value per second."""

    #: The channel type the scores were computed on.
    ch_type: str
    #: The second the first value is of (the scores' time 0 is the start of
    #: the analyzed signal, so 0).
    first: int
    #: The highest finite z-score in each second (NaN for a second with none).
    maxima: np.ndarray
    #: Seconds of signal the scores cover (samples times the sampling interval).
    duration: float


def muscle_per_second(df: Optional[pd.DataFrame], recording: Optional[Recording]) -> Optional[MuscleSeconds]:
    """The highest muscle z-score in each second of a Muscle table: the
    second of a sample is ``floor(data_times)``. None without times or scores."""
    if df is None or "scores_muscle" not in df.columns or "data_times" not in df.columns:
        return None
    times = pd.to_numeric(df["data_times"], errors="coerce").to_numpy(dtype=float)
    scores = pd.to_numeric(df["scores_muscle"], errors="coerce").to_numpy(dtype=float)
    timed = np.isfinite(times)
    if not np.any(timed):
        return None
    seconds = np.floor(times).astype(float)
    first = int(np.nanmin(seconds[timed]))
    last = int(np.nanmax(seconds[timed]))
    maxima = np.full(last - first + 1, np.nan, dtype=float)
    scored = timed & np.isfinite(scores)
    np.fmax.at(maxima, (seconds[scored] - first).astype(int), scores[scored])
    sample_times = times[timed]
    step = float(np.median(np.diff(sample_times))) if sample_times.size > 1 else float("nan")
    # To the microsecond: the product carries the sampling interval's rounding.
    duration = round(float(sample_times.size) * step, 6) if np.isfinite(step) else float("nan")
    return MuscleSeconds(_muscle_type(df, recording), first, maxima, duration)


@dataclass
class RecordingTables:
    """A recording's tables, read once: what the dataset reports and the
    summaries take from them."""

    std_data: Dict[str, np.ndarray] = field(default_factory=dict)
    ptp_data: Dict[str, np.ndarray] = field(default_factory=dict)
    # The channel of each row of std_data / ptp_data, per channel type.
    std_names: Dict[str, List[str]] = field(default_factory=dict)
    ptp_names: Dict[str, List[str]] = field(default_factory=dict)
    psd_data: Dict[str, Tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    ecg_raw_data: Dict[str, np.ndarray] = field(default_factory=dict)
    eog_raw_data: Dict[str, np.ndarray] = field(default_factory=dict)
    # The channel of each value of psd_data / ecg_raw_data / eog_raw_data.
    psd_names: Dict[str, List[str]] = field(default_factory=dict)
    ecg_names: Dict[str, List[str]] = field(default_factory=dict)
    eog_names: Dict[str, List[str]] = field(default_factory=dict)
    muscle_data: Dict[str, np.ndarray] = field(default_factory=dict)
    muscle_seconds: Optional[MuscleSeconds] = None
    ptp_desc: Optional[str] = None
    layout_cache: Dict[str, Dict[str, "SensorLayout"]] = field(default_factory=dict)


def read_recording_tables(record: RunRecord) -> RecordingTables:
    """Read a recording's STD, PtP, PSD, ECG, EOG and Muscle tables, each
    once, into the arrays the reports and the summaries compute from."""
    files = record.found
    tables = RecordingTables()

    if "STDs" in files:
        df = read_table(files["STDs"])
        tables.std_data, tables.std_names = epoch_matrix(df, "STD epoch_", "STD all")
        tables.layout_cache["STDs"] = sensor_layout(df)
    if "PtPsManual" in files:
        tables.ptp_desc = "PtPsManual"
        df = read_table(files["PtPsManual"])
        tables.ptp_data, tables.ptp_names = epoch_matrix(df, "PtP epoch_", "PtP all")
        tables.layout_cache["PtPsManual"] = sensor_layout(df)
    if "PSDs" in files:
        df = read_table(files["PSDs"])
        tables.psd_data, tables.psd_names = psd_matrix(df)
        tables.layout_cache["PSDs"] = sensor_layout(df)
    if "ECGs" in files:
        df = read_table(files["ECGs"])
        tables.ecg_raw_data, tables.ecg_names = correlation_values(df, "ecg")
        tables.layout_cache["ECGs"] = sensor_layout(df)
    if "EOGs" in files:
        df = read_table(files["EOGs"])
        tables.eog_raw_data, tables.eog_names = correlation_values(df, "eog")
        tables.layout_cache["EOGs"] = sensor_layout(df)
    if "Muscle" in files:
        df = read_table(files["Muscle"])
        recording = files["Muscle"].recording
        tables.muscle_data = muscle_scores(df, recording)
        tables.muscle_seconds = muscle_per_second(df, recording)
    return tables


# --------------------------------------------------------------------------- #
# What the reports compute from one recording
# --------------------------------------------------------------------------- #
def condition_of(meta: RunMeta) -> str:
    parts = []
    if meta.task != "n/a":
        parts.append(meta.task)
    if not parts:
        return "all recordings"
    return ", ".join(parts)


def profile_quantiles(matrix: np.ndarray) -> Dict[str, np.ndarray]:
    q = nan_quantile(matrix, [0.05, 0.25, 0.50, 0.75, 0.95], axis=0)
    mean_ = np.nanmean(matrix, axis=0)
    top5 = np.full(matrix.shape[1], np.nan, dtype=float)
    for idx in range(matrix.shape[1]):
        col = finite_values(matrix[:, idx])
        if col.size == 0:
            continue
        k = min(5, col.size)
        top5[idx] = float(np.mean(np.sort(col)[-k:]))
    return {"q05": q[0], "q25": q[1], "q50": q[2], "q75": q[3], "q95": q[4], "mean": mean_, "top5": top5}


def mains_ratio(psd: np.ndarray, freqs: np.ndarray, dropna: bool = True) -> np.ndarray:
    if psd.size == 0 or freqs.size == 0:
        return np.array([], dtype=float)

    fmax = float(np.nanmax(freqs))
    if not np.isfinite(fmax) or fmax <= 0:
        return np.array([], dtype=float)

    targets = []
    for base in (50.0, 60.0):
        harmonic = base
        while harmonic <= fmax + 1.0:
            targets.append(harmonic)
            harmonic += base

    if not targets:
        return np.array([], dtype=float)

    mask = np.zeros(freqs.shape, dtype=bool)
    for target in targets:
        mask |= np.abs(freqs - target) <= 1.0
    if not np.any(mask):
        return np.array([], dtype=float)

    total = np.nansum(psd, axis=1)
    mains = np.nansum(psd[:, mask], axis=1)
    ratio = mains / np.maximum(total, np.finfo(float).eps)
    return finite_values(ratio) if dropna else ratio


def mains_and_harmonics_ratio(psd: np.ndarray, freqs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    psd = np.asarray(psd, dtype=float)
    freqs = np.asarray(freqs, dtype=float).reshape(-1)
    if psd.size == 0 or freqs.size == 0:
        return np.array([], dtype=float), np.array([], dtype=float)

    ref_profile = np.nanmedian(psd, axis=0)
    mains_base = mains_frequency(freqs, ref_profile)
    if mains_base is None:
        fallback = mains_ratio(psd, freqs, dropna=False)
        return fallback, np.full(fallback.shape, np.nan, dtype=float)

    mains_mask = np.abs(freqs - mains_base) <= 1.0
    harmonic_mask = np.zeros(freqs.shape, dtype=bool)
    harmonic = mains_base * 2.0
    fmax = float(np.nanmax(freqs))
    while harmonic <= fmax + 0.5:
        harmonic_mask |= np.abs(freqs - harmonic) <= 1.0
        harmonic += mains_base

    total = np.nansum(psd, axis=1)
    denom = np.maximum(total, np.finfo(float).eps)
    mains = np.nansum(psd[:, mains_mask], axis=1) / denom
    harmonics = np.nansum(psd[:, harmonic_mask], axis=1) / denom
    return mains, harmonics


def mains_frequency(freqs: np.ndarray, psd_q50: np.ndarray) -> Optional[float]:
    freqs = np.asarray(freqs, dtype=float).reshape(-1)
    psd_q50 = np.asarray(psd_q50, dtype=float).reshape(-1)
    if freqs.size == 0 or psd_q50.size == 0:
        return None

    n = min(freqs.size, psd_q50.size)
    freqs = freqs[:n]
    psd_q50 = psd_q50[:n]
    finite = np.isfinite(freqs) & np.isfinite(psd_q50)
    if not np.any(finite):
        return None
    freqs = freqs[finite]
    psd_q50 = psd_q50[finite]

    candidate_scores: Dict[float, float] = {}
    for base in (50.0, 60.0):
        band = (freqs >= base - 3.0) & (freqs <= base + 3.0)
        if np.any(band):
            candidate_scores[base] = float(np.nanmax(psd_q50[band]))
    if not candidate_scores:
        return None
    return max(candidate_scores.items(), key=lambda item: item[1])[0]


def mains_peak_ratio(psd: np.ndarray, freqs: np.ndarray) -> Optional[np.ndarray]:
    """Per channel, the PSD at the mains peak (the strongest median PSD
    between 45 and 65 Hz) over the channel's median PSD from 1 to 40 Hz away
    from it: what the subject report's PSD topographies show. None when the
    PSD holds no number."""
    if psd.size == 0 or np.isnan(psd).all():
        return None

    mains_mask = (freqs >= 45.0) & (freqs <= 65.0)
    if np.any(mains_mask):
        mains_band = psd[:, mains_mask]
        mains_freqs = freqs[mains_mask]
        mains_idx_local = int(np.nanargmax(np.nanmedian(mains_band, axis=0)))
        mains_freq = float(mains_freqs[mains_idx_local])
        mains_idx = int(np.where(mains_mask)[0][mains_idx_local])
    else:
        mains_idx = int(np.nanargmax(np.nanmedian(psd, axis=0)))
        mains_freq = float(freqs[mains_idx])

    baseline_mask = (freqs >= 1.0) & (freqs <= 40.0) & ((freqs < mains_freq - 2.0) | (freqs > mains_freq + 2.0))
    if np.any(baseline_mask):
        baseline = np.nanmedian(psd[:, baseline_mask], axis=1)
    else:
        baseline = np.nanmedian(psd, axis=1)

    eps = np.nanmedian(np.abs(psd)) * 1e-9 + 1e-30
    return psd[:, mains_idx] / (baseline + eps)


def reference_signal_source(found: Optional[Found]) -> Tuple[str, str]:
    """Where a recording's ECG/EOG reference came from, and the plugin's
    display name, from the first data row of its ``desc-ECGchannel`` /
    ``desc-EOGchannel`` table.

    The calculation module writes ``signal_source`` on the first data row
    ("recorded", "mne_reconstructed" or a plugin's name, e.g. "megnet", with
    its display name in ``signal_source_label``). Only that first row carries
    it, so the whole file is not needed. ``("n/a", "")`` when the file is
    missing or does not carry the column, which is the case for outputs
    produced before provenance was recorded. A display name read is noted
    for the reports (:func:`meg_qc.plotting.reference_sources.remember_label`).
    """
    if found is None:
        return "n/a", ""
    value = "n/a"
    row = first_row(found)
    for col in ("signal_source", "recorded_or_reconstructed"):
        if row.get(col, "").strip():
            value = row[col].strip()
            break
    label = row.get("signal_source_label", "").strip()
    if label:
        remember_label(source_key(value), label)
    return value, label


_AGREEMENT_DESC = re.compile(r"^(ECG|EOG)channel([a-z][a-z0-9]*)$")


def plugin_agreement(files: Dict[str, Found]) -> str:
    """Each plugin reference's agreement with the recording's own reference,
    from the first row of its ``desc-<kind>channel<plugin>`` table."""
    parts = []
    for desc, found in sorted(files.items()):
        match = _AGREEMENT_DESC.match(str(desc))
        if not match:
            continue
        try:
            row = read(found, rows=1)
        except Exception:
            continue
        if {"agreement_precision", "agreement_recall"} <= set(row.columns):
            prec, rec = row["agreement_precision"].iloc[0], row["agreement_recall"].iloc[0]
            if pd.notna(prec) and pd.notna(rec):
                parts.append(f"{match.group(2)}:{match.group(1)}:{float(prec):.4f}:{float(rec):.4f}")
    return ";".join(parts)


def head_motion_summary(found: Found) -> Dict[str, float]:
    """A recording's head motion in a few numbers, from its ``desc-HeadMotion``
    table (one row per second): largest displacement from the start, mean
    framewise displacement, share of seconds above the FD threshold, largest
    rotation, and the mean position of the head origin in the device."""
    try:
        df = read(found)
    except Exception:
        return {}
    if df.empty or "displacement" not in df.columns:
        return {}
    fd = pd.to_numeric(df["fd"], errors="coerce").to_numpy(dtype=float)[1:]
    thr = pd.to_numeric(df.get("fd_threshold_mm"), errors="coerce").dropna()
    thr = float(thr.iloc[0]) if len(thr) else 1.0
    out = {
        "head_max_displacement": float(np.nanmax(df["displacement"])),
        "head_fd_mean": float(np.nanmean(fd)) if fd.size else np.nan,
        "head_fd_percent": float(100.0 * np.nanmean(fd > thr)) if fd.size else np.nan,
        "head_max_rotation": float(np.nanmax(df["rotation"])) if "rotation" in df.columns else np.nan,
    }
    for axis in "xyz":
        col = f"origin_{axis}"
        out[f"head_{col}"] = float(np.nanmean(df[col])) if col in df.columns else np.nan
    return out


@dataclass
class RunMetricRow:
    run_key: str
    subject: str
    session: str
    task: str
    run: str
    condition: str
    acquisition: str
    recording: str
    processing: str
    channel_type: str
    std_mean: float = np.nan
    std_median: float = np.nan
    std_upper_tail: float = np.nan
    std_median_norm: float = np.nan
    std_upper_tail_norm: float = np.nan
    ptp_mean: float = np.nan
    ptp_median: float = np.nan
    ptp_upper_tail: float = np.nan
    ptp_median_norm: float = np.nan
    ptp_upper_tail_norm: float = np.nan
    mains_ratio: float = np.nan
    mains_harmonics_ratio: float = np.nan
    ecg_mean_abs_corr: float = np.nan
    ecg_p95_abs_corr: float = np.nan
    eog_mean_abs_corr: float = np.nan
    eog_p95_abs_corr: float = np.nan
    muscle_mean: float = np.nan
    muscle_median: float = np.nan
    muscle_p95: float = np.nan
    # Where the ECG/EOG reference signal came from for this recording:
    # "recorded" (a real ECG/EOG channel), "mne_reconstructed" (rebuilt by MNE
    # from the MEG channels) or a plugin's name such as "megnet" (a synthetic
    # component picked by MEGnet). Written per recording by the calculation module; surfaced here so
    # dataset- and multi-dataset-level reports can show how much of their
    # physiological QC rests on synthetic signals.
    ecg_signal_source: str = "n/a"
    eog_signal_source: str = "n/a"
    # A plugin's display name ("MEGnet"), read from the recording's reference
    # table, so the report can name the plugin even where it is not
    # installed.
    ecg_signal_source_label: str = ""
    eog_signal_source_label: str = ""
    # Plugins whose own reference was analyzed for this recording (beside the
    # recorded one or instead of it): "megnet:MEGnet".
    plugin_references: str = ""
    # Head motion of the recording (desc-HeadMotion; one value per recording,
    # repeated on its rows of each channel type).
    head_max_displacement: float = np.nan
    head_fd_mean: float = np.nan
    head_fd_percent: float = np.nan
    head_max_rotation: float = np.nan
    head_origin_x: float = np.nan
    head_origin_y: float = np.nan
    head_origin_z: float = np.nan
    # How far a plugin's events agreed with the recorded (or reconstructed)
    # reference of the same recording: "megnet:ECG:0.98:0.95;megnet:EOG:..."
    # (source, kind, precision, recall).
    plugin_agreement: str = ""


#: The scalar fields of :class:`RunMetricRow` that hold one channel type's
#: values (the others are the recording's and repeat on each of its rows).
TYPE_SCALARS = (
    "std_mean", "std_median", "std_upper_tail", "std_median_norm", "std_upper_tail_norm",
    "ptp_mean", "ptp_median", "ptp_upper_tail", "ptp_median_norm", "ptp_upper_tail_norm",
    "mains_ratio", "mains_harmonics_ratio", "ecg_mean_abs_corr", "ecg_p95_abs_corr",
    "eog_mean_abs_corr", "eog_p95_abs_corr", "muscle_mean", "muscle_median", "muscle_p95",
)
#: The recording's own fields of :class:`RunMetricRow` (:func:`shared_values`).
RECORDING_SCALARS = (
    "ecg_signal_source", "eog_signal_source", "ecg_signal_source_label", "eog_signal_source_label",
    "plugin_references", "head_max_displacement", "head_fd_mean", "head_fd_percent",
    "head_max_rotation", "head_origin_x", "head_origin_y", "head_origin_z", "plugin_agreement",
)


@dataclass
class AmplitudeValues:
    """STD or PtP of one channel type of one recording, as the dataset
    reports derive them from its channels x epochs table."""

    #: Channels x epochs, in display units (:func:`amplitude_scale_unit`).
    matrix: np.ndarray
    names: List[str]
    #: Per channel over epochs: the median (STD) or the 95th percentile (PtP).
    per_channel: np.ndarray
    #: Per channel, the mean over epochs.
    mean: np.ndarray
    #: Per channel over epochs: the 95th (STD) or the 99th percentile (PtP).
    upper: np.ndarray
    #: The recording's values: the median over channels of ``per_channel``,
    #: the 95th percentile over channels of ``upper`` (of ``per_channel``
    #: when no upper value is finite), the mean of ``mean``, and the median
    #: and 95th percentile of ``per_channel`` robustly normalized. NaN when
    #: no channel has a finite value.
    central: float
    upper_tail: float
    mean_of_means: float
    median_norm: float
    upper_tail_norm: float
    #: Per epoch, quantiles over channels (``q05`` to ``q95``, ``mean``,
    #: ``top5``: the mean of the five largest).
    profile: Dict[str, np.ndarray]


def amplitude_values(matrix: np.ndarray, names: Sequence[str], metric: str, ch_type: str) -> AmplitudeValues:
    """:class:`AmplitudeValues` of an STD (``metric`` "std") or PtP ("ptp")
    channels x epochs matrix in SI units."""
    scale, _ = amplitude_scale_unit(ch_type)
    scaled = np.asarray(matrix, dtype=float) * scale
    if metric == "std":
        per_channel = np.nanmedian(scaled, axis=1)
        mean_all = np.nanmean(scaled, axis=1)
        upper = nan_quantile(scaled, 0.95, axis=1)
    else:
        per_channel = nan_quantile(scaled, 0.95, axis=1)
        mean_all = np.nanmean(scaled, axis=1)
        upper = nan_quantile(scaled, 0.99, axis=1)
    norm = robust_normalize(per_channel)
    default = finite_values(per_channel)
    means = finite_values(mean_all)
    uppers = finite_values(upper)
    central = upper_tail = mean_of_means = median_norm = upper_tail_norm = float("nan")
    if default.size:
        central = finite_or_nan(float(np.nanmedian(default)))
        upper_tail = finite_or_nan(float(np.nanquantile(uppers if uppers.size else default, 0.95)))
    if means.size:
        mean_of_means = finite_or_nan(np.nanmean(means))
    norm_finite = finite_values(norm)
    if norm_finite.size:
        median_norm = finite_or_nan(np.nanmedian(norm_finite))
        upper_tail_norm = finite_or_nan(np.nanquantile(norm_finite, 0.95))
    return AmplitudeValues(
        matrix=scaled, names=list(names), per_channel=per_channel, mean=mean_all, upper=upper,
        central=central, upper_tail=upper_tail, mean_of_means=mean_of_means,
        median_norm=median_norm, upper_tail_norm=upper_tail_norm, profile=profile_quantiles(scaled),
    )


@dataclass
class PsdValues:
    """The PSD of one channel type of one recording, as the reports derive it."""

    freqs: np.ndarray
    #: Channels x frequencies, in the table's units.
    matrix: np.ndarray
    names: List[str]
    #: Per channel: the share of power within 1 Hz of the mains frequency, and
    #: of its harmonics (:func:`mains_and_harmonics_ratio`).
    mains: np.ndarray
    harmonics: np.ndarray
    #: Per frequency, quantiles over channels, with ``freqs``.
    profile: Dict[str, np.ndarray]


@dataclass
class TypeValues:
    """Everything the dataset reports derive from one recording for one
    channel type: the parts each metric gives (None or empty when the metric
    has no table for this type) and the recording's row."""

    ch_type: str
    std: Optional[AmplitudeValues]
    ptp: Optional[AmplitudeValues]
    psd: Optional[PsdValues]
    #: Per channel, |r| with the ECG / EOG reference (None: no table).
    ecg: Optional[np.ndarray]
    eog: Optional[np.ndarray]
    #: The muscle z-scores (finite, in order), when computed on this type.
    muscle: Optional[np.ndarray]
    row: RunMetricRow


def recording_types(record: RunRecord, tables: RecordingTables) -> List[str]:
    """The channel types a recording's tables hold values of, in
    :data:`CH_TYPES` order, without the types of the other modality."""
    present = set(tables.std_data) | set(tables.ptp_data) | set(tables.psd_data)
    present |= set(tables.ecg_raw_data) | set(tables.eog_raw_data) | set(tables.muscle_data)
    allowed = TYPES_OF.get(record.meta.bids_suffix, CH_TYPES)
    return [t for t in CH_TYPES if t in present and t in allowed]


def shared_values(record: RunRecord) -> Dict[str, object]:
    """The recording's own fields of its rows (:data:`RECORDING_SCALARS`):
    its ECG and EOG reference sources, the plugins whose reference was
    analyzed, its head motion, the plugins' agreement."""
    files = record.found
    ecg_source, ecg_label = reference_signal_source(files.get("ECGchannel"))
    eog_source, eog_label = reference_signal_source(files.get("EOGchannel"))
    return dict(
        ecg_signal_source=ecg_source,
        eog_signal_source=eog_source,
        ecg_signal_source_label=ecg_label,
        eog_signal_source_label=eog_label,
        plugin_references=format_plugin_references(plugin_references_in(
            files, lambda desc: reference_signal_source(files[desc])[1])),
        **(head_motion_summary(files["HeadMotion"]) if "HeadMotion" in files else {}),
        plugin_agreement=plugin_agreement(files),
    )


def type_values(record: RunRecord, tables: RecordingTables, ch_type: str,
                shared: Dict[str, object]) -> TypeValues:
    """:class:`TypeValues` of one channel type of one recording (``shared``:
    :func:`shared_values` of it)."""
    meta = record.meta
    row = RunMetricRow(
        run_key=meta.run_key,
        subject=meta.subject,
        session=meta.session,
        task=meta.task,
        run=meta.run,
        condition=meta.condition,
        acquisition=meta.acquisition,
        recording=meta.recording,
        processing=meta.processing,
        channel_type=ch_type,
        **shared,
    )
    std = ptp = psd = None
    ecg = eog = muscle = None
    if ch_type in tables.std_data:
        std = amplitude_values(tables.std_data[ch_type], tables.std_names.get(
            ch_type, [f"{ch_type}_{idx}" for idx in range(np.asarray(tables.std_data[ch_type]).shape[0])]),
            "std", ch_type)
        row.std_median, row.std_upper_tail, row.std_mean = std.central, std.upper_tail, std.mean_of_means
        row.std_median_norm, row.std_upper_tail_norm = std.median_norm, std.upper_tail_norm
    if ch_type in tables.ptp_data:
        ptp = amplitude_values(tables.ptp_data[ch_type], tables.ptp_names.get(
            ch_type, [f"{ch_type}_{idx}" for idx in range(np.asarray(tables.ptp_data[ch_type]).shape[0])]),
            "ptp", ch_type)
        row.ptp_median, row.ptp_upper_tail, row.ptp_mean = ptp.central, ptp.upper_tail, ptp.mean_of_means
        row.ptp_median_norm, row.ptp_upper_tail_norm = ptp.median_norm, ptp.upper_tail_norm
    if ch_type in tables.psd_data:
        freqs, matrix = tables.psd_data[ch_type]
        ratios_all, harmonics_all = mains_and_harmonics_ratio(matrix, freqs)
        ratios = finite_values(ratios_all)
        if ratios.size:
            row.mains_ratio = finite_or_nan(np.nanmean(ratios))
        harmonics = finite_values(harmonics_all)
        if harmonics.size:
            row.mains_harmonics_ratio = finite_or_nan(np.nanmean(harmonics))
        quant = profile_quantiles(matrix)
        quant["freqs"] = freqs
        psd = PsdValues(freqs=freqs, matrix=matrix, names=list(tables.psd_names.get(ch_type, [])),
                        mains=ratios_all, harmonics=harmonics_all, profile=quant)
    if ch_type in tables.ecg_raw_data:
        ecg = np.asarray(tables.ecg_raw_data[ch_type], dtype=float)
        vals = finite_values(ecg)
        if vals.size:
            row.ecg_mean_abs_corr = finite_or_nan(np.nanmean(vals))
            row.ecg_p95_abs_corr = finite_or_nan(np.nanquantile(vals, 0.95))
    if ch_type in tables.eog_raw_data:
        eog = np.asarray(tables.eog_raw_data[ch_type], dtype=float)
        vals = finite_values(eog)
        if vals.size:
            row.eog_mean_abs_corr = finite_or_nan(np.nanmean(vals))
            row.eog_p95_abs_corr = finite_or_nan(np.nanquantile(vals, 0.95))
    if ch_type in tables.muscle_data:
        muscle = finite_values(tables.muscle_data[ch_type])
        if muscle.size:
            row.muscle_mean = finite_or_nan(np.nanmean(muscle))
            row.muscle_median = finite_or_nan(np.nanmedian(muscle))
            row.muscle_p95 = finite_or_nan(np.nanquantile(muscle, 0.95))
    return TypeValues(ch_type, std, ptp, psd, ecg, eog, muscle, row)


# --------------------------------------------------------------------------- #
# What the reports compute over a dataset's recordings
# --------------------------------------------------------------------------- #
def channel_rows(index: List[str], names: Sequence[str]) -> np.ndarray:
    """The position in ``index`` of each channel in ``names``.

    ``index`` is the channel order a condition's per-channel arrays share; a
    name it does not hold yet is appended to it (so it only grows at its end,
    and an array aligned to it earlier stays right once padded at the end).
    """
    positions = {name: i for i, name in enumerate(index)}
    rows = np.empty(len(names), dtype=int)
    for i, name in enumerate(names):
        name = str(name)
        if name not in positions:
            positions[name] = len(index)
            index.append(name)
        rows[i] = positions[name]
    return rows


def rows_at(matrix: np.ndarray, rows: np.ndarray, n_rows: int, fill: float = np.nan) -> np.ndarray:
    """``matrix`` (one row per channel, in its own recording's order) with
    row i at row ``rows[i]`` of an ``n_rows``-row matrix; the rows of
    channels this recording does not have hold ``fill``."""
    arr = np.atleast_2d(np.asarray(matrix, dtype=float))
    n = min(arr.shape[0], len(rows))
    out = np.full((n_rows, arr.shape[1]), fill, dtype=float)
    out[np.asarray(rows[:n], dtype=int)] = arr[:n]
    return out


def merged_topomap(
    a: Optional[TopomapPayload],
    a_counts: Optional[np.ndarray],
    b: TopomapPayload,
    b_counts: np.ndarray,
) -> Tuple[TopomapPayload, np.ndarray]:
    """Two running means of per-channel values, combined channel by channel
    NAME: each mean weighted by how many recordings it holds (``*_counts``).

    A channel in only one of them keeps that one's mean and count; a channel
    new to ``a`` is appended with ``b``'s position. Positions of channels in
    both are ``a``'s. The result's ``recordings`` is its counts.
    """
    b_names = [str(n) for n in b.layout.names]
    b_vals = np.asarray(b.values, dtype=float).reshape(-1)
    b_cnt = np.asarray(b_counts, dtype=float).reshape(-1)
    if a is None:
        z = np.asarray(b.layout.z, dtype=float).copy() if b.layout.z is not None else None
        merged = TopomapPayload(
            layout=SensorLayout(
                x=np.asarray(b.layout.x, dtype=float).copy(),
                y=np.asarray(b.layout.y, dtype=float).copy(),
                names=b_names,
                z=z,
            ),
            values=b_vals.copy(),
            recordings=b_cnt.copy(),
        )
        return merged, b_cnt.copy()

    names = [str(n) for n in a.layout.names]
    n_old = len(names)
    rows = channel_rows(names, b_names)
    n = len(names)
    new = rows >= n_old

    def _grown(values, fill: float) -> np.ndarray:
        out = np.full(n, fill, dtype=float)
        vals = np.asarray(values, dtype=float).reshape(-1)[:n_old]
        out[: vals.size] = vals
        return out

    x = _grown(a.layout.x, np.nan)
    y = _grown(a.layout.y, np.nan)
    x[rows[new]] = np.asarray(b.layout.x, dtype=float).reshape(-1)[new]
    y[rows[new]] = np.asarray(b.layout.y, dtype=float).reshape(-1)[new]
    z = None
    if a.layout.z is not None or b.layout.z is not None:
        z = _grown(a.layout.z if a.layout.z is not None else [], np.nan)
        if b.layout.z is not None:
            z[rows[new]] = np.asarray(b.layout.z, dtype=float).reshape(-1)[new]

    a_vals = _grown(a.values, np.nan)
    a_cnt = _grown(a_counts if a_counts is not None else np.isfinite(a.values), 0.0)
    num = np.where(np.isfinite(a_vals), a_vals, 0.0) * a_cnt
    den = a_cnt.copy()
    np.add.at(num, rows, np.where(np.isfinite(b_vals), b_vals, 0.0) * b_cnt)
    np.add.at(den, rows, b_cnt)
    out = np.full(n, np.nan, dtype=float)
    np.divide(num, np.maximum(den, np.finfo(float).eps), out=out, where=den > 0)
    merged = TopomapPayload(
        layout=SensorLayout(x=x, y=y, names=names, z=z),
        values=out,
        recordings=den.copy(),
    )
    return merged, den


def add_to_topomap_mean(
    payloads_by_condition: Dict[str, TopomapPayload],
    counts_by_condition: Dict[str, np.ndarray],
    condition: str,
    layout: Optional[SensorLayout],
    values: np.ndarray,
) -> None:
    """Add one recording's per-channel values (``values[i]`` belongs to
    ``layout.names[i]``) to the condition's running mean, channel by channel
    NAME.

    Recordings list their channels in their own order and need not have the
    same channels: each channel's mean is over the recordings with a finite
    value for it (the count is kept per channel, also on the payload as
    ``recordings``), and a channel first seen in a later recording is added
    at its position. Until 1.14 values were added by position and the first
    recording's names kept, so a dataset topography could show a value at
    another channel.
    """
    if layout is None:
        return
    vals = np.asarray(values, dtype=float).reshape(-1)
    n = min(vals.size, layout.x.size, layout.y.size, len(layout.names))
    if n < 3:
        return
    vals = vals[:n]
    finite = np.isfinite(vals)
    one = TopomapPayload(
        layout=SensorLayout(
            x=np.asarray(layout.x[:n], dtype=float),
            y=np.asarray(layout.y[:n], dtype=float),
            names=[str(name) for name in layout.names[:n]],
            z=(np.asarray(layout.z[:n], dtype=float) if layout.z is not None else None),
        ),
        values=np.where(finite, vals, np.nan),
    )
    merged, counts = merged_topomap(
        payloads_by_condition.get(condition),
        counts_by_condition.get(condition),
        one,
        finite.astype(float),
    )
    payloads_by_condition[condition] = merged
    counts_by_condition[condition] = counts


def muscle_quantiles(profiles: List[np.ndarray]) -> Optional[Dict[str, np.ndarray]]:
    """Quantiles over recordings of their muscle profiles, position by
    position (the profiles start at the same position)."""
    if not profiles:
        return None

    max_len = max(len(p) for p in profiles)
    if max_len == 0:
        return None

    arr = np.full((len(profiles), max_len), np.nan, dtype=float)
    for i, profile in enumerate(profiles):
        vals = np.asarray(profile, dtype=float).reshape(-1)
        if vals.size == 0:
            continue
        arr[i, : len(vals)] = vals

    return {
        "x": np.arange(max_len, dtype=int),
        "q05": nan_quantile(arr, 0.05, axis=0),
        "q25": nan_quantile(arr, 0.25, axis=0),
        "q50": nan_quantile(arr, 0.50, axis=0),
        "q75": nan_quantile(arr, 0.75, axis=0),
        "q95": nan_quantile(arr, 0.95, axis=0),
    }


def muscle_profile_quantiles(members: Sequence[Tuple[int, np.ndarray]]) -> Optional[Dict[str, np.ndarray]]:
    """Quantiles over recordings of their per-second muscle profiles
    (``(first second, highest z-score of each second)`` of each, in the
    reports' order), lined up by second (:func:`muscle_quantiles`): ``x``
    the seconds, ``q05`` to ``q95``, and ``recordings``, how many have a
    number in each second. A second no recording has a number in is NaN."""
    if not members:
        return None
    start = min(first for first, _ in members)
    aligned = [np.concatenate([np.full(first - start, np.nan), maxima]) for first, maxima in members]
    quantiles = muscle_quantiles(aligned)
    if quantiles is None:
        return None
    stack = np.full((len(aligned), len(quantiles["x"])), np.nan)
    for i, profile in enumerate(aligned):
        stack[i, :len(profile)] = profile
    quantiles["x"] = start + quantiles["x"]
    quantiles["recordings"] = np.isfinite(stack).sum(axis=0)
    return quantiles


def pad_matrix(matrix: np.ndarray, n_rows: int, n_cols: int) -> np.ndarray:
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim != 2:
        return np.full((n_rows, n_cols), np.nan, dtype=float)
    out = np.full((n_rows, n_cols), np.nan, dtype=float)
    r = min(n_rows, arr.shape[0])
    c = min(n_cols, arr.shape[1])
    out[:r, :c] = arr[:r, :c]
    return out


def matrix_variants(
    run_matrices_by_condition: Dict[str, List[np.ndarray]],
) -> Dict[str, Dict[str, np.ndarray]]:
    """Aggregate one condition-level matrix per summary variant.

    Output structure is:
    ``{condition: {"Median": matrix, "Mean": matrix, "Upper tail": matrix}}``.
    All variants for a condition share the same shape, so epoch axis stays
    stable while users switch between variants.
    """
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for cond, matrices in run_matrices_by_condition.items():
        mats = [np.asarray(m, dtype=float) for m in matrices if np.asarray(m).ndim == 2 and np.asarray(m).size > 0]
        if not mats:
            continue
        n_rows = max(m.shape[0] for m in mats)
        n_cols = max(m.shape[1] for m in mats)
        stack = np.full((len(mats), n_rows, n_cols), np.nan, dtype=float)
        for idx, mat in enumerate(mats):
            stack[idx, :, :] = pad_matrix(mat, n_rows, n_cols)
        out[cond] = {
            "Median": np.nanmedian(stack, axis=0),
            "Mean": np.nanmean(stack, axis=0),
            "Upper tail": nan_quantile(stack, 0.95, axis=0),
        }
    return out


# --------------------------------------------------------------------------- #
# The measures the Global Quality Index scores (GQI 1)
# --------------------------------------------------------------------------- #
def _safe_dict(val):
    return val if isinstance(val, dict) else {}


def noise_power_percent(psd_global: dict, sensor_type: str) -> Optional[float]:
    """The share of power, in percent, of the noise frequencies found in the
    average PSD of ``sensor_type``'s channels (summed over the frequencies);
    None when the PSD found none for it."""
    details = _safe_dict(_safe_dict(_safe_dict(psd_global).get(sensor_type)).get("details"))
    if not details:
        return None
    return sum(d.get("percent_of_this_noise_ampl_relative_to_all_signal_global", 0) for d in details.values())


def bad_channel_percent(section: dict) -> Optional[float]:
    """The mean, over channel types, of the percent of noisy and of flat
    channels a whole-recording STD or PtP section records; None without any."""
    section = _safe_dict(section)
    vals = []
    for st in ["mag", "grad", "eeg"]:
        st_data = _safe_dict(section.get(st))
        if st_data:
            vals.append(st_data.get("percent_of_noisy_ch"))
            vals.append(st_data.get("percent_of_flat_ch"))
    vals = [v for v in vals if v is not None]
    return mean(vals) if vals else None


def high_correlations(data: dict, section: str, contamination_key: str) -> List[Tuple[str, int, int, float]]:
    """``(sensor type, channels with |r| above 0.8, channels, percent)`` for
    each sensor type of an ECG or EOG section of a SimpleMetrics file."""
    out = []
    for sensor_type in ["mag", "grad", "eeg"]:
        entries = data.get(section)
        entries = _safe_dict(entries)
        entries = _safe_dict(entries.get(contamination_key))
        entries = _safe_dict(entries.get(sensor_type))
        entries = _safe_dict(entries.get("details"))
        total = len(entries)
        high_corr = sum(
            1
            for _, pair in entries.items()
            if isinstance(pair, (list, tuple)) and pair and abs(pair[0]) > 0.8
        )
        percent = 100 * high_corr / total if total > 0 else 0
        out.append((sensor_type, high_corr, total, percent))
    return out


def mean_or_none(percents) -> Optional[float]:
    """The mean of the values that are not None; None when there are none."""
    vals = [p for p in percents if p is not None]
    return mean(vals) if vals else None


def muscle_percent(muscle: dict) -> Optional[float]:
    """The muscle events per scored value, in percent (the GQI's muscle
    measure; ``total_number_of_events`` holds the number of scored samples)."""
    muscle = _safe_dict(muscle)
    total_events = muscle.get("total_number_of_events")
    muscle_events = _safe_dict(muscle.get("zscore_thresholds")).get("number_muscle_events")
    if muscle_events is not None and total_events is not None:
        return 100.0 * muscle_events / total_events if total_events else float(muscle_events)
    return None


def gqi_measures(data: dict) -> Dict[str, Optional[float]]:
    """What the Global Quality Index scores, before any threshold: the GQI's
    ``GQI_metrics`` of a recording's SimpleMetrics content ``data``."""
    std_present = bool(data.get("STD"))
    ptp_present = bool(data.get("PTP_MANUAL"))
    psd_global = _safe_dict(_safe_dict(data.get("PSD")).get("PSD_global"))
    noise = [noise_power_percent(psd_global, t) for t in ("mag", "grad", "eeg")]
    noise_values = [v for v in noise if v is not None]
    std_pct = bad_channel_percent(data["STD"].get("STD_all_time_series")) if std_present else None
    ptp_pct = bad_channel_percent(data["PTP_MANUAL"].get("ptp_manual_all")) if ptp_present else None
    bad = [v for v in (std_pct, ptp_pct) if v is not None]
    ecg = ([p for _t, _h, _n, p in high_correlations(data, "ECG", "all_channels_ranked_by_ECG_contamination_level")]
           if data.get("ECG") else [])
    eog = ([p for _t, _h, _n, p in high_correlations(data, "EOG", "all_channels_ranked_by_EOG_contamination_level")]
           if data.get("EOG") else [])
    return {
        "bad_pct": mean(bad) if bad else None,
        "std_pct": std_pct,
        "ptp_pct": ptp_pct,
        "ecg_pct": mean_or_none(ecg),
        "eog_pct": mean_or_none(eog),
        "muscle_pct": muscle_percent(data.get("MUSCLE")),
        "psd_noise_pct": mean(noise_values) if noise_values else None,
    }


# --------------------------------------------------------------------------- #
# The summary files: their columns
# --------------------------------------------------------------------------- #
#: Every column of every summary table, with what it holds (roadmap 2.4 turns
#: these into the tables' JSON sidecars). "Display units": the table's
#: ``units`` column (fT, fT/cm or µV, :func:`amplitude_scale_unit`).
COLUMNS: Dict[str, Dict[str, str]] = {
    "channel_summary": {
        "name": "Channel name.",
        "type": "Channel type: mag, grad or eeg.",
        "lobe": "Brain area the channel is over, as the metric tables name it.",
        "x": "Sensor position, x (m, device coordinates), from the metric tables.",
        "y": "Sensor position, y (m).",
        "z": "Sensor position, z (m).",
        "units": "Units of the STD and PtP columns.",
        "std_median": "Median over epochs of the channel's STD (what the dataset STD topography averages).",
        "std_mean": "Mean over epochs of the channel's STD.",
        "std_q95": "95th percentile over epochs of the channel's STD.",
        "ptp_q95": "95th percentile over epochs of the channel's peak-to-peak amplitude "
                   "(what the dataset PtP topography averages).",
        "ptp_mean": "Mean over epochs of the channel's peak-to-peak amplitude.",
        "ptp_q99": "99th percentile over epochs of the channel's peak-to-peak amplitude.",
        "std_noisy_epochs_percent": "Percent of epochs in which the channel's STD was unusually high "
                                    "(NoisyEpochsOnSTDBase table).",
        "std_flat_epochs_percent": "Percent of epochs in which the channel's STD was unusually low "
                                   "(FlatEpochsOnSTDBase table).",
        "ptp_noisy_epochs_percent": "Percent of epochs in which the channel's PtP was unusually high.",
        "ptp_flat_epochs_percent": "Percent of epochs in which the channel's PtP was unusually low.",
        "mains_ratio": "Share of the channel's power within 1 Hz of the mains frequency (50 or 60 Hz, "
                       "from the median PSD), 0 to 1 (what the dataset PSD topography averages).",
        "mains_harmonics_ratio": "Share of the channel's power within 1 Hz of the mains harmonics, 0 to 1.",
        "mains_peak_ratio": "PSD at the mains peak (45 to 65 Hz) over the channel's median PSD from 1 "
                            "to 40 Hz (what the recording's PSD topography shows).",
        "ecg_abs_r": "Absolute correlation of the channel with the ECG reference (or its similarity score).",
        "eog_abs_r": "Absolute correlation of the channel with the EOG reference (or its similarity score).",
    },
    "epoch_summary": {
        "epoch": "Epoch number, as in the metric tables (n/a: the recording was not epoched and the "
                 "row is the whole recording).",
        "type": "Channel type: mag, grad or eeg.",
        "onset": "Epoch onset (s from the start of the analyzed signal), from the event summary; n/a "
                 "when not recorded.",
        "units": "Units of the STD and PtP columns.",
        "std_q05": "5th percentile over channels of the epoch's STD.",
        "std_q25": "25th percentile over channels of the epoch's STD.",
        "std_q50": "Median over channels of the epoch's STD.",
        "std_q75": "75th percentile over channels of the epoch's STD.",
        "std_q95": "95th percentile over channels of the epoch's STD.",
        "std_mean": "Mean over channels of the epoch's STD.",
        "std_top5": "Mean of the five largest channel STDs of the epoch.",
        "ptp_q05": "5th percentile over channels of the epoch's peak-to-peak amplitude.",
        "ptp_q25": "25th percentile over channels of the epoch's peak-to-peak amplitude.",
        "ptp_q50": "Median over channels of the epoch's peak-to-peak amplitude.",
        "ptp_q75": "75th percentile over channels of the epoch's peak-to-peak amplitude.",
        "ptp_q95": "95th percentile over channels of the epoch's peak-to-peak amplitude.",
        "ptp_mean": "Mean over channels of the epoch's peak-to-peak amplitude.",
        "ptp_top5": "Mean of the five largest channel peak-to-peak amplitudes of the epoch.",
        "std_noisy_channels_percent": "Percent of channels whose STD was unusually high in the epoch, "
                                      "as the STD metric computed it (NoisyEpochsOnSTDBase table).",
        "std_flat_channels_percent": "Percent of channels whose STD was unusually low in the epoch.",
        "ptp_noisy_channels_percent": "Percent of channels whose PtP was unusually high in the epoch.",
        "ptp_flat_channels_percent": "Percent of channels whose PtP was unusually low in the epoch.",
    },
    "muscle_profile": {
        "second": "Second of the analyzed signal (s from its start): the row covers [second, second + 1).",
        "type": "Channel type the muscle z-scores were computed on.",
        "zscore_max": "Highest muscle z-score in that second; n/a when none was computed.",
    },
    "psd_profile": {
        "type": "Channel type: mag, grad or eeg.",
        "frequency": "Frequency (Hz) of the PSDs table's column.",
        "q05": "5th percentile over channels of the PSD at that frequency (in the PSDs table's units).",
        "q25": "25th percentile over channels of the PSD.",
        "q50": "Median over channels of the PSD.",
        "q75": "75th percentile over channels of the PSD.",
        "q95": "95th percentile over channels of the PSD.",
        "mean": "Mean over channels of the PSD.",
        "top5": "Mean of the five largest channel PSDs at that frequency.",
    },
    "dataset_recordings": {
        "run_key": "The recording's name: its entities, as its outputs are named.",
        "subject": "Subject label.",
        "session": "Session label (n/a: none).",
        "task": "Task label (n/a: none).",
        "run": "Run label (n/a: none).",
        "condition": "The acq, proc or recording label (n/a: none).",
        "acquisition": "acq label (n/a: none).",
        "recording": "recording label (n/a: none).",
        "processing": "proc label (n/a: none).",
        "channel_type": "Channel type of the row's values: mag, grad or eeg.",
        "condition_label": "What the dataset report groups the recording by: its task, or "
                           "\"all recordings\" without one.",
        "units": "Units of the STD and PtP columns.",
        "n_channels": "Channels of this type.",
        "std_n_epochs": "Epochs of the STD table (columns of its channels x epochs matrix).",
        "ptp_n_epochs": "Epochs of the PtP table.",
        "metrics": "The metrics with values of this channel type (std, ptp, psd, ecg, eog, muscle), "
                   "comma separated (n/a: none).",
        "std_mean": "Mean over channels of each channel's mean STD over epochs.",
        "std_median": "Median over channels of each channel's median STD over epochs.",
        "std_upper_tail": "95th percentile over channels of each channel's 95th percentile STD over epochs.",
        "std_median_norm": "Median of the channels' median STD, robustly normalized within the recording.",
        "std_upper_tail_norm": "95th percentile of the channels' median STD, robustly normalized.",
        "ptp_mean": "Mean over channels of each channel's mean PtP over epochs.",
        "ptp_median": "Median over channels of each channel's 95th percentile PtP over epochs.",
        "ptp_upper_tail": "95th percentile over channels of each channel's 99th percentile PtP over epochs.",
        "ptp_median_norm": "Median of the channels' 95th percentile PtP, robustly normalized.",
        "ptp_upper_tail_norm": "95th percentile of the channels' 95th percentile PtP, robustly normalized.",
        "mains_ratio": "Mean over channels of the share of power at the mains frequency.",
        "mains_harmonics_ratio": "Mean over channels of the share of power at the mains harmonics.",
        "ecg_mean_abs_corr": "Mean over channels of |r| with the ECG reference.",
        "ecg_p95_abs_corr": "95th percentile over channels of |r| with the ECG reference.",
        "eog_mean_abs_corr": "Mean over channels of |r| with the EOG reference.",
        "eog_p95_abs_corr": "95th percentile over channels of |r| with the EOG reference.",
        "muscle_mean": "Mean muscle z-score over the recording's samples.",
        "muscle_median": "Median muscle z-score over the recording's samples.",
        "muscle_p95": "95th percentile muscle z-score over the recording's samples.",
        "ecg_signal_source": "Where the ECG reference came from: recorded, mne_reconstructed or a "
                             "plugin's name (n/a: not recorded).",
        "eog_signal_source": "Where the EOG reference came from.",
        "ecg_signal_source_label": "The plugin's display name, when a plugin gave the ECG reference.",
        "eog_signal_source_label": "The plugin's display name, when a plugin gave the EOG reference.",
        "plugin_references": "Plugins whose own reference was analyzed: source:label, comma separated.",
        "head_max_displacement": "Largest head displacement from the start (mm).",
        "head_fd_mean": "Mean framewise displacement (mm per second).",
        "head_fd_percent": "Percent of seconds with a framewise displacement above its threshold.",
        "head_max_rotation": "Largest head rotation from the start (degrees).",
        "head_origin_x": "Mean head origin in the device, x (m).",
        "head_origin_y": "Mean head origin in the device, y (m).",
        "head_origin_z": "Mean head origin in the device, z (m).",
        "plugin_agreement": "Each plugin reference's agreement with the recording's own: "
                            "source:metric:precision:recall, semicolon separated.",
        "duration_s": "Seconds of signal the muscle z-scores cover (n/a: no muscle metric).",
        "ecg_n_events": "Heartbeats found on the ECG reference.",
        "ecg_events_rate_per_min": "Heartbeats per minute.",
        "eog_n_events": "Eye events found on the EOG reference.",
        "eog_events_rate_per_min": "Eye events per minute.",
        "muscle_n_events": "Muscle events (z-score peaks above the threshold).",
        "gqi_bad_pct": "GQI measure: mean of the STD and PtP percent of noisy and flat channels.",
        "gqi_std_pct": "GQI measure: mean percent of noisy and flat channels by STD.",
        "gqi_ptp_pct": "GQI measure: mean percent of noisy and flat channels by PtP.",
        "gqi_ecg_pct": "GQI measure: percent of channels with |r| above 0.8 with the ECG, mean over types.",
        "gqi_eog_pct": "GQI measure: percent of channels with |r| above 0.8 with the EOG, mean over types.",
        "gqi_muscle_pct": "GQI measure: muscle events per scored sample, in percent.",
        "gqi_psd_noise_pct": "GQI measure: percent of power in noise frequencies, mean over types.",
        "meegqc_version": "MEEGqc version that computed the recording's metrics.",
        "settings_sha256": "SHA-256 of the settings snapshot the recording was computed with.",
    },
    "dataset_channels": {
        "task": "Task label (n/a: recordings without one).",
        "type": "Channel type: mag, grad or eeg.",
        "name": "Channel name.",
        "x": "Sensor position, x (m), of the first recording (in name order) that has the channel.",
        "y": "Sensor position, y (m).",
        "z": "Sensor position, z (m).",
        "units": "Units of the STD and PtP columns.",
        **{f"{value}_{stat}": text.format(value=value)
           for value in ("std_median", "ptp_q95", "mains_ratio", "ecg_abs_r", "eog_abs_r")
           for stat, text in (
               ("mean", "Mean over the task's recordings of the channel's {value} (the dataset "
                        "topography's value)."),
               ("recordings", "Recordings with a value of {value} for the channel."),
               ("q05", "5th percentile over recordings of {value}."),
               ("q25", "25th percentile over recordings of {value}."),
               ("q50", "Median over recordings of {value}."),
               ("q75", "75th percentile over recordings of {value}."),
               ("q95", "95th percentile over recordings of {value}."))},
    },
    "dataset_muscle_profile": {
        "scope": "task: the recordings of one task; dataset: every recording of the modality.",
        "task": "Task label (n/a: every recording, or recordings without a task).",
        "type": "Channel type the muscle z-scores were computed on.",
        "second": "Second of the analyzed signal (s from its start).",
        "recordings": "Recordings with a value in that second.",
        "q05": "5th percentile over recordings of the second's highest muscle z-score.",
        "q25": "25th percentile over recordings.",
        "q50": "Median over recordings.",
        "q75": "75th percentile over recordings.",
        "q95": "95th percentile over recordings.",
    },
    "dataset_matrix": {
        "type": "Channel type: mag, grad or eeg.",
        "name": "Channel name.",
        "statistic": "Over the task's recordings, per channel and epoch: median, mean or q95 (95th "
                     "percentile) of the recordings' values.",
        "units": "Units of the epoch columns.",
        "epoch_<n>": "Epoch n of each recording (recordings with fewer epochs are left out of the "
                     "later columns).",
    },
}

#: The keys of a recording's Summary (JSON).
SUMMARY_KEYS: Dict[str, str] = {
    "recording": "The recording's name: its entities, as its outputs are named.",
    "modality": "meg or eeg.",
    "entities": "The recording's BIDS entities, labels as in the raw name.",
    "condition_label": "What the dataset report groups it by: its task, or \"all recordings\".",
    "meegqc_version": "MEEGqc version that computed the metrics (for outputs of earlier versions: "
                      "the version their profile manifest names; null when not recorded).",
    "settings_sha256": "SHA-256 of the settings snapshot (config/desc-UsedSettings...) the metrics "
                       "were computed with (null when not known).",
    "summarized_by": "MEEGqc version that wrote this summary.",
    "summary_format": "The form of the summaries (SUMMARY_FORMAT): summaries of another form are made again.",
    "simple_metrics_sha256": "SHA-256 of the SimpleMetrics file the summary was made with: a "
                             "recording computed again gets a new one, so its summaries are made again.",
    "duration_s": "Seconds of signal the muscle z-scores cover (null: no muscle metric).",
    "channel_types": "Per channel type: units, channels, epochs, the metrics with values of it, and "
                     "the values the dataset reports derive (the DatasetRecordings columns of that type).",
    "recording_values": "The recording's own values (ECG/EOG reference sources, plugins, head motion).",
    "ecg": "The ECG reference: channel, source, events found and their rate per minute.",
    "eog": "The EOG reference: channel, source, events found and their rate per minute.",
    "muscle": "The channel type the muscle z-scores were computed on, seconds scored, events found.",
    "gqi_measures": "What the Global Quality Index scores, before any threshold (GQI_metrics).",
}

#: The form of the summaries this version writes (``summary_format`` of
#: every Summary and dataset index): summaries of another form are made
#: again (:func:`dataset_stale`). 2: each channel type's metrics and the PSD
#: profile; summaries without the key (MEEGqc's first) are of form 1.
SUMMARY_FORMAT = 2
#: The metrics a channel type can have values of, as a Summary names them,
#: in this order (the dataset reports' modules STD, PTP, PSD, ECG, EOG, Muscle).
METRICS = ("std", "ptp", "psd", "ecg", "eog", "muscle")
#: The quantiles the dataset tables give, in order.
QUANTILES = (("q05", 0.05), ("q25", 0.25), ("q50", 0.50), ("q75", 0.75), ("q95", 0.95))
#: The epoch profile fields, in EpochSummary's order.
PROFILE_FIELDS = ("q05", "q25", "q50", "q75", "q95", "mean", "top5")
#: The matrices a dataset averages: the recording tables they come from.
DATASET_MATRICES = ("STDs", "PtPsManual")
#: The per-channel values a dataset's channel table averages (the dataset
#: topographies), with the metric each comes from.
_CHANNEL_MEANS = ("std_median", "ptp_q95", "mains_ratio", "ecg_abs_r", "eog_abs_r")
_METRIC_OF = {"std_median": "std", "ptp_q95": "ptp", "mains_ratio": "psd", "ecg_abs_r": "ecg",
              "eog_abs_r": "eog"}


@contextlib.contextmanager
def _quiet():
    """numpy's warnings about a slice with no number (a channel whose every
    epoch is missing, padded matrix cells): the value is NaN, written as
    ``n/a``, and a calculation's log has no use for the warning."""
    with warnings.catch_warnings():
        for message in ("All-NaN slice encountered", "Mean of empty slice", "Degrees of freedom <= 0"):
            warnings.filterwarnings("ignore", message=message, category=RuntimeWarning)
        yield


def _na(value):
    """A cell or a JSON value: None for a missing or non-finite number."""
    if value is None:
        return None
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def _table(rows: List[Dict[str, object]], columns: Sequence[str]) -> pd.DataFrame:
    """A summary table: its columns in order, every missing value (and an
    empty text) written as ``n/a``, the BIDS rule for tables."""
    frame = pd.DataFrame([{c: _na(r.get(c)) for c in columns} for r in rows], columns=list(columns),
                         dtype=object)
    frame = frame.where(frame.notna(), "n/a")
    return frame.where(frame != "", "n/a")


def numbers(frame: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """``frame`` (a summary table read as text, ``read(found, verbatim=True)``)
    with ``columns`` as numbers, each the exact value the file holds (Python's
    ``float``); ``n/a`` and empty cells are NaN.

    Not ``pd.to_numeric`` nor ``read_csv``'s default parser: they are off by
    one unit in the last place for about a third of the numbers a table
    holds (measured: 92,506 of 300,000), so a summary read with them would
    not hold what was written. ``read_csv(..., float_precision="round_trip")``
    is exact too."""
    out = frame.copy()
    for column in columns:
        if column in out.columns:
            out[column] = np.array([np.nan if str(v).strip() in ("", "n/a") else float(v)
                                    for v in out[column]], dtype=float)
    return out


# --------------------------------------------------------------------------- #
# A recording's summaries
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Provenance:
    """What computed a recording's metrics: the MEEGqc version and the
    SHA-256 of the settings snapshot (None when not known)."""

    meegqc_version: Optional[str]
    settings_sha256: Optional[str]


def sha256_of(found: Optional[Found]) -> Optional[str]:
    """The SHA-256 of a file's bytes (hex); None for no file."""
    if found is None:
        return None
    digest = hashlib.sha256()
    try:
        with open(found.path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                digest.update(block)
    except OSError:
        return None
    return digest.hexdigest()


#: The rows the STD and PtP metrics add under the channels of a flag table
#: (``number noisy channels``, ``% noisy channels``, ``noisy < 70.0 perc``).
_FLAG_SUMMARY_ROWS = ("number ", "% ", "noisy < ", "flat < ")


def _flag_tables(record: RunRecord, ch_type: str) -> Dict[str, Tuple[Dict[str, float], List[float]]]:
    """For each flag (``std_noisy``, ``std_flat``, ``ptp_noisy``,
    ``ptp_flat``) of a channel type: each channel's percent of flagged
    epochs, and each epoch's percent of flagged channels as the metric
    computed it (the table's ``% ... channels`` row)."""
    out = {}
    label = ch_type.capitalize()
    for prefix, metric in (("std", "STD"), ("ptp", "PtP")):
        for flag, kind in (("noisy", "Noisy"), ("flat", "Flat")):
            found = record.found.get(f"{kind}EpochsOn{metric}Base{label}")
            if found is None:
                continue
            try:
                df = read(found, verbatim=True)
            except Exception:
                continue
            epochs = sorted((c for c in df.columns[1:] if str(c).isdigit()), key=int)
            if not epochs:
                continue
            names = df.iloc[:, 0].astype(str).to_numpy()
            cells = np.char.strip(df[epochs].to_numpy(dtype=str))
            percent = names == f"% {flag} channels"
            per_epoch = ([float(v) if v else float("nan") for v in cells[percent][0]]
                         if percent.any() else [])
            # The channels' rows: not the metric's rows under them, and only
            # True or False in every epoch.
            channel = np.array([not n.startswith(_FLAG_SUMMARY_ROWS) for n in names], dtype=bool)
            channel &= np.isin(cells, ("True", "False")).all(axis=1)
            flagged = (cells[channel] == "True").sum(axis=1)
            per_channel = dict(zip(names[channel].tolist(), (100.0 * flagged / len(epochs)).tolist()))
            out[f"{prefix}_{flag}"] = (per_channel, per_epoch)
    return out


def _onsets(record: RunRecord) -> List[float]:
    found = record.files.get("EventSummary")
    if found is None:
        return []
    try:
        content = read(found)
    except Exception:
        return []
    onsets = content.get("epoch_onset_times_s") if isinstance(content, dict) else None
    return [float(t) for t in onsets] if isinstance(onsets, list) else []


def _reference_block(found: Optional[Found]) -> Dict[str, object]:
    """The recording's own ECG or EOG reference: its channel, source and events."""
    if found is None:
        return {}
    row = first_row(found)

    def number(column):
        try:
            value = float(row.get(column, ""))
        except ValueError:
            return None
        return value if math.isfinite(value) else None

    return {
        "channel": row.get("channel_label", "") or None,
        "signal_source": row.get("signal_source", "") or row.get("recorded_or_reconstructed", "") or None,
        "signal_source_label": row.get("signal_source_label", "") or None,
        "n_events": number("n_events"),
        "events_rate_per_min": number("events_rate_per_min"),
    }


def _layouts_by_name(tables: RecordingTables, ch_type: str) -> Dict[str, Tuple[float, float, float, str]]:
    """Each channel's position and lobe, from the first table that places it."""
    out: Dict[str, Tuple[float, float, float, str]] = {}
    for desc in ("STDs", "PtPsManual", "PSDs", "ECGs", "EOGs"):
        layout = tables.layout_cache.get(desc, {}).get(ch_type)
        if layout is None:
            continue
        for i, name in enumerate(layout.names):
            if name in out:
                continue
            z = float(layout.z[i]) if layout.z is not None else float("nan")
            lobe = layout.lobes[i] if layout.lobes is not None else ""
            out[name] = (float(layout.x[i]), float(layout.y[i]), z, lobe)
    return out


def channel_summary(record: RunRecord, tables: RecordingTables, values: Dict[str, TypeValues],
                    flags: Dict[str, dict]) -> Optional[pd.DataFrame]:
    """The ChannelSummary table: one row per channel, in the order the
    recording's tables list them (STD first), for each channel type
    (``flags``: :func:`_flag_tables` of each type)."""
    rows: List[Dict[str, object]] = []
    for ch_type, v in values.items():
        _, units = amplitude_scale_unit(ch_type)
        order: List[str] = []
        cells: Dict[str, Dict[str, object]] = defaultdict(dict)

        def put(names, **columns):
            for i, name in enumerate(names):
                if name not in cells:
                    order.append(name)
                for column, array in columns.items():
                    if array is not None and i < len(array):
                        cells[name][column] = array[i]

        if v.std is not None:
            put(v.std.names, std_median=v.std.per_channel, std_mean=v.std.mean, std_q95=v.std.upper)
        if v.ptp is not None:
            put(v.ptp.names, ptp_q95=v.ptp.per_channel, ptp_mean=v.ptp.mean, ptp_q99=v.ptp.upper)
        if v.psd is not None:
            put(v.psd.names, mains_ratio=v.psd.mains, mains_harmonics_ratio=v.psd.harmonics,
                mains_peak_ratio=mains_peak_ratio(v.psd.matrix, v.psd.freqs))
        if v.ecg is not None:
            put(tables.ecg_names.get(ch_type, []), ecg_abs_r=v.ecg)
        if v.eog is not None:
            put(tables.eog_names.get(ch_type, []), eog_abs_r=v.eog)
        if not order:
            continue
        for flag, (per_channel, _per_epoch) in flags[ch_type].items():
            for name in order:
                if name in per_channel:
                    cells[name][f"{flag}_epochs_percent"] = per_channel[name]
        where = _layouts_by_name(tables, ch_type)
        for name in order:
            x, y, z, lobe = where.get(name, (None, None, None, None))
            rows.append({"name": name, "type": ch_type, "lobe": lobe or None, "x": x, "y": y, "z": z,
                         "units": units, **cells[name]})
    if not rows:
        return None
    return _table(rows, list(COLUMNS["channel_summary"]))


def epoch_summary(record: RunRecord, values: Dict[str, TypeValues],
                  flags: Dict[str, dict]) -> Optional[pd.DataFrame]:
    """The EpochSummary table: one row per channel type and epoch."""
    onsets = _onsets(record)
    rows: List[Dict[str, object]] = []
    for ch_type, v in values.items():
        if v.std is None and v.ptp is None:
            continue
        _, units = amplitude_scale_unit(ch_type)
        n_epochs = max((a.matrix.shape[1] for a in (v.std, v.ptp) if a is not None), default=0)
        whole = _not_epoched(record, v)
        for e in range(n_epochs):
            row: Dict[str, object] = {"epoch": None if whole else e, "type": ch_type, "units": units,
                                      "onset": onsets[e] if (not whole and e < len(onsets)) else None}
            for prefix, a in (("std", v.std), ("ptp", v.ptp)):
                if a is None or e >= a.matrix.shape[1]:
                    continue
                for name in PROFILE_FIELDS:
                    row[f"{prefix}_{name}"] = a.profile[name][e]
            for flag, (_per_channel, per_epoch) in flags[ch_type].items():
                if e < len(per_epoch):
                    row[f"{flag}_channels_percent"] = per_epoch[e]
            rows.append(row)
    if not rows:
        return None
    return _table(rows, list(COLUMNS["epoch_summary"]))


def _not_epoched(record: RunRecord, v: TypeValues) -> bool:
    """True when the STD/PtP matrix is the tables' whole-recording column
    (the recording was not epoched)."""
    for desc, prefix, a in (("STDs", "STD epoch_", v.std), ("PtPsManual", "PtP epoch_", v.ptp)):
        if a is None or desc not in record.found:
            continue
        try:
            header = read(record.found[desc], rows=0)
        except Exception:
            continue
        return not any(str(c).startswith(prefix) for c in header.columns)
    return False


def muscle_profile(tables: RecordingTables) -> Optional[pd.DataFrame]:
    """The MuscleProfile table: one row per second."""
    seconds = tables.muscle_seconds
    if seconds is None or seconds.maxima.size == 0:
        return None
    rows = [{"second": seconds.first + i, "type": seconds.ch_type, "zscore_max": value}
            for i, value in enumerate(seconds.maxima)]
    return _table(rows, list(COLUMNS["muscle_profile"]))


def psd_profile(values: Dict[str, TypeValues]) -> Optional[pd.DataFrame]:
    """The PSDProfile table: per channel type and frequency, the quantiles
    over channels the dataset reports' PSD profiles draw
    (:func:`profile_quantiles` of the PSDs table)."""
    rows = []
    for ch_type, v in values.items():
        if v.psd is None:
            continue
        for i, frequency in enumerate(v.psd.freqs):
            rows.append({"type": ch_type, "frequency": frequency,
                         **{name: v.psd.profile[name][i] for name in PROFILE_FIELDS}})
    if not rows:
        return None
    return _table(rows, list(COLUMNS["psd_profile"]))


def metrics_of(v: TypeValues) -> List[str]:
    """The metrics (:data:`METRICS`) with values of one channel type of a
    recording: what the dataset reports count as present for it."""
    parts = (v.std, v.ptp, v.psd, v.ecg, v.eog, v.muscle)
    return [name for name, part in zip(METRICS, parts) if part is not None]


def _simple_metrics(record: RunRecord) -> dict:
    found = record.files.get("SimpleMetrics")
    if found is None:
        return {}
    try:
        content = read(found)
    except Exception:
        return {}
    return content if isinstance(content, dict) else {}


def recording_summary(record: RunRecord, tables: RecordingTables, values: Dict[str, TypeValues],
                      shared: Dict[str, object], provenance: Provenance) -> dict:
    """The Summary (JSON) of a recording: its scalars (:data:`SUMMARY_KEYS`);
    ``shared``: :func:`shared_values` of it."""
    recording = record.recording
    simple = _simple_metrics(record)
    muscle = _safe_dict(simple.get("MUSCLE"))
    per_type = {}
    for ch_type, v in values.items():
        _, units = amplitude_scale_unit(ch_type)
        n_channels = max((len(names) for names in (
            v.std.names if v.std is not None else [], v.ptp.names if v.ptp is not None else [],
            v.psd.names if v.psd is not None else [], tables.ecg_names.get(ch_type, []),
            tables.eog_names.get(ch_type, []))), default=0)
        per_type[ch_type] = {
            "units": units,
            "n_channels": n_channels,
            "std_n_epochs": int(v.std.matrix.shape[1]) if v.std is not None else None,
            "ptp_n_epochs": int(v.ptp.matrix.shape[1]) if v.ptp is not None else None,
            "metrics": metrics_of(v),
            **{name: _na(getattr(v.row, name)) for name in TYPE_SCALARS},
        }
    seconds = tables.muscle_seconds
    return {
        "recording": recording.stem,
        "modality": recording.modality,
        "entities": dict(recording.entities),
        "condition_label": condition_of(record.meta),
        "meegqc_version": provenance.meegqc_version,
        "settings_sha256": provenance.settings_sha256,
        "summarized_by": meg_qc.__version__,
        "summary_format": SUMMARY_FORMAT,
        "simple_metrics_sha256": sha256_of(record.files.get("SimpleMetrics")),
        "duration_s": _na(seconds.duration) if seconds is not None else None,
        "channel_types": per_type,
        "recording_values": {name: _na(shared.get(name)) for name in RECORDING_SCALARS},
        "ecg": _reference_block(record.found.get("ECGchannel")),
        "eog": _reference_block(record.found.get("EOGchannel")),
        "muscle": {
            "channel_type": seconds.ch_type if seconds is not None else None,
            "seconds": int(seconds.maxima.size) if seconds is not None else None,
            "n_events": _na(_safe_dict(muscle.get("zscore_thresholds")).get("number_muscle_events")),
        },
        "gqi_measures": {name: _na(value) for name, value in gqi_measures(simple).items()} if simple else {},
    }


def recording_summaries(record: RunRecord, provenance: Provenance,
                        tables: Optional[RecordingTables] = None) -> Dict[str, object]:
    """A recording's summaries, by kind (a kind left out has nothing to
    summarize: no STD or PtP table for the epochs, no muscle scores)."""
    tables = read_recording_tables(record) if tables is None else tables
    shared = shared_values(record)
    values = {t: type_values(record, tables, t, shared) for t in recording_types(record, tables)}
    flags = {t: _flag_tables(record, t) for t in values}
    out: Dict[str, object] = {}
    for kind, content in (("channel_summary", channel_summary(record, tables, values, flags)),
                          ("epoch_summary", epoch_summary(record, values, flags)),
                          ("muscle_profile", muscle_profile(tables)),
                          ("psd_profile", psd_profile(values))):
        if content is not None:
            out[kind] = content
    out["recording_summary"] = recording_summary(record, tables, values, shared, provenance)
    return out


def write_recording_summaries(record: RunRecord, provenance: Provenance) -> List[Path]:
    """Write a recording's summaries beside its results (in the folder they
    are in, whichever layout or released form wrote them). A summary kind
    the recording has nothing for is removed when an earlier one is there."""
    anchor = record.files.get("SimpleMetrics") or next(iter(record.found.values()))
    with _quiet():
        summaries = recording_summaries(record, provenance)
    written = [write_beside(anchor, kind, content) for kind, content in summaries.items()]
    for kind in ("channel_summary", "epoch_summary", "muscle_profile", "psd_profile"):
        old = record.files.get(fill(output_kind(kind).desc, {}))
        if kind not in summaries and old is not None:
            Path(old.path).unlink(missing_ok=True)
    return written


# --------------------------------------------------------------------------- #
# A dataset's summaries
# --------------------------------------------------------------------------- #
#: The files of a recording a dataset's summaries are built from, by kind.
_DATASET_SOURCES = ("recording_summary", "channel_summary", "epoch_summary", "muscle_profile",
                    "std_per_channel", "ptp_per_channel")


def _of_recording(inventory: Inventory, recording: Recording, kind: str) -> Optional[Found]:
    found = select(inventory, kind, recording=recording)
    return found[0] if found else None


def _summarized_records(inventory: Inventory, modality: str) -> List[RunRecord]:
    """The modality's recordings that have a Summary, in the reports' order
    (by :func:`record_key`)."""
    records = run_records(inventory)
    with_summary = {}
    for found in select(inventory, "recording_summary"):
        rec = found.recording
        if rec.modality != modality:
            continue
        key = record_key(rec)
        record = records.get(key)
        if record is None:
            record = RunRecord(meta=run_meta(rec), recording=rec)
            _add_to_records({key: record}, found)
        with_summary[key] = record
    return [with_summary[key] for key in sorted(with_summary)]


def _sources(inventory: Inventory, recording: Recording) -> Dict[str, Optional[str]]:
    return {kind: sha256_of(_of_recording(inventory, recording, kind)) for kind in _DATASET_SOURCES}


def _channel_table(found: Optional[Found]) -> pd.DataFrame:
    if found is None:
        return pd.DataFrame(columns=list(COLUMNS["channel_summary"]))
    return numbers(read(found, verbatim=True),
                   [c for c in COLUMNS["channel_summary"] if c not in ("name", "type", "lobe", "units")])


def _task_of(record: RunRecord) -> str:
    return record.meta.task if record.meta.task != "n/a" else ""


def dataset_recordings(summaries: List[dict]) -> pd.DataFrame:
    """The DatasetRecordings table: one row per recording and channel type,
    from the recordings' Summary files (in the reports' order)."""
    rows = []
    for summary in summaries:
        entities = summary.get("entities", {})
        condition = entities.get("acq") or entities.get("proc") or entities.get("recording") or "n/a"
        base = {
            "run_key": summary.get("recording"),
            "subject": entities.get("sub") or "n/a", "session": entities.get("ses") or "n/a",
            "task": entities.get("task") or "n/a", "run": entities.get("run") or "n/a",
            "condition": condition, "acquisition": entities.get("acq") or "n/a",
            "recording": entities.get("recording") or "n/a", "processing": entities.get("proc") or "n/a",
            "condition_label": summary.get("condition_label"),
            "duration_s": summary.get("duration_s"),
            "meegqc_version": summary.get("meegqc_version"),
            "settings_sha256": summary.get("settings_sha256"),
            **(summary.get("recording_values") or {}),
            **{f"gqi_{k}": v for k, v in (summary.get("gqi_measures") or {}).items()},
        }
        for metric in ("ecg", "eog"):
            block = summary.get(metric) or {}
            base[f"{metric}_n_events"] = block.get("n_events")
            base[f"{metric}_events_rate_per_min"] = block.get("events_rate_per_min")
        base["muscle_n_events"] = (summary.get("muscle") or {}).get("n_events")
        for ch_type in CH_TYPES:
            values = (summary.get("channel_types") or {}).get(ch_type)
            if values is None:
                continue
            rows.append({**base, "channel_type": ch_type, **values,
                         "metrics": ",".join(values.get("metrics") or [])})
    return _table(rows, list(COLUMNS["dataset_recordings"]))


def dataset_channels(records: List[RunRecord], tables: Dict[str, pd.DataFrame],
                     metrics: Dict[str, Dict[str, Sequence[str]]]) -> Optional[pd.DataFrame]:
    """The DatasetChannels table: per task, channel type and channel, the
    mean over recordings the dataset topographies show (computed as the
    report computed them: :func:`add_to_topomap_mean`, in the reports'
    order), how many recordings have a value, and quantiles over them.

    ``metrics``: by record key and channel type, the metrics with values of
    it (the Summary's): a recording adds to a value's mean when it has that
    metric's values for the channel type, as the reports had it. A
    recording's metric tables list the same channels of a type in the same
    order (the calculation makes them from one channel list), so the rows of
    its ChannelSummary are each table's channels; the rows here are in the
    order the topographies list them: each channel where it first appears
    over the recordings, in the reports' order."""
    payloads: Dict[Tuple[str, str, str], Dict[str, TopomapPayload]] = defaultdict(dict)
    counts: Dict[Tuple[str, str, str], Dict[str, np.ndarray]] = defaultdict(dict)
    pooled: Dict[Tuple[str, str, str, str], List[float]] = defaultdict(list)
    tasks: Dict[str, str] = {}
    for record in records:
        key = record_key(record.recording)
        table = tables.get(key)
        if table is None or table.empty:
            continue
        condition = condition_of(record.meta)
        tasks[condition] = _task_of(record)
        for ch_type in CH_TYPES:
            part = table[table["type"] == ch_type]
            if part.empty:
                continue
            has = set(metrics.get(key, {}).get(ch_type, ()))
            layout = SensorLayout(x=part["x"].to_numpy(dtype=float), y=part["y"].to_numpy(dtype=float),
                                  names=part["name"].astype(str).tolist(), z=part["z"].to_numpy(dtype=float))
            for value in _CHANNEL_MEANS:
                column = part[value].to_numpy(dtype=float)
                if _METRIC_OF[value] not in has:
                    continue
                add_to_topomap_mean(payloads[(condition, ch_type, value)], counts[(condition, ch_type, value)],
                                    condition, layout, column)
                for name, number in zip(layout.names, column):
                    if np.isfinite(number):
                        pooled[(condition, ch_type, value, name)].append(float(number))
    rows = []
    for condition in sorted(tasks):
        for ch_type in CH_TYPES:
            order: List[str] = []
            where: Dict[str, Tuple[float, float, float]] = {}
            for value in _CHANNEL_MEANS:
                payload = payloads.get((condition, ch_type, value), {}).get(condition)
                if payload is None:
                    continue
                z = payload.layout.z
                for i, name in enumerate(payload.layout.names):
                    if name not in where:
                        order.append(name)
                        where[name] = (payload.layout.x[i], payload.layout.y[i],
                                       z[i] if z is not None else np.nan)
            if not order:
                continue
            _, units = amplitude_scale_unit(ch_type)
            for name in order:
                x, y, z = where[name]
                row = {"task": tasks[condition] or None, "type": ch_type, "name": name, "x": x, "y": y,
                       "z": z, "units": units}
                for value in _CHANNEL_MEANS:
                    payload = payloads.get((condition, ch_type, value), {}).get(condition)
                    if payload is None or name not in payload.layout.names:
                        continue
                    i = payload.layout.names.index(name)
                    row[f"{value}_mean"] = payload.values[i]
                    row[f"{value}_recordings"] = int(payload.recordings[i])
                    numbers_ = pooled.get((condition, ch_type, value, name), [])
                    for label, q in QUANTILES:
                        row[f"{value}_{label}"] = float(np.quantile(numbers_, q)) if numbers_ else None
                rows.append(row)
    if not rows:
        return None
    return _table(rows, list(COLUMNS["dataset_channels"]))


def _muscle_seconds(found: Optional[Found]) -> Optional[Tuple[str, int, np.ndarray]]:
    if found is None:
        return None
    table = numbers(read(found, verbatim=True), ["second", "zscore_max"])
    if table.empty:
        return None
    return (str(table["type"].iloc[0]), int(table["second"].iloc[0]),
            table["zscore_max"].to_numpy(dtype=float))


def dataset_muscle_profile(records: List[RunRecord],
                           profiles: Dict[str, Tuple[str, int, np.ndarray]]) -> Optional[pd.DataFrame]:
    """The DatasetMuscleProfile table: quantiles over recordings of the
    highest muscle z-score in each second (:func:`muscle_quantiles`), for
    each task and for every recording, by the channel type scored."""
    groups: Dict[Tuple[str, str, str], List[Tuple[int, np.ndarray]]] = defaultdict(list)
    for record in records:
        profile = profiles.get(record_key(record.recording))
        if profile is None:
            continue
        ch_type, first, maxima = profile
        groups[("task", _task_of(record), ch_type)].append((first, maxima))
        groups[("dataset", "", ch_type)].append((first, maxima))
    rows = []
    order = sorted(groups, key=lambda g: (g[0] != "task", g[1], CH_TYPES.index(g[2]) if g[2] in CH_TYPES else 9))
    for scope, task, ch_type in order:
        quantiles = muscle_profile_quantiles(groups[(scope, task, ch_type)])
        if quantiles is None:
            continue
        for i, second in enumerate(quantiles["x"]):
            row = {"scope": scope, "task": task or None, "type": ch_type, "second": int(second),
                   "recordings": int(quantiles["recordings"][i])}
            for label, _q in QUANTILES:
                row[label] = quantiles[label][i]
            rows.append(row)
    if not rows:
        return None
    return _table(rows, list(COLUMNS["dataset_muscle_profile"]))


def dataset_matrices(records: List[RunRecord]) -> Dict[Tuple[str, str], pd.DataFrame]:
    """The task-level matrices: per task and matrix (STDs, PtPsManual), the
    median, mean and 95th percentile over the task's recordings of their
    channels x epochs matrices, channel by channel name (:func:`matrix_variants`,
    the dataset report's heatmaps)."""
    aligned: Dict[Tuple[str, str, str], List[np.ndarray]] = defaultdict(list)
    index: Dict[Tuple[str, str, str], List[str]] = {}
    tasks: Dict[str, str] = {}
    for record in records:
        if not any(desc in record.found for desc in DATASET_MATRICES):
            continue
        tables = RecordingTables()
        if "STDs" in record.found:
            tables.std_data, tables.std_names = epoch_matrix(read_table(record.found["STDs"]), "STD epoch_", "STD all")
        if "PtPsManual" in record.found:
            tables.ptp_data, tables.ptp_names = epoch_matrix(read_table(record.found["PtPsManual"]),
                                                             "PtP epoch_", "PtP all")
        condition = condition_of(record.meta)
        tasks[condition] = _task_of(record)
        for ch_type in recording_types(record, tables):
            for matrix_name, data, names, metric in (
                    ("STDs", tables.std_data, tables.std_names, "std"),
                    ("PtPsManual", tables.ptp_data, tables.ptp_names, "ptp")):
                if ch_type not in data:
                    continue
                a = amplitude_values(data[ch_type], names.get(
                    ch_type, [f"{ch_type}_{idx}" for idx in range(np.asarray(data[ch_type]).shape[0])]),
                    metric, ch_type)
                key = (condition, matrix_name, ch_type)
                channels = index.setdefault(key, [])
                rows = channel_rows(channels, a.names)
                aligned[key].append(rows_at(a.matrix, rows, len(channels)))
    out: Dict[Tuple[str, str], pd.DataFrame] = {}
    for condition in sorted(tasks):
        for matrix_name in DATASET_MATRICES:
            rows = []
            n_cols = 0
            for ch_type in CH_TYPES:
                key = (condition, matrix_name, ch_type)
                if key not in aligned:
                    continue
                variants = matrix_variants({condition: aligned[key]}).get(condition)
                if variants is None:
                    continue
                _, units = amplitude_scale_unit(ch_type)
                for statistic, variant in (("median", "Median"), ("mean", "Mean"), ("q95", "Upper tail")):
                    matrix = variants[variant]
                    n_cols = max(n_cols, matrix.shape[1])
                    for name, values in zip(index[key], matrix):
                        rows.append({"type": ch_type, "name": name, "statistic": statistic, "units": units,
                                     **{f"epoch_{e}": v for e, v in enumerate(values)}})
            if rows:
                columns = ["type", "name", "statistic", "units"] + [f"epoch_{e}" for e in range(n_cols)]
                out[(tasks[condition], matrix_name)] = _table(rows, columns)
    return out


def dataset_summaries(inventory: Inventory, modality: str) -> Dict[Tuple[str, Tuple], object]:
    """A modality's dataset summaries, by (kind, values), with the index
    last; built from the recordings that have a Summary."""
    records = _summarized_records(inventory, modality)
    summaries, channel_tables, profiles, index_rows = [], {}, {}, []
    for record in records:
        rec = record.recording
        summary = read(_of_recording(inventory, rec, "recording_summary"))
        summaries.append(summary)
        channel_tables[record_key(rec)] = _channel_table(_of_recording(inventory, rec, "channel_summary"))
        profile = _muscle_seconds(_of_recording(inventory, rec, "muscle_profile"))
        if profile is not None:
            profiles[record_key(rec)] = profile
        index_rows.append({"recording": rec.stem, "meegqc_version": summary.get("meegqc_version"),
                           "settings_sha256": summary.get("settings_sha256"),
                           "sources": _sources(inventory, rec)})
    metrics = {record_key(record.recording): {t: v.get("metrics") or () for t, v in
                                              (summary.get("channel_types") or {}).items()}
               for record, summary in zip(records, summaries)}
    out: Dict[Tuple[str, Tuple], object] = {}
    out[("dataset_recordings", ())] = dataset_recordings(summaries)
    channels = dataset_channels(records, channel_tables, metrics)
    if channels is not None:
        out[("dataset_channels", ())] = channels
    muscle = dataset_muscle_profile(records, profiles)
    if muscle is not None:
        out[("dataset_muscle_profile", ())] = muscle
    for (task, matrix_name), table in dataset_matrices(records).items():
        out[("dataset_matrix", (("task", task), ("matrix", matrix_name)))] = table
    out[("dataset_summary_index", ())] = {
        "meegqc_version": meg_qc.__version__,
        "summary_format": SUMMARY_FORMAT,
        "modality": modality,
        "settings_sha256": sorted({r["settings_sha256"] for r in index_rows if r["settings_sha256"]}),
        "meegqc_versions": sorted({r["meegqc_version"] for r in index_rows if r["meegqc_version"]}),
        "recordings": index_rows,
        "files": [{"kind": kind, **dict(values)} for kind, values in out],
    }
    return out


def dataset_stale(inventory: Inventory, modality: str) -> Optional[str]:
    """Why a modality's dataset summaries must be built again, or None when
    they are up to date: no index, an index of another MEEGqc version, a
    recording with results but without summaries (added, or computed again
    since its summaries were made), a recording summarized since the index
    (added, or computed again: its summary files or its STD and PtP tables
    changed) or gone, a file the index lists missing."""
    found = select(inventory, "dataset_summary_index", modality=modality)
    current = {f.recording.stem: f.recording for f in select(inventory, "recording_summary")
               if f.recording.modality == modality}
    unsummarized = sorted(record.recording.stem for record in run_records(inventory).values()
                          if record.recording.modality == modality and not _fresh(record))
    if unsummarized:
        return f"{len(unsummarized)} recording(s) without up-to-date summaries, e.g. {unsummarized[0]}"
    if not found:
        return "no dataset summaries yet" if current else None
    try:
        index = read(found[0])
    except Exception as exc:
        return f"its index cannot be read ({type(exc).__name__})"
    if index.get("meegqc_version") != meg_qc.__version__:
        return f"built by MEEGqc {index.get('meegqc_version')}, this is {meg_qc.__version__}"
    if index.get("summary_format", 1) != SUMMARY_FORMAT:
        return f"of form {index.get('summary_format', 1)}, this version writes form {SUMMARY_FORMAT}"
    listed = {r.get("recording"): r for r in index.get("recordings", [])}
    added = sorted(set(current) - set(listed))
    gone = sorted(set(listed) - set(current))
    if added:
        return f"{len(added)} recording(s) summarized since, e.g. {added[0]}"
    if gone:
        return f"{len(gone)} recording(s) no longer there, e.g. {gone[0]}"
    for stem, recording in sorted(current.items()):
        if _sources(inventory, recording) != listed[stem].get("sources"):
            return f"{stem} was computed or summarized again"
    for entry in index.get("files", []):
        values = {k: v for k, v in entry.items() if k != "kind"}
        if not select(inventory, entry.get("kind"), modality=modality, **values):
            return f"its {entry.get('kind')} file is missing"
    return None


def write_dataset_summaries(analysis: Analysis, inventory: Inventory, modality: str) -> List[Path]:
    """Build and write a modality's dataset summaries; dataset summaries of
    the modality an earlier build wrote and this one does not (a task no
    recording has any more) are removed."""
    with _quiet():
        summaries = dataset_summaries(inventory, modality)
    written = []
    for (kind, values), content in summaries.items():
        written.append(write(analysis, kind, content, modality=modality, **dict(values)))
    kept = {Path(p) for p in written}
    for found in select(inventory, "dataset_matrix", modality=modality):
        if Path(found.path) not in kept and Path(found.path).parent == Path(written[0]).parent:
            Path(found.path).unlink(missing_ok=True)
    return written


# --------------------------------------------------------------------------- #
# Where a recording's metrics came from
# --------------------------------------------------------------------------- #
def settings_sha256(data: bytes) -> str:
    """The SHA-256 (hex) of a settings snapshot's bytes."""
    return hashlib.sha256(data).hexdigest()


def provenance_of(inventory: Inventory, recording: Recording) -> Provenance:
    """What computed a recording's metrics, as an analysis folder records it:
    the version its profile manifest names (``meg_qc_version``, the last
    version that ran a calculation there; written since 0.7.0), and the
    settings snapshot that lists the recording's raw file (the newest when
    several do)."""
    version = None
    manifest = select(inventory, "profile_manifest")
    if manifest:
        try:
            version = read(manifest[0]).get("meg_qc_version")
        except Exception:
            version = None
    settings = None
    snapshots = {f.param("stamp"): f for f in select(inventory, "used_settings")}
    for listing in newest_first(select(inventory, "used_settings_recordings")):
        try:
            content = read(listing)
        except Exception:
            continue
        raw_files = [name for names in (content or {}).values() for name in (names or [])]
        if any(_names(name, recording) for name in raw_files) and listing.param("stamp") in snapshots:
            settings = sha256_of(snapshots[listing.param("stamp")])
            break
    return Provenance(version, settings)


def _names(raw_name: str, recording: Recording) -> bool:
    try:
        return recording_from_raw(raw_name, recording.modality).stem == recording.stem
    except (KeyError, ValueError):
        return False


# --------------------------------------------------------------------------- #
# An analysis folder
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Summarized:
    """What :func:`summarize` did in one analysis folder."""

    analysis: Analysis
    #: Recordings whose summaries were written (their names).
    recordings: Tuple[str, ...] = ()
    #: Recordings whose summaries could not be made: (name, why).
    failed: Tuple[Tuple[str, str], ...] = ()
    #: Modalities whose dataset summaries were built, with why.
    datasets: Tuple[Tuple[str, str], ...] = ()
    #: Every file written.
    files: Tuple[Path, ...] = ()


def _fresh(record: RunRecord) -> bool:
    """A recording's summaries are there, of this version's form
    (:data:`SUMMARY_FORMAT`), and were made from its SimpleMetrics as it is
    now."""
    summary = record.files.get("Summary")
    if summary is None:
        return False
    try:
        content = read(summary)
    except Exception:
        return False
    if content.get("summary_format", 1) != SUMMARY_FORMAT:
        return False
    return content.get("simple_metrics_sha256") == sha256_of(record.files.get("SimpleMetrics"))


def _summarize_recording(record: RunRecord, provenance: Provenance) -> Tuple[List[Path], Optional[str]]:
    """One recording's summaries written (:func:`write_recording_summaries`),
    or why they could not be: what a worker of :func:`summarize` does."""
    try:
        return write_recording_summaries(record, provenance), None
    except Exception as exc:
        return [], f"{type(exc).__name__}: {exc}"


def _summarized_in_workers(work: List[Tuple[RunRecord, Provenance]], n_jobs: int,
                           log: Callable[[str], None]) -> List[Tuple[List[Path], Optional[str]]]:
    """:func:`_summarize_recording` of each item, in ``n_jobs`` worker
    processes when there is more than one item, in the items' order. Each
    recording writes only its own files, so the files are the same whatever
    the number of workers. When the workers fail (one that died takes the
    pool with it, CROSS_PLATFORM_RULES 3.1), the recordings are summarized
    here, one after the other."""
    if n_jobs != 1 and len(work) > 1:
        try:
            from joblib import Parallel, delayed
            return list(Parallel(n_jobs=n_jobs, backend="loky")(
                delayed(_summarize_recording)(record, provenance) for record, provenance in work))
        except Exception as exc:
            log(f"___MEGqc___: Summarizing in {n_jobs} workers failed ({type(exc).__name__}: {exc}); "
                "summarizing one recording after the other.")
    return [_summarize_recording(record, provenance) for record, provenance in work]


def summarize(analysis: Analysis, *, rebuild: bool = False,
              known: Optional[Dict[str, Provenance]] = None,
              log: Callable[[str], None] = print, n_jobs: int = 1) -> Summarized:
    """Write what is missing or out of date of an analysis folder's
    summaries: each recording's (those without, of another form or computed
    again since; ``rebuild``: every recording's), from its metric files, in
    ``n_jobs`` workers, then each modality's dataset summaries when
    :func:`dataset_stale` says so (or ``rebuild``). No metric is computed.
    A recording's provenance is ``known[<recording name>]`` when the caller
    knows it (the run that has just computed it), else what the folder
    records (:func:`provenance_of`)."""
    known = known or {}
    inventory = scan(analysis)
    records = run_records(inventory)
    done, failed, files, work = [], [], [], []
    for key in sorted(records):
        record = records[key]
        if not rebuild and _fresh(record):
            continue
        try:
            work.append((record, known.get(record.recording.stem) or provenance_of(inventory, record.recording)))
        except Exception as exc:
            failed.append((record.recording.stem, f"{type(exc).__name__}: {exc}"))
            log(f"___MEGqc___: The summaries of {record.recording.stem} could not be made: "
                f"{type(exc).__name__}: {exc}")
    for (record, _provenance), (written, error) in zip(work, _summarized_in_workers(work, n_jobs, log)):
        if error is None:
            files += written
            done.append(record.recording.stem)
        else:
            failed.append((record.recording.stem, error))
            log(f"___MEGqc___: The summaries of {record.recording.stem} could not be made: {error}")
    if done:
        inventory = scan(analysis)
    datasets = []
    for modality in MODALITIES:
        has = any(f.recording.modality == modality for f in select(inventory, "recording_summary"))
        reason = "rebuild asked for" if (rebuild and has) else dataset_stale(inventory, modality)
        if reason is None:
            continue
        files += write_dataset_summaries(analysis, inventory, modality)
        datasets.append((modality, reason))
    return Summarized(analysis, tuple(done), tuple(failed), tuple(datasets), tuple(files))


def prepare(analysis: Analysis, *, n_jobs: int = 1, log: Callable[[str], None] = print,
            who: str = "") -> Summarized:
    """Make an analysis's summaries ready for its reports: what
    :func:`summarize` finds missing or out of date (outputs of an earlier
    version, a recording computed again) is written first, where the
    calculation is (``analysis.source``: the reports may go to another
    folder, the summaries go with the results they summarize), and said in
    the log (``who``: the report, as its log lines start). A report calls
    this before it reads (:func:`read_dataset`)."""
    done = summarize(replace(analysis, root=Path(analysis.source)), log=log, n_jobs=n_jobs)
    lead = f"___MEGqc___: {who}: " if who else "___MEGqc___: "
    if done.recordings:
        log(f"{lead}summarized {len(done.recordings)} recording(s) first: their summaries were missing "
            "or out of date (outputs of an earlier version, or computed again).")
    for modality, reason in done.datasets:
        log(f"{lead}built the {modality.upper()} dataset summaries first ({reason}).")
    return done


def calculation_inventory(analysis: Analysis) -> Inventory:
    """The files of the calculation an analysis's reports read (in
    ``analysis.source``), with the summaries :func:`prepare` wrote."""
    return scan(replace(analysis, root=Path(analysis.source)))


# --------------------------------------------------------------------------- #
# What the dataset reports read
# --------------------------------------------------------------------------- #
#: The text columns of DatasetRecordings (every other column is a number).
_RECORDING_TEXTS = ("run_key", "subject", "session", "task", "run", "condition", "acquisition", "recording",
                    "processing", "channel_type", "condition_label", "units", "metrics", "ecg_signal_source",
                    "eog_signal_source", "ecg_signal_source_label", "eog_signal_source_label",
                    "plugin_references", "plugin_agreement", "meegqc_version", "settings_sha256")


@dataclass
class RecordingView:
    """A recording's summaries as the dataset reports read them (each
    number exactly as written, :func:`numbers`; None: not written)."""

    #: Its Summary (JSON).
    summary: dict
    #: ChannelSummary, EpochSummary and PSDProfile.
    channels: Optional[pd.DataFrame] = None
    epochs: Optional[pd.DataFrame] = None
    psd: Optional[pd.DataFrame] = None
    #: MuscleProfile: (channel type scored, first second, highest z-score of each second).
    muscle: Optional[Tuple[str, int, np.ndarray]] = None


@dataclass
class DatasetView:
    """A modality's summaries as the dataset reports read them: the
    dataset's, and its recordings' where a figure draws each recording's
    values (the channels and epochs of every recording, its PSD and
    muscle profiles)."""

    modality: str
    #: DatasetRecordings: one row per recording and channel type, in the
    #: reports' order; numbers as numbers, texts as written.
    recordings: pd.DataFrame
    #: DatasetChannels and DatasetMuscleProfile (None: not written).
    channels: Optional[pd.DataFrame]
    muscle: Optional[pd.DataFrame]
    #: The task matrices, by (task, matrix): Dataset{STDs,PtPsManual}.
    matrices: Dict[Tuple[str, str], pd.DataFrame]
    #: DatasetSummaryIndex.
    index: dict
    #: Each recording's summaries, by its name (DatasetRecordings' run_key).
    by_recording: Dict[str, RecordingView]
    #: Every file read, in the order they are listed (:func:`meg_qc.outputs.listed_as`).
    files: Tuple[Found, ...]


def _numbers_except(found: Found, texts: Iterable[str]) -> pd.DataFrame:
    table = read(found, verbatim=True)
    return numbers(table, [c for c in table.columns if c not in set(texts)])


def recordings_table(inventory: Inventory, modality: str) -> Optional[pd.DataFrame]:
    """A modality's DatasetRecordings (numbers as numbers, texts as written),
    or None when it has none."""
    found = select(inventory, "dataset_recordings", modality=modality)
    return _numbers_except(found[0], _RECORDING_TEXTS) if found else None


def read_dataset(inventory: Inventory, modality: str) -> Optional[DatasetView]:
    """A modality's summaries (:class:`DatasetView`), or None when it has no
    dataset summaries. Reads only: the caller makes them ready first
    (:func:`prepare`)."""
    index = select(inventory, "dataset_summary_index", modality=modality)
    tables = select(inventory, "dataset_recordings", modality=modality)
    if not index or not tables:
        return None
    files = [index[0], tables[0]]
    recordings = recordings_table(inventory, modality)
    channels = select(inventory, "dataset_channels", modality=modality)
    muscle = select(inventory, "dataset_muscle_profile", modality=modality)
    files += channels[:1] + muscle[:1]
    matrices = {}
    for found in select(inventory, "dataset_matrix", modality=modality):
        matrices[(found.param("task") or "", found.param("matrix"))] = _numbers_except(
            found, ("type", "name", "statistic", "units"))
        files.append(found)
    by_recording: Dict[str, RecordingView] = {}
    summaries_of = {f.recording.stem: f for f in select(inventory, "recording_summary")
                    if f.recording.modality == modality}
    of_recording: Dict[Tuple[str, Recording], Found] = {}
    for found in inventory.found:
        if found.kind in ("channel_summary", "epoch_summary", "psd_profile", "muscle_profile"):
            of_recording[(found.kind, found.recording)] = found
    for stem in dict.fromkeys(recordings["run_key"].astype(str)):
        summary = summaries_of.get(stem)
        if summary is None:
            continue
        rec = summary.recording
        view = RecordingView(summary=read(summary))
        files.append(summary)
        for kind, texts, attribute in (("channel_summary", ("name", "type", "lobe", "units"), "channels"),
                                       ("epoch_summary", ("type", "units"), "epochs"),
                                       ("psd_profile", ("type",), "psd")):
            found = of_recording.get((kind, rec))
            if found is not None:
                setattr(view, attribute, _numbers_except(found, texts))
                files.append(found)
        found = of_recording.get(("muscle_profile", rec))
        if found is not None:
            view.muscle = _muscle_seconds(found)
            files.append(found)
        by_recording[stem] = view
    return DatasetView(
        modality=modality,
        recordings=recordings,
        channels=_numbers_except(channels[0], ("task", "type", "name", "units")) if channels else None,
        muscle=_numbers_except(muscle[0], ("scope", "task", "type")) if muscle else None,
        matrices=matrices,
        index=read(index[0]),
        by_recording=by_recording,
        files=tuple(sorted(files, key=lambda f: (listed_as(f), str(f.path)))),
    )


def provenance_note(recordings: pd.DataFrame, dataset: str = "this dataset") -> str:
    """One sentence when a dataset's recordings were computed by different
    MEEGqc versions or with different settings (DatasetRecordings'
    ``meegqc_version`` and ``settings_sha256``), naming how many recordings
    each computed; an empty string when one version and one settings
    snapshot computed them all (``dataset``: how the sentence names the
    dataset). Settings are named by the first 8 characters of the SHA-256
    of their snapshot (``shasum -a 256``)."""
    if recordings is None or recordings.empty:
        return ""
    by_recording = recordings.drop_duplicates(subset=["run_key"])

    def text(value) -> str:
        return "" if pd.isna(value) or str(value).strip() in ("", "n/a") else str(value)

    groups: Dict[Tuple[str, str], int] = defaultdict(int)
    for version, settings in zip(by_recording["meegqc_version"], by_recording["settings_sha256"]):
        groups[(text(version), text(settings))] += 1
    if len(groups) < 2:
        return ""
    parts = []
    for (version, settings), n in sorted(groups.items(), key=lambda item: (-item[1], item[0])):
        by = f"MEEGqc {version}" if version else "an unrecorded MEEGqc version"
        with_ = f"settings {settings[:8]}" if settings else "unrecorded settings"
        parts.append(f"{n} recording{'s' if n != 1 else ''} by {by} with {with_}")
    return (f"The recordings of {dataset} were computed by different MEEGqc versions or settings: "
            + "; ".join(parts) + ".")
