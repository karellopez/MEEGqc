"""A recording's outputs as the summaries read them: its files by desc
(:class:`RunRecord`, from an analysis's inventory) and its STD, PtP, PSD, ECG,
EOG, Muscle and aperiodic tables read once into arrays per channel type
(:class:`RecordingTables`).

Reads only through :mod:`meg_qc.outputs`. Part of the summaries
(:mod:`meg_qc.summaries`); imports only :mod:`meg_qc.summary_tables` of them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from meg_qc.outputs import Found, Inventory, Recording, read
from meg_qc.outputs.kinds import IN_RECORDING_FOLDER, fill
from meg_qc.outputs.kinds import kind as output_kind
from meg_qc.summary_tables import finite_values

#: The channel types the reports summarize, in the order they list them.
CH_TYPES = ("mag", "grad", "eeg")


#: The channel types of each modality's recordings (a MEG recording's EEG
#: channels are not summarized, nor an EEG recording's MEG channels).
TYPES_OF = {"meg": ("mag", "grad"), "eeg": ("eeg",)}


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


def add_to_records(records: Dict[str, RunRecord], found: Found) -> None:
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
        add_to_records(records, found)
    return {key: record for key, record in records.items() if record.found}


def condition_of(meta: RunMeta) -> str:
    parts = []
    if meta.task != "n/a":
        parts.append(meta.task)
    if not parts:
        return "all recordings"
    return ", ".join(parts)


def task_of(record: RunRecord) -> str:
    return record.meta.task if record.meta.task != "n/a" else ""


# --------------------------------------------------------------------------- #
# A recording's tables, as arrays
# --------------------------------------------------------------------------- #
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

        # A type with rows and a column of them: never an empty matrix.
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

    freq_cols = _frequency_columns(df)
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
        # A type with rows and frequency columns: never an empty matrix.
        matrix = df_ch[col_names].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        out[ch_type] = (freqs, matrix)
        names[ch_type] = channel_names(df_ch, ch_type)
    return out, names


def _frequency_columns(df: pd.DataFrame) -> List[Tuple[float, str]]:
    """The ``PSD_Hz_<frequency>`` columns of a PSDs table with their
    frequencies, in the table's order (a name whose frequency is no number
    left out)."""
    freq_cols = []
    for col in df.columns:
        if col.startswith("PSD_Hz_"):
            try:
                freq = float(col.replace("PSD_Hz_", ""))
                freq_cols.append((freq, col))
            except ValueError:
                continue
    return freq_cols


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
    #: The system the recording was made with, as its tables name it (their
    #: ``System`` column, meg_qc.systems); None when none names one.
    system: Optional[str] = None
    #: Per channel type, each channel's aperiodic fit (the PSDAperiodic
    #: table): (names, exponents, R squared).
    aperiodic: Dict[str, Tuple[List[str], np.ndarray, np.ndarray]] = field(default_factory=dict)


def system_of(df: Optional[pd.DataFrame]) -> Optional[str]:
    """The system a recording's table names in its ``System`` column (one
    name for every channel); None when it names none or several."""
    if df is None or "System" not in df.columns:
        return None
    names = [str(v) for v in df["System"].dropna().unique().tolist() if str(v).strip()]
    return names[0] if len(names) == 1 else None


def read_recording_tables(record: RunRecord) -> RecordingTables:
    """Read a recording's STD, PtP, PSD, ECG, EOG and Muscle tables, each
    once, into the arrays the reports and the summaries compute from, and
    the system they name (:func:`system_of`, the first that names one)."""
    files = record.found
    tables = RecordingTables()

    def named(df: Optional[pd.DataFrame]) -> None:
        if tables.system is None:
            tables.system = system_of(df)

    if "STDs" in files:
        df = read_table(files["STDs"])
        named(df)
        tables.std_data, tables.std_names = epoch_matrix(df, "STD epoch_", "STD all")
        tables.layout_cache["STDs"] = sensor_layout(df)
    if "PtPsManual" in files:
        tables.ptp_desc = "PtPsManual"
        df = read_table(files["PtPsManual"])
        named(df)
        tables.ptp_data, tables.ptp_names = epoch_matrix(df, "PtP epoch_", "PtP all")
        tables.layout_cache["PtPsManual"] = sensor_layout(df)
    if "PSDs" in files:
        df = read_table(files["PSDs"])
        named(df)
        tables.psd_data, tables.psd_names = psd_matrix(df)
        tables.layout_cache["PSDs"] = sensor_layout(df)
    if "ECGs" in files:
        df = read_table(files["ECGs"])
        named(df)
        tables.ecg_raw_data, tables.ecg_names = correlation_values(df, "ecg")
        tables.layout_cache["ECGs"] = sensor_layout(df)
    if "EOGs" in files:
        df = read_table(files["EOGs"])
        named(df)
        tables.eog_raw_data, tables.eog_names = correlation_values(df, "eog")
        tables.layout_cache["EOGs"] = sensor_layout(df)
    if "Muscle" in files:
        df = read_table(files["Muscle"])
        recording = files["Muscle"].recording
        tables.muscle_data = muscle_scores(df, recording)
        tables.muscle_seconds = muscle_per_second(df, recording)
    if tables.system is None and "Sensors" in files:
        named(read_table(files["Sensors"]))
    if "PSDAperiodic" in files:
        tables.aperiodic = aperiodic_channels(read_table(files["PSDAperiodic"]))
    return tables


def aperiodic_channels(df: Optional[pd.DataFrame]) -> Dict[str, Tuple[List[str], np.ndarray, np.ndarray]]:
    """Per channel type, each channel's aperiodic exponent and R squared from
    a PSDAperiodic table: ``(names, exponents, R squared)``."""
    out: Dict[str, Tuple[List[str], np.ndarray, np.ndarray]] = {}
    if df is None or not {"name", "type", "exponent", "r_squared"} <= set(df.columns):
        return out
    for ch_type in CH_TYPES:
        part = df[df["type"].astype(str) == ch_type]
        if part.empty:
            continue
        out[ch_type] = (part["name"].astype(str).tolist(),
                        pd.to_numeric(part["exponent"], errors="coerce").to_numpy(dtype=float),
                        pd.to_numeric(part["r_squared"], errors="coerce").to_numpy(dtype=float))
    return out


def matrices_of(record: RunRecord) -> RecordingTables:
    """A recording's STD and PtP channels x epochs matrices and the system
    their tables name (:func:`system_of`)."""
    tables = RecordingTables()
    for desc, prefix, whole, data, names in (("STDs", "STD epoch_", "STD all", "std_data", "std_names"),
                                             ("PtPsManual", "PtP epoch_", "PtP all", "ptp_data", "ptp_names")):
        if desc not in record.found:
            continue
        df = read_table(record.found[desc])
        tables.system = tables.system or system_of(df)
        matrix, channel_names_ = epoch_matrix(df, prefix, whole)
        setattr(tables, data, matrix)
        setattr(tables, names, channel_names_)
    return tables


def row_names(names: Dict[str, List[str]], data: Dict[str, np.ndarray], ch_type: str) -> List[str]:
    """The channel of each row of ``data[ch_type]`` (a recording's STD or PtP
    matrix): ``names[ch_type]``, else ``<type>_<row>``."""
    return names.get(ch_type, [f"{ch_type}_{idx}" for idx in range(np.asarray(data[ch_type]).shape[0])])
